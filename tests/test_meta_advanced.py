"""CPU tests for advanced underPINN.meta upgrades (GN, replay, priors, escalation)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from underPINN.core.config import TrainingConfig
from underPINN.losses.loss import PINNLoss
from underPINN.meta import (
    EquationMetaModel,
    FlowSnapshot,
    MetaReplayStore,
    adapt_latent,
    diffusion_1d_analytical,
    infer_diffusivity,
    make_diffusion_condition,
    solve_with_meta,
    update_meta_model,
)
from underPINN.nn.mlp import MLP
from underPINN.pde.diffusion import DiffusionPDE
from underPINN.solver.fbpinn import FBPINNSolver


def _eval_grid(n: int = 21):
    gx, gt = jnp.meshgrid(
        jnp.linspace(0.0, 1.0, n), jnp.linspace(0.0, 1.0, n), indexing="ij"
    )
    return jnp.stack([gx.ravel(), gt.ravel()], axis=1)


def _diffusion_snap(fo, coeffs, bl=0.0, br=0.0, n_pts=96, seed=0, tag=""):
    def u0_fn(x):
        u = bl + (br - bl) * x
        for i, c in enumerate(coeffs):
            u = u + c * np.sin((i + 1) * np.pi * x)
        return u

    cond = make_diffusion_condition(
        alpha=fo, u0_fn=u0_fn, bc_left_fn=lambda t: bl, bc_right_fn=lambda t: br,
        n_ic=32, n_bc=16,
    )
    xt = jax.random.uniform(jax.random.PRNGKey(seed), (n_pts, 2))
    u = diffusion_1d_analytical(xt, fo, coeffs, bl, br)
    snap = FlowSnapshot(
        condition=cond.condition, coords=np.asarray(xt), fields=np.asarray(u)[:, None],
        ic_vals=cond.ic_vals, bc_left=cond.bc_left, bc_right=cond.bc_right,
        log_fo=cond.log_fo, phys_features=cond.phys_features, pde_residual=1e-4, tag=tag,
    )
    return cond, snap


def _train_heat_meta(tmp_path):
    specs = [
        (0.03, [1.0], 0.0, 0.0),
        (0.10, [1.0], 0.0, 0.0),
        (0.22, [1.0], 0.0, 0.0),
        (0.08, [0.5, 0.6], 0.0, 0.0),
        (0.12, [0.8], 0.2, 0.0),
        (0.06, [0.6, 0.2], 0.1, 0.3),
    ]
    store = MetaReplayStore(str(tmp_path / "heat"), max_entries=16, max_residual=1e-2)
    for i, (fo, coeffs, bl, br) in enumerate(specs):
        _, snap = _diffusion_snap(fo, coeffs, bl, br, n_pts=96, seed=10 + i, tag=f"run{i}")
        assert store.ingest(snap)

    model = EquationMetaModel(
        latent_dim=32, enc_hidden=64, enc_depth=2, width=48, depth=3, num_freq=3
    )
    params = model.init(
        jax.random.PRNGKey(0), jnp.zeros((4, 2)), jnp.asarray(store.snapshots[0].condition)
    )
    params, opt_state, metrics = update_meta_model(
        model, params, store, steps=500, lr=3e-3, n_pde=48,
        w_data=20.0, w_icbc=15.0, w_pde=0.5, w_geodesic=0.5, w_geo_z=0.1,
        w_phys=1.0, w_decorr=0.05, seed=0,
    )
    return model, params, opt_state, store, metrics


def test_gn_latent_adaptation_outperforms_adam(tmp_path):
    """25 LM Gauss-Newton latent steps match or beat 200 Adam steps on unseen 1-D Heat."""
    model, params, _, _, _ = _train_heat_meta(tmp_path)
    fo, coeffs, bl, br = 0.09, [0.7, 0.3], 0.1, 0.2
    cond, _ = _diffusion_snap(fo, coeffs, bl, br, seed=99)
    xt_eval = _eval_grid(21)
    u_ref = diffusion_1d_analytical(xt_eval, fo, coeffs, bl, br)

    z_adam, m_adam = adapt_latent(
        model, params, cond, method="adam", steps=200, lr=2e-2, n_int=128, seed=0
    )
    z_gn, m_gn = adapt_latent(
        model, params, cond, method="gn", gn_steps=25, damping=1e-2, n_int=128, seed=0
    )

    u_adam = model.apply(params, xt_eval, z_adam, method=model.decode)[:, 0]
    u_gn = model.apply(params, xt_eval, z_gn, method=model.decode)[:, 0]
    err_adam = float(jnp.linalg.norm(u_adam - u_ref) / jnp.linalg.norm(u_ref))
    err_gn = float(jnp.linalg.norm(u_gn - u_ref) / jnp.linalg.norm(u_ref))

    assert m_gn["total_loss"] <= m_adam["total_loss"]
    assert err_gn < 0.04
    assert err_gn < err_adam


def test_variable_point_count_store_minibatch_replay_and_distillation(tmp_path):
    """Store resamples mismatched snapshot sizes; minibatch replay + distillation run cleanly."""
    store = MetaReplayStore(str(tmp_path / "var"), max_entries=10, max_residual=1e-2, n_points=64)
    for i, (n_pts, fo, bl) in enumerate([(40, 0.03, 0.0), (120, 0.08, 0.1),
                                         (64, 0.14, 0.2), (80, 0.20, 0.0),
                                         (50, 0.06, 0.15), (96, 0.11, 0.05)]):
        _, snap = _diffusion_snap(fo, [1.0], bl, 0.0, n_pts=n_pts, seed=i, tag=f"v{i}")
        assert store.ingest(snap)
        assert store.snapshots[-1].coords.shape == (64, 2)
        assert store.snapshots[-1].fields.shape == (64, 1)

    store.save()
    reloaded = MetaReplayStore(str(tmp_path / "var"))
    assert reloaded.load() == 6
    assert reloaded.n_points == 64

    model = EquationMetaModel(
        latent_dim=16, enc_hidden=32, enc_depth=1, width=32, depth=2, num_freq=2
    )
    params = model.init(
        jax.random.PRNGKey(0), jnp.zeros((4, 2)), jnp.asarray(reloaded.snapshots[0].condition)
    )
    params, _, metrics = update_meta_model(
        model, params, reloaded, steps=120, lr=3e-3, batch_runs=4,
        w_decorr=0.05, w_distill=0.5, w_geo_z=0.1, seed=0,
    )
    assert metrics["data_rms"] < 0.20
    assert np.isfinite(metrics["decorr"])
    assert np.isfinite(metrics["distill_rms"])


def test_manifold_prior_inverse_diffusivity(tmp_path):
    """infer_diffusivity with replay manifold prior recovers alpha within 15% under 1% noise."""
    model, params, _, store, _ = _train_heat_meta(tmp_path)
    alpha_true = 0.08
    k_pts, k_n = jax.random.split(jax.random.PRNGKey(123))
    xt_obs = jax.random.uniform(k_pts, (64, 2), minval=0.05, maxval=0.95)
    u_clean = diffusion_1d_analytical(xt_obs, alpha_true, [1.0], 0.0, 0.0)
    u_obs = u_clean + 0.01 * jax.random.normal(k_n, u_clean.shape)

    alpha_hat, z_hat, metrics = infer_diffusivity(
        model, params, xt_obs, u_obs, store=store, w_prior=1e-4,
        steps=300, refine_steps=200, w_pde=0.01, seed=7,
    )
    assert z_hat.shape == (model.latent_dim,)
    assert abs(alpha_hat - alpha_true) / alpha_true < 0.15, f"metrics={metrics}"


def test_solve_with_meta_escalation_and_warmstart_speedup(tmp_path):
    """In-dist flow resolves at Stage 1/2; OOD flow escalates to Stage 3 and beats cold start."""
    model, params, _, store, _ = _train_heat_meta(tmp_path)
    xt_eval = _eval_grid(21)

    # In-distribution unseen flow -> should resolve at Stage 1 or Stage 2 (no full PINN!)
    # (meta-model train pde_rms is ~0.17, so tol=0.15 tests Stage-2 convergence cleanly)
    in_cond, _ = _diffusion_snap(0.09, [0.7, 0.3], 0.1, 0.2, seed=99)
    res_in = solve_with_meta(
        model, params, in_cond, store=None, tol=0.15, adapt_method="gn", adapt_steps=25
    )
    assert res_in.stage_used in (1, 2)
    u_in_ref = diffusion_1d_analytical(xt_eval, 0.09, [0.7, 0.3], 0.1, 0.2)
    assert float(jnp.linalg.norm(res_in.predict_fn(xt_eval) - u_in_ref) / jnp.linalg.norm(u_in_ref)) < 0.05

    # Out-of-distribution high-frequency flow with strict tol -> escalates to Stage 3
    ood_fo, ood_coeffs = 0.07, [0.6, 0.0, 0.5]
    ood_cond, _ = _diffusion_snap(ood_fo, ood_coeffs, 0.0, 0.0, seed=101)
    u_ood_ref = diffusion_1d_analytical(xt_eval, ood_fo, ood_coeffs, 0.0, 0.0)
    res_ood = solve_with_meta(
        model, params, ood_cond, store=store, tol=0.02,
        adapt_method="gn", adapt_steps=20, pinn_epochs=60, pinn_lr=5e-3,
        delta_layers=(48, 48, 1), update_store=False, seed=3,
    )
    assert res_ood.stage_used == 3
    assert res_ood.pinn_loss_hist is not None
    err_warm = float(
        jnp.linalg.norm(res_ood.predict_fn(xt_eval) - u_ood_ref) / jnp.linalg.norm(u_ood_ref)
    )

    # Compare against cold-start MLP with identical epoch budget
    cold_model = MLP(layers=[2, 48, 48, 1])
    cold_pde = DiffusionPDE(cold_model, alpha=ood_fo)
    cold_loss = PINNLoss(cold_model, cold_pde, ic_weight=20.0, bc_weight=20.0)
    cold_solver = FBPINNSolver(cold_model, cold_pde, cold_loss, lr=5e-3)
    cold_solver.init(jax.random.PRNGKey(3))
    xt_int = jax.random.uniform(jax.random.PRNGKey(3), (128, 2), minval=0.01, maxval=0.99)
    x_i = jnp.asarray(ood_cond.x_ic, dtype=jnp.float32)
    u_i = jnp.asarray(ood_cond.ic_vals, dtype=jnp.float32)
    t_b = jnp.asarray(ood_cond.t_bc, dtype=jnp.float32)
    x_b = jnp.concatenate([jnp.zeros_like(t_b), jnp.ones_like(t_b)])
    t_b_all = jnp.concatenate([t_b, t_b])
    u_b = jnp.concatenate(
        [
            jnp.asarray(ood_cond.bc_left, dtype=jnp.float32),
            jnp.asarray(ood_cond.bc_right, dtype=jnp.float32),
        ]
    )
    cfg = TrainingConfig(epochs=60, lr=5e-3, batch_r=128, batch_i=len(x_i), batch_b=len(x_b))
    cold_solver.train(
        xt_int[:, 0], xt_int[:, 1], x_i, u_i, x_b, t_b_all, u_b, config=cfg
    )
    u_cold = cold_model.apply(cold_solver.params, xt_eval)[:, 0]
    err_cold = float(jnp.linalg.norm(u_cold - u_ood_ref) / jnp.linalg.norm(u_ood_ref))
    assert err_warm < err_cold
