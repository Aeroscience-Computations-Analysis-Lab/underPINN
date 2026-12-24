"""CPU unit and mathematical-proof tests for underPINN.meta (1-D Heat / Diffusion)."""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np

from underPINN.core.config import TrainingConfig
from underPINN.losses.loss import PINNLoss
from underPINN.meta import (
    ContinualMetaCallback,
    EquationMetaModel,
    FlowSnapshot,
    MetaReplayStore,
    adapt_latent,
    build_warm_started_pinn,
    diffusion_1d_analytical,
    geodesic_physics_check,
    infer_diffusivity,
    make_diffusion_condition,
    predict_zero_shot,
    update_meta_model,
)
from underPINN.pde.diffusion import DiffusionPDE
from underPINN.solver.fbpinn import FBPINNSolver


def _make_snapshot(
    fo: float,
    coeffs,
    bc_left: float = 0.0,
    bc_right: float = 0.0,
    n_pts: int = 96,
    seed: int = 0,
    pde_residual: float = 1e-4,
    tag: str = "",
):
    def u0_fn(x):
        u = bc_left + (bc_right - bc_left) * x
        for i, c in enumerate(coeffs):
            u = u + c * np.sin((i + 1) * np.pi * x)
        return u

    cond = make_diffusion_condition(
        alpha=fo,
        u0_fn=u0_fn,
        bc_left_fn=lambda t: bc_left,
        bc_right_fn=lambda t: bc_right,
        L=1.0,
        T=1.0,
        n_ic=32,
        n_bc=16,
    )
    xt = jax.random.uniform(jax.random.PRNGKey(seed), (n_pts, 2), minval=0.0, maxval=1.0)
    u = diffusion_1d_analytical(xt, fo, coeffs, bc_left=bc_left, bc_right=bc_right)
    snap = FlowSnapshot(
        condition=cond.condition,
        coords=np.asarray(xt),
        fields=np.asarray(u)[:, None],
        ic_vals=cond.ic_vals,
        bc_left=cond.bc_left,
        bc_right=cond.bc_right,
        log_fo=cond.log_fo,
        phys_features=cond.phys_features,
        pde_residual=pde_residual,
        tag=tag,
    )
    return cond, snap


def _eval_grid(n: int = 21):
    gx, gt = jnp.meshgrid(
        jnp.linspace(0.0, 1.0, n), jnp.linspace(0.0, 1.0, n), indexing="ij"
    )
    return jnp.stack([gx.ravel(), gt.ravel()], axis=1)


def _train_shared_meta_model(tmp_path):
    """Build a small meta-model trained across 6 diverse analytical 1-D heat flows."""
    specs = [
        (0.03, [1.0], 0.0, 0.0, "mode1_lowfo"),
        (0.10, [1.0], 0.0, 0.0, "mode1_midfo"),
        (0.22, [1.0], 0.0, 0.0, "mode1_hifo"),
        (0.08, [0.5, 0.6], 0.0, 0.0, "twomode"),
        (0.12, [0.8], 0.2, 0.0, "bc_left"),
        (0.06, [0.6, 0.2], 0.1, 0.3, "bc_both"),
    ]
    store = MetaReplayStore(str(tmp_path / "shared_store"), max_entries=16, max_residual=1e-2)
    conds = []
    for i, (fo, coeffs, bl, br, tag) in enumerate(specs):
        cond, snap = _make_snapshot(fo, coeffs, bl, br, n_pts=96, seed=10 + i, tag=tag)
        assert store.ingest(snap)
        conds.append((cond, fo, coeffs, bl, br))

    model = EquationMetaModel(
        latent_dim=32, enc_hidden=64, enc_depth=2, width=48, depth=3, num_freq=3
    )
    dummy_c = jnp.zeros_like(jnp.asarray(conds[0][0].condition))
    params = model.init(jax.random.PRNGKey(0), jnp.zeros((4, 2)), dummy_c)
    params, opt_state, metrics = update_meta_model(
        model,
        params,
        store,
        steps=500,
        lr=3e-3,
        n_pde=48,
        w_data=20.0,
        w_icbc=15.0,
        w_pde=0.5,
        w_geodesic=0.5,
        w_phys=1.0,
        seed=0,
    )
    return model, params, opt_state, store, conds, metrics


def test_replay_store_quality_gate_persistence_and_diversity_pruning(tmp_path):
    """Quality gate rejects bad runs; persistence round-trips; pruning preserves diversity."""
    store = MetaReplayStore(str(tmp_path / "store"), max_entries=3, max_residual=1e-2)
    _, s_bad = _make_snapshot(0.05, [1.0], pde_residual=0.5, tag="bad")
    _, s_nan = _make_snapshot(0.05, [1.0], pde_residual=float("nan"), tag="nan")
    assert not store.ingest(s_bad)
    assert not store.ingest(s_nan)
    assert len(store) == 0

    _, s1 = _make_snapshot(0.02, [1.0], bc_left=0.0, bc_right=0.0, seed=1, tag="lo")
    _, s2 = _make_snapshot(0.021, [1.0], bc_left=0.0, bc_right=0.0, seed=2, tag="dup")
    _, s3 = _make_snapshot(0.30, [0.2, 1.0], bc_left=0.5, bc_right=-0.3, seed=3, tag="hi")
    _, s4 = _make_snapshot(0.10, [-1.0], bc_left=-0.4, bc_right=0.4, seed=4, tag="new")
    for s in (s1, s2, s3, s4):
        assert store.ingest(s)
    assert len(store) == 3
    tags = [s.tag for s in store.snapshots]
    assert "new" in tags
    assert "hi" in tags
    assert "dup" not in tags

    # Round-trip replay buffer + model params
    store.save()
    reloaded = MetaReplayStore(str(tmp_path / "store"), max_entries=3, max_residual=1e-2)
    assert reloaded.load() == 3
    assert [s.tag for s in reloaded.snapshots] == tags
    np.testing.assert_allclose(reloaded.snapshots[0].fields, store.snapshots[0].fields)

    model = EquationMetaModel(latent_dim=8, enc_hidden=16, enc_depth=1, width=16, depth=2)
    params = model.init(jax.random.PRNGKey(0), jnp.zeros((2, 2)), jnp.zeros_like(s1.condition))
    store.save_params(params)
    restored = reloaded.load_params(params)
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(restored)):
        assert float(jnp.max(jnp.abs(a - b))) == 0.0


def test_flywheel_zero_shot_and_32d_latent_adaptation(tmp_path):
    """Held-out zero-shot error drops as runs accumulate; 32-D latent adapt hits < 5% L2."""
    specs = [
        (0.03, [1.0], 0.0, 0.0),
        (0.10, [1.0], 0.0, 0.0),
        (0.22, [1.0], 0.0, 0.0),
        (0.08, [0.5, 0.6], 0.0, 0.0),
        (0.12, [0.8], 0.2, 0.0),
        (0.06, [0.6, 0.2], 0.1, 0.3),
    ]
    test_fo, test_coeffs, test_bl, test_br = 0.09, [0.7, 0.3], 0.1, 0.2
    test_cond, _ = _make_snapshot(test_fo, test_coeffs, test_bl, test_br, seed=99)
    xt_eval = _eval_grid(21)
    u_ref = diffusion_1d_analytical(xt_eval, test_fo, test_coeffs, test_bl, test_br)

    store = MetaReplayStore(str(tmp_path / "flywheel"), max_entries=16, max_residual=1e-2)
    model = EquationMetaModel(
        latent_dim=32, enc_hidden=64, enc_depth=2, width=48, depth=3, num_freq=3
    )
    params = model.init(
        jax.random.PRNGKey(0), jnp.zeros((4, 2)), jnp.asarray(test_cond.condition)
    )
    opt_state = None

    err_after_1 = None
    for i, (fo, coeffs, bl, br) in enumerate(specs):
        _, snap = _make_snapshot(fo, coeffs, bl, br, n_pts=96, seed=10 + i)
        assert store.ingest(snap)
        steps = 150 if i == 0 else 220
        params, opt_state, _ = update_meta_model(
            model,
            params,
            store,
            steps=steps,
            lr=3e-3,
            n_pde=48,
            w_data=20.0,
            w_icbc=15.0,
            w_pde=0.5,
            w_geodesic=0.5,
            w_phys=1.0,
            opt_state=opt_state,
            seed=i,
        )
        if i == 0:
            u1, _ = predict_zero_shot(model, params, xt_eval, test_cond.condition)
            err_after_1 = float(jnp.linalg.norm(u1 - u_ref) / jnp.linalg.norm(u_ref))

    u6, _ = predict_zero_shot(model, params, xt_eval, test_cond.condition)
    err_after_6 = float(jnp.linalg.norm(u6 - u_ref) / jnp.linalg.norm(u_ref))
    assert err_after_6 < 0.5 * err_after_1
    assert err_after_6 < 0.20

    # Stage 2: freeze theta, optimize only the 32-D latent vector z
    z_star, metrics = adapt_latent(
        model, params, test_cond, steps=250, lr=2e-2, n_int=96, w_pde=1.0, w_ic=30.0, w_bc=30.0
    )
    u_adapt = model.apply(params, xt_eval, z_star, method=model.decode)[:, 0]
    err_adapt = float(jnp.linalg.norm(u_adapt - u_ref) / jnp.linalg.norm(u_ref))
    assert err_adapt < 0.05
    assert metrics["pde_rms"] < 0.15


def test_latent_geodesic_physics_and_physical_subspace_probing(tmp_path):
    """Interpolated latents stay non-trivial with low PDE residual; z[:4] tracks invariants."""
    model, params, _, _, conds, _ = _train_shared_meta_model(tmp_path)

    c1, fo1 = conds[0][0], conds[0][1]
    c2, fo2 = conds[4][0], conds[4][1]
    geo = geodesic_physics_check(
        model, params, c1.condition, c2.condition, fo1, fo2, n_alphas=7, n_pts=64, seed=5
    )
    assert geo["min_field_rms"] > 0.05
    assert geo["max_pde_rms"] < 0.25

    errs = []
    for cond, *_ in conds:
        z = model.apply(params, jnp.asarray(cond.condition), method=model.encode)
        errs.append(float(jnp.mean(jnp.abs(z[:4] - jnp.asarray(cond.phys_features)))))
    assert float(np.mean(errs)) < 0.15


def test_stage3_residual_pinn_and_continual_meta_callback_with_fbpinn_solver(tmp_path):
    """ResidualCorrectedModel starts at meta prediction; callback gates & updates store."""
    cond, _ = _make_snapshot(0.05, [1.0], 0.0, 0.0, n_pts=64, seed=0)
    meta_model = EquationMetaModel(
        latent_dim=16, enc_hidden=32, enc_depth=1, width=32, depth=2, num_freq=2
    )
    meta_params = meta_model.init(
        jax.random.PRNGKey(0), jnp.zeros((4, 2)), jnp.asarray(cond.condition)
    )
    z_star = meta_model.apply(
        meta_params, jnp.asarray(cond.condition), method=meta_model.encode
    )

    stage3_model = build_warm_started_pinn(meta_model, meta_params, z_star, delta_layers=(32, 1))
    xt = _eval_grid(11)
    p_s3 = stage3_model.init(jax.random.PRNGKey(1), xt)
    u_base = meta_model.apply(meta_params, xt, z_star, method=meta_model.decode)
    u_s3 = stage3_model.apply(p_s3, xt)
    assert float(jnp.max(jnp.abs(u_s3 - u_base))) < 1e-6

    pde = DiffusionPDE(stage3_model, alpha=0.05)
    loss = PINNLoss(stage3_model, pde, ic_weight=20.0, bc_weight=20.0)
    solver = FBPINNSolver(stage3_model, pde, loss)
    solver.init(jax.random.PRNGKey(2))

    # Strict gate rejects an under-converged solve
    strict_store = MetaReplayStore(str(tmp_path / "strict"), max_residual=1e-8)
    cb_strict = ContinualMetaCallback(
        meta_model, meta_params, strict_store, cond,
        n_sample=48, update_steps=20, auto_save=False, tag="strict_reject",
    )

    # Permissive gate accepts and updates meta-model + writes artifacts
    ok_store = MetaReplayStore(str(tmp_path / "ok"), max_residual=10.0)
    cb_ok = ContinualMetaCallback(
        meta_model, meta_params, ok_store, cond,
        n_sample=48, update_steps=20, auto_save=True, tag="accepted",
    )

    x_r = jnp.linspace(0.05, 0.95, 32)
    t_r = jnp.linspace(0.05, 0.95, 32)
    x_i = jnp.linspace(0.0, 1.0, 24)
    u_i = jnp.sin(jnp.pi * x_i)
    t_b = jnp.linspace(0.0, 1.0, 16)
    x_bl = jnp.zeros_like(t_b)
    x_br = jnp.ones_like(t_b)
    u_b = jnp.zeros_like(t_b)

    cfg = TrainingConfig(
        epochs=15, lr=1e-2, batch_r=32, batch_i=24, batch_b=16,
        callbacks=[cb_strict, cb_ok],
    )
    solver.train(x_r, t_r, x_i, u_i, x_bl, t_b, x_br, t_b, u_b, u_b, config=cfg)

    assert solver.loss_hist[-1] < solver.loss_hist[0]
    assert cb_strict.ingested is False
    assert len(strict_store) == 0
    assert cb_ok.ingested is True
    assert len(ok_store) == 1
    assert cb_ok.last_metrics is not None
    assert os.path.exists(str(tmp_path / "ok" / "replay_buffer.npz"))
    assert os.path.exists(str(tmp_path / "ok" / "meta_params.msgpack"))


def test_instant_inverse_diffusivity_recovery(tmp_path):
    """Frozen meta-model recovers unseen diffusivity within 12% from 1% noisy observations."""
    model, params, _, _, _, _ = _train_shared_meta_model(tmp_path)

    alpha_true = 0.08
    k_pts, k_noise = jax.random.split(jax.random.PRNGKey(123))
    xt_obs = jax.random.uniform(k_pts, (64, 2), minval=0.05, maxval=0.95)
    u_clean = diffusion_1d_analytical(xt_obs, alpha_true, [1.0], 0.0, 0.0)
    u_obs = u_clean + 0.01 * jax.random.normal(k_noise, u_clean.shape)

    alpha_hat, z_hat, metrics = infer_diffusivity(
        model,
        params,
        xt_obs,
        u_obs,
        L=1.0,
        T=1.0,
        steps=300,
        refine_steps=200,
        lr=5e-2,
        refine_lr=1e-2,
        w_pde=0.01,
        n_pde=64,
        seed=7,
    )
    assert z_hat.shape == (model.latent_dim,)
    rel_err = abs(alpha_hat - alpha_true) / alpha_true
    assert rel_err < 0.12, f"alpha_hat={alpha_hat:.4f}, true={alpha_true}, metrics={metrics}"
