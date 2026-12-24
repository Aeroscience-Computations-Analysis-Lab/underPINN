"""CPU tests for the nonlinear 1-D Viscous Burgers continual meta-model."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from underPINN.core.config import TrainingConfig
from underPINN.losses.loss import PINNLoss
from underPINN.meta import (
    EquationMetaModel,
    FlowSnapshot,
    LiftedResidualBurgersModel,
    MetaReplayStore,
    TropicalPotentialResidualModel,
    adapt_burgers_latent,
    adapt_burgers_potential_latent,
    burgers_1d_reference,
    burgers_heat_lift,
    burgers_potential_fv_residual,
    compute_burgers_flow_features,
    diagnose_burgers_meta,
    geodesic_burgers_check,
    infer_viscosity,
    make_burgers_condition,
    predict_burgers_lifted,
    predict_burgers_potential,
    sample_spacetime_boxes,
    select_next_burgers_flow,
    solve_burgers_potential_with_meta,
    solve_burgers_with_meta,
    update_burgers_meta_model,
    update_burgers_potential_meta_model,
)
from underPINN.nn.mlp import MLP
from underPINN.pde.burgers import BurgersPDE
from underPINN.solver.fbpinn import FBPINNSolver


def _eval_grid(n: int = 21):
    gx, gt = jnp.meshgrid(
        jnp.linspace(0.0, 1.0, n), jnp.linspace(0.0, 1.0, n), indexing="ij"
    )
    return jnp.stack([gx.ravel(), gt.ravel()], axis=1)


def _cole_hopf_sin_pi(x: np.ndarray, t: float, nu: float, n_modes: int = 50, n_quad: int = 4096):
    """Exact Cole-Hopf solution for u_t + u u_x = nu u_xx, u(x,0)=sin(pi x), u(0,t)=u(1,t)=0."""
    xq = np.linspace(0.0, 1.0, n_quad, dtype=np.float64)
    phi0 = np.exp(-(1.0 - np.cos(np.pi * xq)) / (2.0 * np.pi * nu))
    a0 = np.trapz(phi0, xq)

    phi = np.full_like(x, a0, dtype=np.float64)
    phi_x = np.zeros_like(x, dtype=np.float64)
    for n in range(1, n_modes + 1):
        an = np.trapz(phi0 * np.cos(n * np.pi * xq), xq)
        decay = np.exp(-((n * np.pi) ** 2) * nu * t)
        phi = phi + 2.0 * an * decay * np.cos(n * np.pi * x)
        phi_x = phi_x - 2.0 * an * (n * np.pi) * decay * np.sin(n * np.pi * x)
    return (-2.0 * nu * phi_x / phi).astype(np.float64)


def _burgers_snap(nu, a1, a2=0.0, a3=0.0, n_pts=96, seed=0, tag=""):
    def u0(x):
        return (
            a1 * np.sin(np.pi * x)
            + a2 * np.sin(2.0 * np.pi * x)
            + a3 * np.sin(3.0 * np.pi * x)
        )

    cond = make_burgers_condition(nu, u0, lambda t: 0.0, lambda t: 0.0, n_ic=32, n_bc=16)
    interp = burgers_1d_reference(nu, u0, 0.0, 0.0, nx=129, nt=400)
    xt = jax.random.uniform(jax.random.PRNGKey(seed), (n_pts, 2))
    u = interp(np.asarray(xt))
    snap = FlowSnapshot(
        condition=cond.condition,
        coords=np.asarray(xt),
        fields=u[:, None],
        ic_vals=cond.ic_vals,
        bc_left=cond.bc_left,
        bc_right=cond.bc_right,
        log_fo=cond.log_nu,
        phys_features=cond.phys_features,
        pde_residual=1e-4,
        tag=tag,
    )
    return cond, snap, interp


def _train_burgers_meta(tmp_path):
    specs = [
        (0.020, 1.0, 0.0, 64),
        (0.045, 1.0, 0.0, 128),
        (0.090, 1.0, 0.0, 96),
        (0.030, 0.6, 0.3, 80),
        (0.060, 0.8, -0.2, 112),
        (0.050, 1.1, 0.1, 72),
    ]
    store = MetaReplayStore(str(tmp_path / "burgers"), max_entries=16, max_residual=1e-2, n_points=96)
    conds = []
    for i, (nu, a1, a2, n_pts) in enumerate(specs):
        cond, snap, _ = _burgers_snap(nu, a1, a2, n_pts=n_pts, seed=20 + i, tag=f"b{i}")
        assert store.ingest(snap)
        assert store.snapshots[-1].coords.shape == (96, 2)
        conds.append((cond, nu))

    model = EquationMetaModel(
        latent_dim=24, enc_hidden=64, enc_depth=2, width=48, depth=3, num_freq=3
    )
    params = model.init(
        jax.random.PRNGKey(0), jnp.zeros((4, 2)), jnp.asarray(store.snapshots[0].condition)
    )
    params, _, metrics = update_burgers_meta_model(
        model,
        params,
        store,
        steps=550,
        lr=3e-3,
        n_pde=48,
        w_data=25.0,
        w_icbc=15.0,
        w_pde=0.5,
        w_geodesic=0.4,
        w_geo_z=0.1,
        w_phys=1.0,
        w_decorr=0.05,
        seed=0,
    )
    return model, params, store, conds, metrics


def test_burgers_reference_matches_cole_hopf():
    """CN-Heun Burgers reference solver matches exact Cole-Hopf solution to < 2e-3 rel L2."""
    nu = 0.05
    interp = burgers_1d_reference(nu, lambda x: np.sin(np.pi * x), 0.0, 0.0, nx=129, nt=400)
    xg = np.linspace(0.0, 1.0, 101, dtype=np.float64)
    for t_val in (0.1, 0.5, 0.9):
        xt = np.stack([xg, np.full_like(xg, t_val)], axis=1)
        u_num = interp(xt).astype(np.float64)
        u_exact = _cole_hopf_sin_pi(xg, t_val, nu)
        rel_l2 = np.linalg.norm(u_num - u_exact) / np.linalg.norm(u_exact)
        assert rel_l2 < 2e-3, f"t={t_val}: rel_l2={rel_l2:.6f}"


def test_burgers_flywheel_gn_vs_adam_and_geodesic(tmp_path):
    """Unseen Burgers flow: LM-GN beats/matches Adam (< 5% err) and condition geodesic stays physical."""
    model, params, _, conds, metrics = _train_burgers_meta(tmp_path)
    assert metrics["data_rms"] < 0.05

    nu_test, a1_t, a2_t = 0.035, 0.9, 0.15
    cond_t, _, interp_t = _burgers_snap(nu_test, a1_t, a2_t, seed=99)
    xt_eval = _eval_grid(21)
    u_ref = jnp.asarray(interp_t(np.asarray(xt_eval)))

    z_adam, m_adam = adapt_burgers_latent(
        model, params, cond_t, method="adam", steps=200, lr=2e-2, n_int=128, w_z=5e-3, seed=1
    )
    z_gn, m_gn = adapt_burgers_latent(
        model, params, cond_t, method="gn", gn_steps=25, damping=1e-2, n_int=128, w_z=5e-3, seed=1
    )
    u_gn = model.apply(params, xt_eval, z_gn, method=model.decode)[:, 0]
    err_gn = float(jnp.linalg.norm(u_gn - u_ref) / jnp.linalg.norm(u_ref))

    assert m_gn["total_loss"] <= m_adam["total_loss"]
    assert err_gn < 0.05, f"err_gn={err_gn:.4f}, m_gn={m_gn}, m_adam={m_adam}"

    c1, nu1 = conds[0]
    c2, nu2 = conds[4]
    geo = geodesic_burgers_check(
        model, params, c1.condition, c2.condition, nu1, nu2, n_alphas=7, n_pts=64, seed=5
    )
    assert geo["min_field_rms"] > 0.05
    assert geo["max_pde_rms"] < 0.30, f"geo={geo}"


def test_burgers_inverse_viscosity_with_manifold_prior(tmp_path):
    """3-stage frozen-backbone viscosity recovery with prior hits < 12% error under 1% noise."""
    model, params, store, _, _ = _train_burgers_meta(tmp_path)
    nu_true = 0.035
    _, _, interp_t = _burgers_snap(nu_true, 0.9, 0.15, seed=100)

    k_pts, k_n = jax.random.split(jax.random.PRNGKey(321))
    xt_obs = jax.random.uniform(k_pts, (64, 2), minval=0.05, maxval=0.95)
    u_clean = jnp.asarray(interp_t(np.asarray(xt_obs)))
    u_obs = u_clean + 0.01 * jax.random.normal(k_n, u_clean.shape)

    nu_hat, z_hat, inv_met = infer_viscosity(
        model, params, xt_obs, u_obs, store=store, w_prior=1e-4,
        steps=300, refine_steps=200, w_pde=0.01, seed=9,
    )
    assert z_hat.shape == (model.latent_dim,)
    assert abs(inv_met["nu_ls"] - nu_true) / nu_true < 0.25, f"inv_met={inv_met}"
    assert abs(nu_hat - nu_true) / nu_true < 0.12, f"nu_hat={nu_hat:.4f}, metrics={inv_met}"


def test_solve_burgers_with_meta_escalation_and_warmstart(tmp_path):
    """In-dist Burgers resolves at Stage 1/2 (< 5% err); OOD 3rd-mode escalates and beats cold start."""
    model, params, store, _, _ = _train_burgers_meta(tmp_path)
    xt_eval = _eval_grid(21)

    in_cond, _, interp_in = _burgers_snap(0.035, 0.9, 0.15, seed=99)
    u_in_ref = jnp.asarray(interp_in(np.asarray(xt_eval)))
    res_in = solve_burgers_with_meta(
        model, params, in_cond, store=None, tol=0.20, adapt_method="gn", adapt_steps=25
    )
    assert res_in.stage_used in (1, 2)
    err_in = float(jnp.linalg.norm(res_in.predict_fn(xt_eval) - u_in_ref) / jnp.linalg.norm(u_in_ref))
    assert err_in < 0.05, f"err_in={err_in:.4f}, res_in.metrics={res_in.metrics}"

    # OOD 3rd-mode steepening flow with strict tol -> escalates to Stage 3
    ood_nu = 0.025
    ood_cond, _, interp_ood = _burgers_snap(ood_nu, 0.6, 0.0, 0.4, seed=101)
    u_ood_ref = jnp.asarray(interp_ood(np.asarray(xt_eval)))
    res_ood = solve_burgers_with_meta(
        model, params, ood_cond, store=store, tol=0.02,
        adapt_method="gn", adapt_steps=25, pinn_epochs=120, pinn_lr=5e-3,
        delta_layers=(48, 48, 1), update_store=False, seed=3,
    )
    assert res_ood.stage_used == 3
    assert res_ood.pinn_loss_hist is not None
    err_warm = float(
        jnp.linalg.norm(res_ood.predict_fn(xt_eval) - u_ood_ref) / jnp.linalg.norm(u_ood_ref)
    )

    cold_model = MLP(layers=[2, 48, 48, 1])
    cold_pde = BurgersPDE(cold_model, nu=ood_nu)
    cold_loss = PINNLoss(cold_model, cold_pde, ic_weight=20.0, bc_weight=20.0)
    cold_solver = FBPINNSolver(cold_model, cold_pde, cold_loss, lr=5e-3)
    cold_solver.init(jax.random.PRNGKey(3))
    xt_int = jax.random.uniform(jax.random.PRNGKey(3), (128, 2), minval=0.01, maxval=0.99)
    x_i = jnp.asarray(ood_cond.x_ic, dtype=jnp.float32)
    u_i = jnp.asarray(ood_cond.ic_vals, dtype=jnp.float32)
    t_b = jnp.asarray(ood_cond.t_bc, dtype=jnp.float32)
    x_b = jnp.concatenate([jnp.zeros_like(t_b), jnp.ones_like(t_b)])
    t_b_all = jnp.concatenate([t_b, t_b])
    u_b = jnp.concatenate([
        jnp.asarray(ood_cond.bc_left, dtype=jnp.float32),
        jnp.asarray(ood_cond.bc_right, dtype=jnp.float32),
    ])
    cfg = TrainingConfig(epochs=120, lr=5e-3, batch_r=128, batch_i=len(x_i), batch_b=len(x_b))
    cold_solver.train(xt_int[:, 0], xt_int[:, 1], x_i, u_i, x_b, t_b_all, u_b, config=cfg)
    u_cold = cold_model.apply(cold_solver.params, xt_eval)[:, 0]
    err_cold = float(jnp.linalg.norm(u_cold - u_ood_ref) / jnp.linalg.norm(u_ood_ref))
    assert err_warm < err_cold, f"err_warm={err_warm:.4f}, err_cold={err_cold:.4f}"


def test_lifted_burgers_hard_icbc_and_multiwave_generalization(tmp_path):
    """Lifted Burgers enforces exact IC/BC, populates diagnostics, and crushes Twin Gaussians."""
    def _raw_g(x):
        return (
            0.90 * np.exp(-(((x - 0.28) / 0.09) ** 2))
            - 0.70 * np.exp(-(((x - 0.68) / 0.10) ** 2))
        )

    def u0_gauss(x):
        x = np.asarray(x, dtype=np.float64)
        return _raw_g(x) - (1.0 - x) * float(_raw_g(0.0)) - x * float(_raw_g(1.0))

    # Flow features & hard IC/BC checks
    g_cond = make_burgers_condition(
        0.03, u0_gauss, lambda t: 0.0, lambda t: 0.0, n_ic=32, n_bc=16, rich_condition=True
    )
    dst, ff = compute_burgers_flow_features(0.03, g_cond.ic_vals, g_cond.x_ic, n_modes=16)
    assert dst.shape == (16,) and ff.shape == (8,)
    assert np.all(np.isfinite(dst)) and np.all(np.isfinite(ff))

    xg = jnp.linspace(0.0, 1.0, 41)
    tg = jnp.linspace(0.0, 1.0, 41)
    xt_ic = jnp.stack([xg, jnp.zeros_like(xg)], axis=1)
    xt_bcl = jnp.stack([jnp.zeros_like(tg), tg], axis=1)
    xt_bcr = jnp.stack([jnp.ones_like(tg), tg], axis=1)

    u_lift_ic = burgers_heat_lift(xt_ic, jnp.asarray(dst), 0.03)
    assert float(jnp.sqrt(jnp.mean((u_lift_ic - jnp.asarray(u0_gauss(np.asarray(xg)))) ** 2))) < 2e-3
    assert float(jnp.max(jnp.abs(burgers_heat_lift(xt_bcl, jnp.asarray(dst), 0.03)))) < 1e-6
    assert float(jnp.max(jnp.abs(burgers_heat_lift(xt_bcr, jnp.asarray(dst), 0.03)))) < 1e-6

    # Train compact lifted meta-model on 6 sine flows only
    specs = [
        (0.020, 1.0, 0.0),
        (0.045, 1.0, 0.0),
        (0.090, 1.0, 0.0),
        (0.030, 0.6, 0.3),
        (0.060, 0.8, -0.2),
        (0.050, 1.1, 0.1),
    ]
    store = MetaReplayStore(str(tmp_path / "lifted"), max_entries=16, max_residual=1e-2, n_points=96)
    for i, (nu, a1, a2) in enumerate(specs):
        def u0(x, a1=a1, a2=a2):
            return a1 * np.sin(np.pi * x) + a2 * np.sin(2.0 * np.pi * x)

        c = make_burgers_condition(
            nu, u0, lambda t: 0.0, lambda t: 0.0, n_ic=32, n_bc=16, rich_condition=True
        )
        interp = burgers_1d_reference(nu, u0, 0.0, 0.0, nx=129, nt=400)
        xt = jax.random.uniform(jax.random.PRNGKey(50 + i), (96, 2))
        snap = FlowSnapshot(
            condition=c.condition,
            coords=np.asarray(xt),
            fields=interp(np.asarray(xt))[:, None],
            ic_vals=c.ic_vals,
            bc_left=c.bc_left,
            bc_right=c.bc_right,
            log_fo=c.log_nu,
            phys_features=c.phys_features,
            pde_residual=1e-4,
            tag=f"l{i}",
        )
        assert store.ingest(snap)

    model = EquationMetaModel(
        latent_dim=24, enc_hidden=64, enc_depth=2, width=48, depth=3, num_freq=2
    )
    params = model.init(
        jax.random.PRNGKey(0), jnp.zeros((4, 2)), jnp.asarray(store.snapshots[0].condition)
    )
    params, _, _ = update_burgers_meta_model(
        model, params, store, steps=400, lr=3e-3, n_pde=48,
        w_data=25.0, w_pde=0.5, w_geodesic=0.4, w_geo_z=0.1,
        w_phys=1.0, w_decorr=0.05, lifted=True, seed=0,
    )

    # Verify LiftedResidualBurgersModel matches Stage 2 identically at epoch 0 & exact BCs
    z_g = model.apply(params, jnp.asarray(g_cond.condition), method=model.encode)
    s3 = LiftedResidualBurgersModel(
        meta_model=model, meta_params=params, z_star=z_g,
        dst_modes=jnp.asarray(g_cond.dst_modes), nu=0.03, delta_layers=(48, 48, 1), delta_num_freq=2,
    )
    s3_params = s3.init(jax.random.PRNGKey(1), xt_ic)
    u_s2 = predict_burgers_lifted(model, params, xt_ic, z_g, jnp.asarray(g_cond.dst_modes), 0.03)
    assert float(jnp.max(jnp.abs(s3.apply(s3_params, xt_ic)[:, 0] - u_s2))) < 1e-6
    assert float(jnp.max(jnp.abs(s3.apply(s3_params, xt_bcl)[:, 0]))) < 1e-6
    assert float(jnp.max(jnp.abs(s3.apply(s3_params, xt_bcr)[:, 0]))) < 1e-6

    # Check diagnose_burgers_meta returns full diagnostic schema
    xt_eval = _eval_grid(21)
    g_interp = burgers_1d_reference(0.03, u0_gauss, 0.0, 0.0, nx=129, nt=400)
    u_g_ref = jnp.asarray(g_interp(np.asarray(xt_eval)))
    diag = diagnose_burgers_meta(
        model, params, store, g_cond, u_g_ref, xt_eval, z=z_g, lifted=True, nx=21, nt=21
    )
    for key in (
        "latent_erank", "top_sv", "ood_mahalanobis", "rel_l2", "heat_lift_rel_l2",
        "ic_rms", "pde_rms", "modal_err_t0", "modal_err_t25", "temporal_err_bins",
        "residual_top10_share", "offgrid_residual_ratio", "z_norm",
    ):
        assert key in diag

    # Stage-3 lifted warm-start on unseen Twin Opposing Gaussians beats Cold MLP by >2x
    res_lifted = solve_burgers_with_meta(
        model, params, g_cond, store=store, tol=0.01,
        adapt_method="gn", adapt_steps=25, n_int=384,
        pinn_epochs=250, pinn_lr=5e-3, delta_layers=(48, 48, 1),
        lifted=True, delta_num_freq=2, rar_candidates=768, update_store=False, seed=3,
    )
    err_lifted = float(
        jnp.linalg.norm(res_lifted.predict_fn(xt_eval) - u_g_ref) / jnp.linalg.norm(u_g_ref)
    )

    cold_model = MLP(layers=[2, 48, 48, 1])
    cold_pde = BurgersPDE(cold_model, nu=0.03)
    cold_loss = PINNLoss(cold_model, cold_pde, ic_weight=20.0, bc_weight=20.0)
    cold_solver = FBPINNSolver(cold_model, cold_pde, cold_loss, lr=5e-3)
    cold_solver.init(jax.random.PRNGKey(3))
    xt_int = jax.random.uniform(jax.random.PRNGKey(3), (384, 2), minval=0.01, maxval=0.99)
    x_i = jnp.asarray(g_cond.x_ic, dtype=jnp.float32)
    u_i = jnp.asarray(g_cond.ic_vals, dtype=jnp.float32)
    t_b = jnp.asarray(g_cond.t_bc, dtype=jnp.float32)
    x_b = jnp.concatenate([jnp.zeros_like(t_b), jnp.ones_like(t_b)])
    t_b_all = jnp.concatenate([t_b, t_b])
    u_b = jnp.concatenate([
        jnp.asarray(g_cond.bc_left, dtype=jnp.float32),
        jnp.asarray(g_cond.bc_right, dtype=jnp.float32),
    ])
    cfg = TrainingConfig(epochs=250, lr=5e-3, batch_r=256, batch_i=len(x_i), batch_b=len(x_b))
    cold_solver.train(xt_int[:, 0], xt_int[:, 1], x_i, u_i, x_b, t_b_all, u_b, config=cfg)
    u_cold = cold_model.apply(cold_solver.params, xt_eval)[:, 0]
    err_cold = float(jnp.linalg.norm(u_cold - u_g_ref) / jnp.linalg.norm(u_g_ref))

    assert err_lifted < 0.15, f"err_lifted={err_lifted:.4f}, err_cold={err_cold:.4f}"
    assert err_lifted < 0.5 * err_cold, f"err_lifted={err_lifted:.4f}, err_cold={err_cold:.4f}"


def test_burgers_tvd_reference_no_gibbs_at_low_viscosity():
    """MUSCL-Rusanov TVD solver obeys max principle and converges at nu = 0.001 / pi."""
    nu = 0.001 / np.pi
    xg = np.linspace(0.0, 1.0, 257, dtype=np.float64)
    xt_mid = np.stack([xg, np.full_like(xg, 0.5)], axis=1)
    for fn in (lambda x: np.sin(np.pi * x), lambda x: np.sin(2.0 * np.pi * x)):
        u257 = burgers_1d_reference(nu, fn, 0.0, 0.0, nx=257, scheme="tvd")(xt_mid)
        u513 = burgers_1d_reference(nu, fn, 0.0, 0.0, nx=513, scheme="tvd")(xt_mid)
        assert float(np.max(np.abs(u513))) <= 1.005
        rel_conv = float(np.linalg.norm(u257 - u513) / np.linalg.norm(u513))
        assert rel_conv < 0.015, f"rel_conv={rel_conv:.4f}"


def test_burgers_potential_meta_model_at_low_viscosity(tmp_path):
    """Multi-decade HJ-potential meta-model extrapolates cleanly to unseen nu = 0.001 / pi."""
    specs = [
        (0.050, 1.0, 0.0),
        (0.015, 1.0, 0.0),
        (0.004, 1.0, 0.0),
        (0.0008, 1.0, 0.0),
        (0.020, 0.0, 1.0),
        (0.005, 0.0, 1.0),
        (0.001, 0.0, 1.0),
        (0.003, 0.7, 0.5),
    ]
    store = MetaReplayStore(str(tmp_path / "pot"), max_entries=16, max_residual=1e-2, n_points=192)
    for i, (nu, a1, a2) in enumerate(specs):
        def u0(x, a1=a1, a2=a2):
            return a1 * np.sin(np.pi * x) + a2 * np.sin(2.0 * np.pi * x)

        c = make_burgers_condition(
            nu, u0, lambda t: 0.0, lambda t: 0.0, n_ic=32, n_bc=16, rich_condition=True
        )
        itp = burgers_1d_reference(nu, u0, 0.0, 0.0, nx=257, scheme="tvd")
        xt = jax.random.uniform(jax.random.PRNGKey(10 + i), (192, 2))
        snap = FlowSnapshot(
            condition=c.condition,
            coords=np.asarray(xt),
            fields=itp(np.asarray(xt))[:, None],
            ic_vals=c.ic_vals,
            bc_left=c.bc_left,
            bc_right=c.bc_right,
            log_fo=c.log_nu,
            phys_features=c.phys_features,
            pde_residual=1e-4,
            tag=f"p{i}",
        )
        assert store.ingest(snap)

    model = EquationMetaModel(
        latent_dim=32, enc_hidden=64, enc_depth=2, width=64, depth=4, num_freq=2
    )
    params = model.init(
        jax.random.PRNGKey(0), jnp.zeros((4, 2)), jnp.asarray(store.snapshots[0].condition)
    )
    params, _, met = update_burgers_potential_meta_model(
        model, params, store, steps=600, lr=3e-3, n_pde=64,
        w_data=25.0, w_pde=1.0, w_bc=10.0, w_geodesic=0.4, w_geo_z=0.1,
        w_phys=1.0, w_decorr=0.05, seed=0,
    )
    assert met["u_rms"] < 0.08, f"met={met}"

    # Extrapolate to unseen nu = 0.001 / pi (below min train nu = 0.0008!)
    nu_test = 0.001 / np.pi
    def u0_t(x):
        return np.sin(2.0 * np.pi * x)

    cond_t = make_burgers_condition(
        nu_test, u0_t, lambda t: 0.0, lambda t: 0.0, n_ic=32, n_bc=16, rich_condition=True
    )
    itp_t = burgers_1d_reference(nu_test, u0_t, 0.0, 0.0, nx=513, scheme="tvd")
    gx, gt = jnp.meshgrid(
        jnp.linspace(0.0, 1.0, 65), jnp.linspace(0.0, 1.0, 41), indexing="ij"
    )
    xt_eval = jnp.stack([gx.ravel(), gt.ravel()], axis=1)
    u_ref = jnp.asarray(itp_t(np.asarray(xt_eval)))
    ref_n = float(jnp.linalg.norm(u_ref))

    z2, _ = adapt_burgers_potential_latent(
        model, params, cond_t, method="gn", gn_steps=25, n_int=256, seed=9
    )
    u2 = predict_burgers_potential(model, params, xt_eval, z2, jnp.asarray(cond_t.dst_modes))[1]
    err_s2 = float(jnp.linalg.norm(u2 - u_ref) / ref_n)
    assert err_s2 < 0.20, f"err_s2={err_s2:.4f}"

    res_s3 = solve_burgers_potential_with_meta(
        model, params, cond_t, store=store, tol=0.01,
        adapt_method="gn", adapt_steps=25, n_int=512,
        stage3_steps=800, stage3_lr=3e-3, delta_width=64, delta_depth=4,
        causal_eps=0.5, w_bc=10.0, w_oleinik=0.0, rar_candidates=0, seed=9,
    )
    err_s3 = float(jnp.linalg.norm(res_s3.predict_fn(xt_eval) - u_ref) / ref_n)

    # Cold MLP baseline at nu = 0.001 / pi
    cm = MLP(layers=[2, 64, 64, 64, 1])
    cp = BurgersPDE(cm, nu=nu_test)
    cl = PINNLoss(cm, cp, ic_weight=20.0, bc_weight=20.0)
    cs = FBPINNSolver(cm, cp, cl, lr=3e-3)
    cs.init(jax.random.PRNGKey(0))
    xt_i = jax.random.uniform(jax.random.PRNGKey(1), (512, 2), minval=0.002, maxval=0.998)
    xi = jnp.linspace(0.0, 1.0, 64)
    ui = jnp.asarray(u0_t(np.asarray(xi)), dtype=jnp.float32)
    tb = jnp.linspace(0.0, 1.0, 32)
    cfg = TrainingConfig(epochs=600, lr=3e-3, batch_r=256, batch_i=64, batch_b=64)
    cs.train(
        xt_i[:, 0], xt_i[:, 1], xi, ui,
        jnp.concatenate([jnp.zeros_like(tb), jnp.ones_like(tb)]),
        jnp.concatenate([tb, tb]), jnp.zeros(64), config=cfg,
    )
    u_cold = cm.apply(cs.params, xt_eval)[:, 0]
    err_cold = float(jnp.linalg.norm(u_cold - u_ref) / ref_n)

    assert err_s3 <= err_s2 + 1e-3, f"err_s3={err_s3:.4f}, err_s2={err_s2:.4f}"
    assert err_s3 < 0.16, f"err_s3={err_s3:.4f}, err_s2={err_s2:.4f}, err_cold={err_cold:.4f}"
    assert err_s3 * 2.5 < err_cold, f"err_s3={err_s3:.4f}, err_cold={err_cold:.4f}"


def test_tropical_multibranch_potential_sharp_and_coarse_at_low_nu(tmp_path):
    """Tropical Hopf-Lax M=8 potential nails boundary and moving shocks at nu = 0.001 / pi."""
    specs = [
        (0.050, 1.0, 0.0),
        (0.015, 1.0, 0.0),
        (0.004, 1.0, 0.0),
        (0.0008, 1.0, 0.0),
        (0.020, 0.0, 1.0),
        (0.005, 0.0, 1.0),
        (0.001, 0.0, 1.0),
        (0.005, 0.7, 0.4),
        (0.0012, 0.8, 0.3),
        (0.002, 0.5, 0.6),
    ]
    store = MetaReplayStore(str(tmp_path / "trop"), max_entries=16, max_residual=1e-2, n_points=192)
    for i, (nu, a1, a2) in enumerate(specs):
        def u0(x, a1=a1, a2=a2):
            return a1 * np.sin(np.pi * x) + a2 * np.sin(2.0 * np.pi * x)

        c = make_burgers_condition(
            nu, u0, lambda t: 0.0, lambda t: 0.0, n_ic=32, n_bc=16, rich_condition=True
        )
        itp = burgers_1d_reference(nu, u0, 0.0, 0.0, nx=257, scheme="tvd")
        xt = jax.random.uniform(jax.random.PRNGKey(10 + i), (192, 2))
        snap = FlowSnapshot(
            condition=c.condition,
            coords=np.asarray(xt),
            fields=itp(np.asarray(xt))[:, None],
            ic_vals=c.ic_vals,
            bc_left=c.bc_left,
            bc_right=c.bc_right,
            log_fo=c.log_nu,
            phys_features=c.phys_features,
            pde_residual=1e-4,
            tag=f"t{i}",
        )
        assert store.ingest(snap)

    model = EquationMetaModel(
        latent_dim=32, enc_hidden=64, enc_depth=2, width=64, depth=4, out_dim=8, num_freq=2
    )
    params = model.init(
        jax.random.PRNGKey(0), jnp.zeros((4, 2)), jnp.asarray(store.snapshots[0].condition)
    )
    params, _, met = update_burgers_potential_meta_model(
        model, params, store, steps=800, lr=3e-3, n_pde=64,
        w_data=25.0, w_pde=1.0, w_bc=5.0, w_geodesic=0.4, w_geo_z=0.1,
        w_phys=1.0, w_decorr=0.05, seed=0,
    )
    assert met["u_rms"] < 0.03, f"met={met}"

    nu_t = 0.001 / np.pi
    gx, gt = jnp.meshgrid(
        jnp.linspace(0.0, 1.0, 65), jnp.linspace(0.0, 1.0, 41), indexing="ij"
    )
    xt_eval = jnp.stack([gx.ravel(), gt.ravel()], axis=1)

    # Verify epoch-0 equivalence & exact IC u(x, 0) = u0(x)
    def u0_bdy(x):
        return np.sin(np.pi * x)

    cond_bdy = make_burgers_condition(
        nu_t, u0_bdy, lambda t: 0.0, lambda t: 0.0, n_ic=32, n_bc=16, rich_condition=True
    )
    dst_bdy = jnp.asarray(cond_bdy.dst_modes)
    z0_bdy = model.apply(params, jnp.asarray(cond_bdy.condition), method=model.encode)
    s3_chk = TropicalPotentialResidualModel(
        meta_model=model, meta_params=params, z_star=z0_bdy, dst_modes=dst_bdy, nu=nu_t
    )
    p3_chk = s3_chk.init(jax.random.PRNGKey(1), jnp.zeros((4, 2)))
    xg = jnp.linspace(0.0, 1.0, 41)
    xt_ic = jnp.stack([xg, jnp.zeros_like(xg)], axis=1)
    w_s2, u_ic, _, _ = predict_burgers_potential(model, params, xt_ic, z0_bdy, dst_bdy, nu=nu_t)
    assert float(jnp.max(jnp.abs(s3_chk.apply(p3_chk, xt_ic) - w_s2))) < 1e-6
    assert float(jnp.max(jnp.abs(u_ic - jnp.sin(jnp.pi * xg)))) < 1e-3

    # Extrapolated boundary shock: sin(pi*x) @ nu = 0.001 / pi
    itp_bdy = burgers_1d_reference(nu_t, u0_bdy, 0.0, 0.0, nx=513, scheme="tvd")
    u_ref_bdy = jnp.asarray(itp_bdy(np.asarray(xt_eval)))
    z2_bdy, _ = adapt_burgers_potential_latent(
        model, params, cond_bdy, method="gn", gn_steps=25, n_int=256, seed=9
    )
    u2_bdy = predict_burgers_potential(model, params, xt_eval, z2_bdy, dst_bdy, nu=nu_t)[1]
    err_s2_bdy = float(jnp.linalg.norm(u2_bdy - u_ref_bdy) / jnp.linalg.norm(u_ref_bdy))
    res_bdy = solve_burgers_potential_with_meta(
        model, params, cond_bdy, store=store, tol=0.01,
        adapt_steps=25, n_int=512, stage3_steps=800, stage3_lr=3e-3,
        causal_eps=0.5, w_bc=5.0, w_oleinik=0.0, rar_candidates=0, seed=9,
    )
    err_s3_bdy = float(
        jnp.linalg.norm(res_bdy.predict_fn(xt_eval) - u_ref_bdy) / jnp.linalg.norm(u_ref_bdy)
    )
    assert err_s2_bdy < 0.10, f"err_s2_bdy={err_s2_bdy:.4f}"
    assert err_s3_bdy < 0.10, f"err_s3_bdy={err_s3_bdy:.4f}"

    # Extrapolated moving curved shock: 0.6*sin(pi*x) + 0.5*sin(2*pi*x) @ nu = 0.001 / pi
    def u0_mov(x):
        return 0.6 * np.sin(np.pi * x) + 0.5 * np.sin(2.0 * np.pi * x)

    cond_mov = make_burgers_condition(
        nu_t, u0_mov, lambda t: 0.0, lambda t: 0.0, n_ic=32, n_bc=16, rich_condition=True
    )
    dst_mov = jnp.asarray(cond_mov.dst_modes)
    itp_mov = burgers_1d_reference(nu_t, u0_mov, 0.0, 0.0, nx=513, scheme="tvd")
    u_ref_mov = jnp.asarray(itp_mov(np.asarray(xt_eval)))
    z2_mov, _ = adapt_burgers_potential_latent(
        model, params, cond_mov, method="gn", gn_steps=25, n_int=256, seed=9
    )
    u2_mov = predict_burgers_potential(model, params, xt_eval, z2_mov, dst_mov, nu=nu_t)[1]
    err_s2_mov = float(jnp.linalg.norm(u2_mov - u_ref_mov) / jnp.linalg.norm(u_ref_mov))
    res_mov = solve_burgers_potential_with_meta(
        model, params, cond_mov, store=store, tol=0.01,
        adapt_steps=25, n_int=512, stage3_steps=800, stage3_lr=3e-3,
        causal_eps=0.5, w_bc=5.0, w_oleinik=0.0, rar_candidates=0, seed=9,
    )
    err_s3_mov = float(
        jnp.linalg.norm(res_mov.predict_fn(xt_eval) - u_ref_mov) / jnp.linalg.norm(u_ref_mov)
    )
    assert err_s3_mov < 0.22, f"err_s3_mov={err_s3_mov:.4f}, err_s2_mov={err_s2_mov:.4f}"
    assert err_s3_mov < err_s2_mov, f"err_s3_mov={err_s3_mov:.4f}, err_s2_mov={err_s2_mov:.4f}"


def test_burgers_spacetime_fv_conservation(tmp_path):
    """Space-time FV box conservation integrates cleanly and improves Tropical shock solves."""
    boxes = sample_spacetime_boxes(jax.random.PRNGKey(0), 64)
    assert boxes.shape == (64, 4)
    assert bool(jnp.all(boxes[:, 1] > boxes[:, 0]))
    assert bool(jnp.all(boxes[:, 3] > boxes[:, 2]))

    local_boxes = sample_spacetime_boxes(
        jax.random.PRNGKey(1), 64, min_dx=0.03, max_dx=0.08, min_dt=0.04, max_dt=0.10
    )
    dx = local_boxes[:, 1] - local_boxes[:, 0]
    dt = local_boxes[:, 3] - local_boxes[:, 2]
    assert bool(jnp.all((dx >= 0.03) & (dx <= 0.08)))
    assert bool(jnp.all((dt >= 0.04) & (dt <= 0.10)))

    specs = [
        (0.05, 1.0, 0.0),
        (0.01, 1.0, 0.0),
        (0.002, 1.0, 0.0),
        (0.01, 0.0, 1.0),
        (0.002, 0.0, 1.0),
        (0.005, 0.7, 0.35),
    ]
    store = MetaReplayStore(str(tmp_path / "fv"), max_entries=16, max_residual=1.0, n_points=128)
    for i, (nu, a1, a2) in enumerate(specs):
        def u0(x, a1=a1, a2=a2):
            return a1 * np.sin(np.pi * x) + a2 * np.sin(2.0 * np.pi * x)

        c = make_burgers_condition(
            nu, u0, lambda t: 0.0, lambda t: 0.0, n_ic=32, n_bc=16, rich_condition=True
        )
        itp = burgers_1d_reference(nu, u0, 0.0, 0.0, nx=257, scheme="auto")
        xt = jax.random.uniform(jax.random.PRNGKey(100 + i), (128, 2))
        assert store.ingest(FlowSnapshot(
            condition=c.condition, coords=np.asarray(xt), fields=itp(np.asarray(xt))[:, None],
            ic_vals=c.ic_vals, bc_left=c.bc_left, bc_right=c.bc_right,
            log_fo=c.log_nu, phys_features=c.phys_features, pde_residual=1e-4, tag=f"fv{i}",
        ))

    model = EquationMetaModel(
        latent_dim=16, enc_hidden=64, enc_depth=2, width=48, depth=3, out_dim=6, num_freq=2
    )
    params = model.init(
        jax.random.PRNGKey(0), jnp.zeros((4, 2)), jnp.asarray(store.snapshots[0].condition)
    )
    params, _, met = update_burgers_potential_meta_model(
        model, params, store, steps=350, lr=3e-3, n_pde=48, w_fv=1.0, n_fv_boxes=24, seed=0
    )
    assert np.isfinite(met["fv_rms"]) and met["fv_rms"] < 0.25, f"met={met}"

    nu_t = 0.001 / np.pi
    def u0_mov(x):
        return 0.6 * np.sin(np.pi * x) + 0.5 * np.sin(2.0 * np.pi * x)

    cond_t = make_burgers_condition(
        nu_t, u0_mov, lambda t: 0.0, lambda t: 0.0, n_ic=32, n_bc=16, rich_condition=True
    )
    z0 = model.apply(params, jnp.asarray(cond_t.condition), method=model.encode)
    r_fv = burgers_potential_fv_residual(
        model, params, boxes, z0, jnp.asarray(cond_t.dst_modes), nu_t
    )
    assert r_fv.shape == (64,) and bool(jnp.all(jnp.isfinite(r_fv)))

    res = solve_burgers_potential_with_meta(
        model, params, cond_t, tol=1e-4, adapt_steps=15, n_int=256,
        stage3_steps=200, w_fv=2.0, n_fv_boxes=24, seed=0,
    )
    assert res.stage_used in (2, 3)
    assert "fv_rms" in res.metrics and np.isfinite(res.metrics["fv_rms"])


def test_burgers_active_flywheel_selection(tmp_path):
    """Self-supervised active flywheel ranks OOD moving shock above in-distribution sine flow."""
    specs = [
        (0.05, 1.0, 0.0),
        (0.015, 1.0, 0.0),
        (0.05, 0.0, 1.0),
        (0.015, 0.0, 1.0),
    ]
    store = MetaReplayStore(str(tmp_path / "act"), max_entries=16, max_residual=1.0, n_points=128)
    for i, (nu, a1, a2) in enumerate(specs):
        def u0(x, a1=a1, a2=a2):
            return a1 * np.sin(np.pi * x) + a2 * np.sin(2.0 * np.pi * x)

        c = make_burgers_condition(
            nu, u0, lambda t: 0.0, lambda t: 0.0, n_ic=32, n_bc=16, rich_condition=True
        )
        itp = burgers_1d_reference(nu, u0, 0.0, 0.0, nx=257, scheme="auto")
        xt = jax.random.uniform(jax.random.PRNGKey(200 + i), (128, 2))
        assert store.ingest(FlowSnapshot(
            condition=c.condition, coords=np.asarray(xt), fields=itp(np.asarray(xt))[:, None],
            ic_vals=c.ic_vals, bc_left=c.bc_left, bc_right=c.bc_right,
            log_fo=c.log_nu, phys_features=c.phys_features, pde_residual=1e-4, tag=f"a{i}",
        ))

    model = EquationMetaModel(
        latent_dim=16, enc_hidden=64, enc_depth=2, width=48, depth=3, out_dim=6, num_freq=2
    )
    params = model.init(
        jax.random.PRNGKey(0), jnp.zeros((4, 2)), jnp.asarray(store.snapshots[0].condition)
    )
    params, _, _ = update_burgers_potential_meta_model(
        model, params, store, steps=350, lr=3e-3, n_pde=48, seed=0
    )

    c_id = make_burgers_condition(
        0.03, lambda x: np.sin(np.pi * x), lambda t: 0.0, lambda t: 0.0,
        n_ic=32, n_bc=16, rich_condition=True,
    )
    nu_ood = 0.001 / np.pi
    def u0_ood(x):
        return 0.65 * np.sin(np.pi * x) - 0.55 * np.sin(2.0 * np.pi * x)

    c_ood = make_burgers_condition(
        nu_ood, u0_ood, lambda t: 0.0, lambda t: 0.0, n_ic=32, n_bc=16, rich_condition=True
    )

    ranked = select_next_burgers_flow(
        model, params, store, [c_id, c_ood], mode="potential", n_int=128, seed=0
    )
    assert len(ranked) == 2
    assert ranked[0]["index"] == 1, f"Expected OOD moving shock first, got {ranked}"
    assert ranked[0]["score"] > ranked[1]["score"]

    # Ingesting the selected OOD flow and updating reduces its prediction error
    itp_ood = burgers_1d_reference(nu_ood, u0_ood, 0.0, 0.0, nx=257, scheme="tvd")
    xt_eval = _eval_grid(21)
    u_ref = jnp.asarray(itp_ood(np.asarray(xt_eval)))
    diag_before = diagnose_burgers_meta(
        model, params, store, c_ood, u_ref, xt_eval, potential=True, nx=21, nt=21
    )

    xt_s = jax.random.uniform(jax.random.PRNGKey(299), (128, 2))
    assert store.ingest(FlowSnapshot(
        condition=c_ood.condition, coords=np.asarray(xt_s),
        fields=itp_ood(np.asarray(xt_s))[:, None],
        ic_vals=c_ood.ic_vals, bc_left=c_ood.bc_left, bc_right=c_ood.bc_right,
        log_fo=c_ood.log_nu, phys_features=c_ood.phys_features,
        pde_residual=1e-4, tag="acquired_ood",
    ))
    params_after, _, _ = update_burgers_potential_meta_model(
        model, params, store, steps=250, lr=3e-3, n_pde=48, w_fv=1.0, n_fv_boxes=24, seed=1
    )
    diag_after = diagnose_burgers_meta(
        model, params_after, store, c_ood, u_ref, xt_eval, potential=True, nx=21, nt=21
    )
    assert diag_after["rel_l2"] < diag_before["rel_l2"], (
        f"before={diag_before['rel_l2']:.4f}, after={diag_after['rel_l2']:.4f}"
    )
