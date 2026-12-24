"""CPU tests for Mixture-of-Smooth-Charts and the 1-D Compressible Euler meta-model."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from underPINN.meta import (
    FlowSnapshot,
    MetaReplayStore,
    MixtureOfChartsMetaModel,
    MixtureOfChartsResidualModel,
    diagnose_euler_meta,
    euler_1d_reference,
    euler_1d_reference_fn,
    make_euler_condition,
    solve_euler_with_meta,
    update_euler_meta_model,
)
from underPINN.utils.riemann import exact_riemann_1d


def _sod_ic(x):
    x = np.asarray(x, dtype=np.float64)
    return (
        np.where(x < 0.5, 1.0, 0.125),
        np.zeros_like(x),
        np.where(x < 0.5, 1.0, 0.1),
    )


def _riemann_ic(left, right, x0):
    def _ic(x):
        x = np.asarray(x, dtype=np.float64)
        le = x < x0
        return (
            np.where(le, left[0], right[0]),
            np.where(le, left[1], right[1]),
            np.where(le, left[2], right[2]),
        )

    return _ic


def test_euler_hllc_reference_matches_exact_sod():
    """MUSCL-TVD + HLLC solver matches exact Sod solution and handles double-diaphragm ICs."""
    xc, tc, grid = euler_1d_reference(_sod_ic, nx=256, nt=41, t_final=0.2, gamma=1.4)
    assert grid.shape == (256, 41, 3)
    assert float(np.min(grid[..., 0])) > 0.0
    assert float(np.min(grid[..., 2])) > 0.0
    assert np.all(np.isfinite(grid))

    re, ue, pe = exact_riemann_1d(xc, 0.2, 0.5, 1.4, (1.0, 0.0, 1.0), (0.125, 0.0, 0.1))
    rel_rho = float(np.linalg.norm(grid[:, -1, 0] - re) / np.linalg.norm(re))
    rel_u = float(np.linalg.norm(grid[:, -1, 1] - ue) / np.linalg.norm(ue))
    rel_p = float(np.linalg.norm(grid[:, -1, 2] - pe) / np.linalg.norm(pe))
    assert rel_rho < 0.02, f"rel_rho={rel_rho:.4f}"
    assert rel_u < 0.05, f"rel_u={rel_u:.4f}"
    assert rel_p < 0.02, f"rel_p={rel_p:.4f}"

    # Non-Riemann double-diaphragm IC check
    def _double_ic(x):
        x = np.asarray(x, dtype=np.float64)
        rho = np.where((x > 0.3) & (x < 0.7), 0.2, 1.0)
        u = np.zeros_like(x)
        p = np.where((x > 0.3) & (x < 0.7), 0.15, 1.0)
        return rho, u, p

    itp = euler_1d_reference_fn(_double_ic, nx=128, nt=21, t_final=0.1)
    pts = np.stack([np.linspace(0.05, 0.95, 32), np.full(32, 0.5)], axis=-1)
    vals = itp(pts)
    assert vals.shape == (32, 3)
    assert np.all(np.isfinite(vals))
    assert float(np.min(vals[:, 0])) > 0.0 and float(np.min(vals[:, 2])) > 0.0


def test_mixture_of_charts_architecture_and_zero_init():
    """MixtureOfChartsMetaModel weights form a simplex and ResidualModel matches Stage 2 at init."""
    model = MixtureOfChartsMetaModel(
        latent_dim=16, enc_hidden=64, enc_depth=2, width=48, depth=3,
        out_dim=3, num_charts=6, num_freq=2, tau=0.08,
    )
    xt = jax.random.uniform(jax.random.PRNGKey(0), (32, 2))
    c = jax.random.normal(jax.random.PRNGKey(1), (12,))
    params = model.init(jax.random.PRNGKey(2), xt, c)

    z = model.apply(params, c, method=model.encode)
    y_call = model.apply(params, xt, c)
    y_dec = model.apply(params, xt, z, method=model.decode)
    assert y_call.shape == (32, 3)
    assert float(jnp.max(jnp.abs(y_call - y_dec))) < 1e-6

    s, vals = model.apply(params, xt, z, method=model.decode_parts)
    w = model.apply(params, xt, z, method=model.chart_weights)
    assert s.shape == (32, 6) and vals.shape == (32, 6, 3) and w.shape == (32, 6)
    assert bool(jnp.all(w >= 0.0))
    assert float(jnp.max(jnp.abs(jnp.sum(w, axis=-1) - 1.0))) < 1e-5

    res_model = MixtureOfChartsResidualModel(
        meta_model=model, meta_params=params, z_star=z, width=48, depth=3
    )
    res_params = res_model.init(jax.random.PRNGKey(3), xt)
    y_res = res_model.apply(res_params, xt)
    assert float(jnp.max(jnp.abs(y_res - y_dec))) < 1e-6


def test_euler_moc_meta_end_to_end(tmp_path):
    """6-flow Euler replay store round-trips on disk and MoC generalizes to an unseen shock tube."""
    train_specs = [
        ((1.0, 0.0, 1.0), (0.125, 0.0, 0.10), 0.50),
        ((1.2, 0.0, 1.4), (0.20, 0.0, 0.15), 0.40),
        ((0.9, 0.0, 0.8), (0.15, 0.0, 0.12), 0.60),
        ((1.5, 0.0, 1.8), (0.30, 0.0, 0.20), 0.45),
        ((0.8, 0.0, 1.2), (0.10, 0.0, 0.08), 0.55),
        ((1.0, 0.2, 1.0), (0.20, 0.0, 0.15), 0.50),
    ]
    store = MetaReplayStore(str(tmp_path / "euler"), max_entries=16, max_residual=1.0, n_points=192)
    rng = np.random.default_rng(0)
    for i, (L, R, x0) in enumerate(train_specs):
        cond = make_euler_condition(L, R, x0=x0, gamma=1.4, t_final=0.2, n_ic=64, n_bc=32)
        itp = euler_1d_reference_fn(_riemann_ic(L, R, x0), nx=192, nt=41, t_final=0.2)
        xt = np.stack(
            [rng.uniform(0.01, 0.99, 192), rng.uniform(0.0, 1.0, 192)], axis=-1
        ).astype(np.float32)
        vals = itp(xt)
        assert store.ingest(FlowSnapshot(
            condition=cond.condition,
            coords=xt,
            fields=vals,
            ic_vals=cond.ic_vals,
            bc_left=cond.bc_left,
            bc_right=cond.bc_right,
            log_fo=float(np.log(L[2] / R[2])),
            phys_features=cond.phys_features,
            pde_residual=1e-4,
            tag=f"e{i}",
        ))

    # Disk round-trip check for 3-channel Euler snapshots
    store.save()
    store_loaded = MetaReplayStore(str(tmp_path / "euler"))
    assert store_loaded.load() == len(train_specs)
    assert store_loaded.snapshots[0].fields.shape == (192, 3)
    assert store_loaded.snapshots[0].ic_vals.shape == (64, 3)
    assert store_loaded.snapshots[0].bc_left.shape == (32, 3)

    model = MixtureOfChartsMetaModel(
        latent_dim=16, enc_hidden=64, enc_depth=2, width=48, depth=3,
        out_dim=3, num_charts=6, num_freq=2, tau=0.08,
    )
    params = model.init(
        jax.random.PRNGKey(0), jnp.zeros((4, 2)), jnp.asarray(store_loaded.snapshots[0].condition)
    )
    params, _, met = update_euler_meta_model(
        model, params, store_loaded, t_final=0.2, gamma=1.4,
        steps=450, lr=3e-3, n_boxes=24, seed=0,
    )
    assert np.isfinite(met["data_rms"]) and met["data_rms"] < 0.10, f"met={met}"

    # Unseen shifted Riemann problem
    L_t, R_t, x0_t = (1.15, 0.05, 1.25), (0.16, -0.05, 0.11), 0.48
    cond_t = make_euler_condition(L_t, R_t, x0=x0_t, gamma=1.4, t_final=0.2, n_ic=64, n_bc=32)
    xg = np.linspace(0.02, 0.98, 49, dtype=np.float32)
    tg = np.linspace(0.05, 1.0, 16, dtype=np.float32)
    XX, TT = np.meshgrid(xg, tg, indexing="ij")
    xt_ev = jnp.asarray(np.stack([XX.ravel(), TT.ravel()], axis=-1))
    ref_ev = np.zeros((len(xg), len(tg), 3), dtype=np.float32)
    for j, t_n in enumerate(tg):
        r, u, p = exact_riemann_1d(xg, float(t_n * 0.2), x0_t, 1.4, L_t, R_t)
        ref_ev[:, j, 0], ref_ev[:, j, 1], ref_ev[:, j, 2] = r, u, p
    ref_ev = jnp.asarray(ref_ev.reshape(-1, 3))

    res = solve_euler_with_meta(
        model, params, cond_t, store=store_loaded, tol=1e-3,
        adapt_steps=20, n_boxes=64, stage3_steps=200, seed=0,
    )
    pred = res.predict_fn(xt_ev)
    assert pred.shape == ref_ev.shape
    assert bool(jnp.all(jnp.isfinite(pred)))
    assert float(jnp.min(pred[:, 0])) > 0.0
    assert float(jnp.min(pred[:, 2])) > 0.0

    rel_rho = float(jnp.linalg.norm(pred[:, 0] - ref_ev[:, 0]) / jnp.linalg.norm(ref_ev[:, 0]))
    rel_p = float(jnp.linalg.norm(pred[:, 2] - ref_ev[:, 2]) / jnp.linalg.norm(ref_ev[:, 2]))
    assert rel_rho < 0.15, f"rel_rho={rel_rho:.4f}"
    assert rel_p < 0.15, f"rel_p={rel_p:.4f}"

    diag = diagnose_euler_meta(
        model, params, store_loaded, cond_t, ref_ev, xt_ev, z=res.z_star
    )
    assert "chart_entropy" in diag and "active_charts" in diag
    assert diag["active_charts"] >= 2, f"diag={diag}"
    assert np.isfinite(diag["fv_rms"]) and np.isfinite(diag["ent_rms"])
