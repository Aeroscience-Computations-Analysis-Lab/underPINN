"""Continual equation meta-learning pipeline for the 1-D Heat / Diffusion PDE."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from underPINN.callbacks.base import Callback
from underPINN.core.config import TrainingConfig
from underPINN.losses.loss import PINNLoss
from underPINN.meta.models import EquationMetaModel, ResidualCorrectedModel
from underPINN.meta.store import FlowSnapshot, MetaReplayStore
from underPINN.pde.diffusion import DiffusionPDE
from underPINN.solver.fbpinn import FBPINNSolver


def fourier_number(alpha: float, L: float = 1.0, T: float = 1.0) -> float:
    """Dimensionless Fourier number ``Fo = alpha * T / L^2``."""
    return float(alpha) * float(T) / (float(L) ** 2)


def nondim_coords(x, t, L: float = 1.0, T: float = 1.0) -> jnp.ndarray:
    """Pack physical ``(x, t)`` into nondimensional ``(N, 2)`` coordinates in ``[0, 1]^2``."""
    return jnp.stack(
        [jnp.asarray(x, dtype=jnp.float32) / float(L),
         jnp.asarray(t, dtype=jnp.float32) / float(T)],
        axis=-1,
    )


@dataclass
class Diffusion1DCondition:
    """Nondimensional condition bundle for one 1-D heat/diffusion problem."""
    condition: np.ndarray
    ic_vals: np.ndarray
    bc_left: np.ndarray
    bc_right: np.ndarray
    x_ic: np.ndarray
    t_bc: np.ndarray
    fo: float
    log_fo: float
    phys_features: np.ndarray
    L: float = 1.0
    T: float = 1.0


@dataclass
class MetaSolveResult:
    """Result returned by :func:`solve_with_meta` automatic Stage 1→2→3 escalation."""
    stage_used: int
    predict_fn: Callable[[jnp.ndarray], jnp.ndarray]
    z_star: jnp.ndarray
    metrics: dict
    meta_params: Any
    ingested: bool
    wall_time_s: float
    pinn_loss_hist: Optional[list] = None


def make_diffusion_condition(
    alpha: float,
    u0_fn: Callable,
    bc_left_fn: Callable,
    bc_right_fn: Callable,
    *,
    L: float = 1.0,
    T: float = 1.0,
    n_ic: int = 64,
    n_bc: int = 32,
) -> Diffusion1DCondition:
    """Sample physical IC/BC functions into a nondimensional condition vector."""
    fo = fourier_number(alpha, L=L, T=T)
    log_fo = float(np.log(max(fo, 1e-12)))

    x_ic = np.linspace(0.0, 1.0, int(n_ic), dtype=np.float32)
    t_bc = np.linspace(0.0, 1.0, int(n_bc), dtype=np.float32)

    u0 = np.broadcast_to(
        np.asarray(u0_fn(x_ic * float(L)), dtype=np.float32), (int(n_ic),)
    ).copy()
    bc_l = np.broadcast_to(
        np.asarray(bc_left_fn(t_bc * float(T)), dtype=np.float32), (int(n_bc),)
    ).copy()
    bc_r = np.broadcast_to(
        np.asarray(bc_right_fn(t_bc * float(T)), dtype=np.float32), (int(n_bc),)
    ).copy()

    dx = 1.0 / max(int(n_ic) - 1, 1)
    grad_rms = float(np.sqrt(np.mean((np.diff(u0) / dx) ** 2)))
    phys_features = np.array(
        [log_fo, float(np.mean(u0)), grad_rms, float(np.mean(bc_r - bc_l))],
        dtype=np.float32,
    )
    condition = np.concatenate([[log_fo], u0, bc_l, bc_r]).astype(np.float32)
    return Diffusion1DCondition(
        condition=condition,
        ic_vals=u0,
        bc_left=bc_l,
        bc_right=bc_r,
        x_ic=x_ic,
        t_bc=t_bc,
        fo=fo,
        log_fo=log_fo,
        phys_features=phys_features,
        L=float(L),
        T=float(T),
    )


def diffusion_1d_analytical(
    xt: jnp.ndarray,
    fo: float,
    fourier_coeffs: Sequence[float],
    bc_left: float = 0.0,
    bc_right: float = 0.0,
) -> jnp.ndarray:
    """Exact 1-D heat solution on ``[0, 1]^2`` for sine series + constant Dirichlet BCs."""
    x = xt[:, 0]
    t = xt[:, 1]
    u = float(bc_left) + (float(bc_right) - float(bc_left)) * x
    for idx, coeff in enumerate(fourier_coeffs):
        k = float(idx + 1)
        u = u + float(coeff) * jnp.sin(k * jnp.pi * x) * jnp.exp(
            -((k * jnp.pi) ** 2) * fo * t
        )
    return u


def _anchor_coords(n_ic: int, n_bc: int) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    x_ic = jnp.linspace(0.0, 1.0, n_ic, dtype=jnp.float32)
    t_bc = jnp.linspace(0.0, 1.0, n_bc, dtype=jnp.float32)
    xt_ic = jnp.stack([x_ic, jnp.zeros_like(x_ic)], axis=1)
    xt_bcl = jnp.stack([jnp.zeros_like(t_bc), t_bc], axis=1)
    xt_bcr = jnp.stack([jnp.ones_like(t_bc), t_bc], axis=1)
    return xt_ic, xt_bcl, xt_bcr


def _cross_cov_penalty(z_phys: jnp.ndarray, z_free: jnp.ndarray) -> jnp.ndarray:
    """Mean squared cross-covariance between ``z_phys`` and ``z_free`` across a batch."""
    if z_phys.shape[0] < 2 or z_free.shape[1] == 0:
        return jnp.asarray(0.0, dtype=jnp.float32)
    zp = z_phys - jnp.mean(z_phys, axis=0, keepdims=True)
    zf = z_free - jnp.mean(z_free, axis=0, keepdims=True)
    cov = (zp.T @ zf) / float(z_phys.shape[0])
    return jnp.mean(cov ** 2)


def _lm_gn_adapt(residual_vec_fn, z0: jnp.ndarray, *, gn_steps: int, damping: float):
    """Levenberg-Marquardt Gauss-Newton solver on a compact latent vector ``z``."""
    d_z = z0.shape[0]
    eye_min = 1e-6 * jnp.ones((d_z,), dtype=z0.dtype)

    def body(carry, _):
        z, lam = carry
        r0 = residual_vec_fn(z)
        obj0 = 0.5 * jnp.sum(r0 ** 2)
        J = jax.jacfwd(residual_vec_fn)(z)
        JTJ = J.T @ J
        g = J.T @ r0
        diag = jnp.diag(jnp.diag(JTJ) + eye_min)
        dz = jnp.linalg.solve(JTJ + lam * diag, -g)
        z_cand = z + dz
        r1 = residual_vec_fn(z_cand)
        obj1 = 0.5 * jnp.sum(r1 ** 2)
        accept = jnp.isfinite(obj1) & (obj1 < obj0)
        z_next = jnp.where(accept, z_cand, z)
        lam_next = jnp.where(
            accept, jnp.maximum(lam * 0.3, 1e-6), jnp.minimum(lam * 3.0, 1e4)
        )
        return (z_next, lam_next), jnp.where(accept, obj1, obj0)

    (z_star, _), _ = jax.jit(
        lambda zi, l0: jax.lax.scan(body, (zi, l0), None, length=gn_steps)
    )(z0, jnp.asarray(damping, dtype=z0.dtype))
    return z_star


def _latent_prior_stats(
    meta_model: EquationMetaModel, params, store: Optional[MetaReplayStore]
) -> Optional[Tuple[jnp.ndarray, jnp.ndarray]]:
    """Return empirical ``(mu_z, sigma_z)`` over stored replay snapshots, if available."""
    if store is None or len(store) == 0:
        return None
    conds = jnp.asarray(np.stack([s.condition for s in store.snapshots]), dtype=jnp.float32)
    zs = jax.vmap(lambda c: meta_model.apply(params, c, method=meta_model.encode))(conds)
    mu_z = jnp.mean(zs, axis=0)
    sigma_z = jnp.maximum(jnp.std(zs, axis=0), 0.25)
    return jax.lax.stop_gradient(mu_z), jax.lax.stop_gradient(sigma_z)


def diffusion_residual(
    meta_model: EquationMetaModel,
    params,
    xt: jnp.ndarray,
    z: jnp.ndarray,
    fo,
) -> jnp.ndarray:
    """Compute nondimensional ``u_t - Fo * u_xx`` using single-pass ``jvp(vjp)``."""
    def u_single(xy_i):
        return meta_model.apply(
            params, xy_i[None, :], z, method=meta_model.decode
        )[0, 0]

    def per_point(xy_i):
        def grad_only(pt):
            return jax.vjp(u_single, pt)[1](jnp.asarray(1.0, dtype=pt.dtype))[0]

        grad_vec, jvp_out = jax.jvp(
            grad_only, (xy_i,), (jnp.array([1.0, 0.0], dtype=xy_i.dtype),)
        )
        return grad_vec[1] - fo * jvp_out[0]

    return jax.vmap(per_point)(xt)


def predict_zero_shot(
    meta_model: EquationMetaModel,
    params,
    xt: jnp.ndarray,
    condition: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Stage 1: instant zero-shot operator prediction and initial latent code."""
    c = jnp.asarray(condition, dtype=jnp.float32)
    z0 = meta_model.apply(params, c, method=meta_model.encode)
    u_pred = meta_model.apply(params, xt, z0, method=meta_model.decode)[:, 0]
    return u_pred, z0


def _eval_condition_metrics(
    meta_model: EquationMetaModel,
    params,
    z: jnp.ndarray,
    cond: Diffusion1DCondition,
    xt_int: jnp.ndarray,
    w_pde: float,
    w_ic: float,
    w_bc: float,
) -> dict:
    xt_ic, xt_bcl, xt_bcr = _anchor_coords(len(cond.ic_vals), len(cond.bc_left))
    u0 = jnp.asarray(cond.ic_vals, dtype=jnp.float32)
    bcl = jnp.asarray(cond.bc_left, dtype=jnp.float32)
    bcr = jnp.asarray(cond.bc_right, dtype=jnp.float32)
    fo = jnp.asarray(cond.fo, dtype=jnp.float32)

    res = diffusion_residual(meta_model, params, xt_int, z, fo)
    l_pde = jnp.mean(res ** 2)
    u_ic = meta_model.apply(params, xt_ic, z, method=meta_model.decode)[:, 0]
    u_bcl = meta_model.apply(params, xt_bcl, z, method=meta_model.decode)[:, 0]
    u_bcr = meta_model.apply(params, xt_bcr, z, method=meta_model.decode)[:, 0]
    l_ic = jnp.mean((u_ic - u0) ** 2)
    l_bc = 0.5 * (jnp.mean((u_bcl - bcl) ** 2) + jnp.mean((u_bcr - bcr) ** 2))
    total = w_pde * l_pde + w_ic * l_ic + w_bc * l_bc
    return {
        "total_loss": float(total),
        "pde_rms": float(jnp.sqrt(l_pde)),
        "ic_rms": float(jnp.sqrt(l_ic)),
        "bc_rms": float(jnp.sqrt(l_bc)),
    }


def adapt_latent(
    meta_model: EquationMetaModel,
    params,
    cond: Diffusion1DCondition,
    *,
    method: str = "gn",
    gn_steps: int = 25,
    damping: float = 1e-2,
    steps: int = 200,
    lr: float = 2e-2,
    n_int: int = 128,
    w_pde: float = 1.0,
    w_ic: float = 20.0,
    w_bc: float = 20.0,
    w_z: float = 5e-3,
    seed: int = 0,
) -> Tuple[jnp.ndarray, dict]:
    """Stage 2: freeze ``params`` and optimize only ``z`` (``"gn"`` or ``"adam"``)."""
    params_frozen = jax.lax.stop_gradient(params)
    z0 = meta_model.apply(
        params_frozen, jnp.asarray(cond.condition, dtype=jnp.float32), method=meta_model.encode
    )
    xt_ic, xt_bcl, xt_bcr = _anchor_coords(len(cond.ic_vals), len(cond.bc_left))
    u0 = jnp.asarray(cond.ic_vals, dtype=jnp.float32)
    bcl = jnp.asarray(cond.bc_left, dtype=jnp.float32)
    bcr = jnp.asarray(cond.bc_right, dtype=jnp.float32)
    fo = jnp.asarray(cond.fo, dtype=jnp.float32)
    xt_int = jax.random.uniform(jax.random.PRNGKey(seed), (n_int, 2), minval=0.01, maxval=0.99)

    mode = method.lower()
    if mode == "gn":
        s_pde = float(np.sqrt(w_pde / max(n_int, 1)))
        s_ic = float(np.sqrt(w_ic / max(len(cond.ic_vals), 1)))
        s_bc = float(np.sqrt(0.5 * w_bc / max(len(cond.bc_left), 1)))
        s_z = float(np.sqrt(w_z / max(int(z0.shape[0]), 1))) if w_z > 0.0 else 0.0

        def residual_vec(z):
            res = diffusion_residual(meta_model, params_frozen, xt_int, z, fo)
            u_ic = meta_model.apply(params_frozen, xt_ic, z, method=meta_model.decode)[:, 0]
            u_bcl = meta_model.apply(params_frozen, xt_bcl, z, method=meta_model.decode)[:, 0]
            u_bcr = meta_model.apply(params_frozen, xt_bcr, z, method=meta_model.decode)[:, 0]
            parts = [s_pde * res, s_ic * (u_ic - u0), s_bc * (u_bcl - bcl), s_bc * (u_bcr - bcr)]
            if w_z > 0.0:
                parts.append(s_z * (z - z0))
            return jnp.concatenate(parts)

        z_star = _lm_gn_adapt(residual_vec, z0, gn_steps=gn_steps, damping=damping)
    elif mode == "adam":
        opt = optax.adam(lr)
        opt_state = opt.init(z0)

        def loss_fn(z):
            res = diffusion_residual(meta_model, params_frozen, xt_int, z, fo)
            u_ic = meta_model.apply(params_frozen, xt_ic, z, method=meta_model.decode)[:, 0]
            u_bcl = meta_model.apply(params_frozen, xt_bcl, z, method=meta_model.decode)[:, 0]
            u_bcr = meta_model.apply(params_frozen, xt_bcr, z, method=meta_model.decode)[:, 0]
            total = (
                w_pde * jnp.mean(res ** 2)
                + w_ic * jnp.mean((u_ic - u0) ** 2)
                + 0.5 * w_bc * (jnp.mean((u_bcl - bcl) ** 2) + jnp.mean((u_bcr - bcr) ** 2))
            )
            if w_z > 0.0:
                total = total + w_z * jnp.mean((z - z0) ** 2)
            return total

        def scan_body(carry, _):
            z, s = carry
            val, g = jax.value_and_grad(loss_fn)(z)
            upd, s_new = opt.update(g, s, z)
            return (optax.apply_updates(z, upd), s_new), val

        (z_star, _), _ = jax.jit(
            lambda zi, si: jax.lax.scan(scan_body, (zi, si), None, length=steps)
        )(z0, opt_state)
    else:
        raise ValueError(f"Unknown adapt_latent method '{method}'; expected 'gn' or 'adam'")

    metrics = _eval_condition_metrics(
        meta_model, params_frozen, z_star, cond, xt_int, w_pde, w_ic, w_bc
    )
    return z_star, metrics


def build_warm_started_pinn(
    meta_model: EquationMetaModel,
    params,
    z_star: jnp.ndarray,
    delta_layers: Sequence[int] = (64, 64, 1),
) -> ResidualCorrectedModel:
    """Stage 3: wrap frozen ``f_theta(xt, z*)`` with a zero-init residual PINN."""
    return ResidualCorrectedModel(
        meta_model=meta_model,
        meta_params=params,
        z_star=z_star,
        delta_layers=tuple(int(w) for w in delta_layers),
    )


def update_meta_model(
    meta_model: EquationMetaModel,
    params,
    store: MetaReplayStore,
    *,
    steps: int = 400,
    lr: float = 2e-3,
    n_pde: int = 64,
    batch_runs: Optional[int] = None,
    w_data: float = 10.0,
    w_icbc: float = 10.0,
    w_pde: float = 0.5,
    w_geodesic: float = 0.5,
    w_geo_z: float = 0.1,
    w_phys: float = 1.0,
    w_decorr: float = 0.05,
    w_distill: float = 0.0,
    w_z_reg: float = 1e-4,
    opt_state=None,
    seed: int = 0,
):
    """Stage 4: zero-drift amortized replay update with condition-space geodesics.

    Supports fixed-size mini-batch replay (``batch_runs``), cross-covariance
    disentanglement between ``z_phys`` and ``z_free`` (``w_decorr``), and
    functional anti-forgetting distillation against the pre-update model (``w_distill``).
    """
    if len(store) == 0:
        raise ValueError("Cannot update meta-model from an empty MetaReplayStore")

    conds = jnp.asarray(np.stack([s.condition for s in store.snapshots]), dtype=jnp.float32)
    coords = jnp.asarray(np.stack([s.coords for s in store.snapshots]), dtype=jnp.float32)
    fields = jnp.asarray(np.stack([s.fields[:, 0] for s in store.snapshots]), dtype=jnp.float32)
    ic_vals = jnp.asarray(np.stack([s.ic_vals for s in store.snapshots]), dtype=jnp.float32)
    bc_left = jnp.asarray(np.stack([s.bc_left for s in store.snapshots]), dtype=jnp.float32)
    bc_right = jnp.asarray(np.stack([s.bc_right for s in store.snapshots]), dtype=jnp.float32)
    log_fos = jnp.asarray([s.log_fo for s in store.snapshots], dtype=jnp.float32)
    fos = jnp.exp(log_fos)
    phys_feats = jnp.asarray(
        np.stack([s.phys_features for s in store.snapshots]), dtype=jnp.float32
    )

    n_runs = conds.shape[0]
    eff_batch = n_runs if (batch_runs is None or batch_runs >= n_runs) else max(2, int(batch_runs))
    n_phys = min(phys_feats.shape[1], meta_model.latent_dim)
    xt_ic, xt_bcl, xt_bcr = _anchor_coords(ic_vals.shape[1], bc_left.shape[1])

    def decode_batch(p, xt_s, z_s):
        return meta_model.apply(p, xt_s, z_s, method=meta_model.decode)[:, 0]

    use_distill = (w_distill > 0.0) and (n_runs >= 2)
    if use_distill:
        old_zs = jax.vmap(lambda c: meta_model.apply(params, c, method=meta_model.encode))(conds)
        old_preds = jax.lax.stop_gradient(
            jax.vmap(decode_batch, in_axes=(None, 0, 0))(params, coords, old_zs)
        )
    else:
        old_preds = fields

    opt = optax.adam(lr)
    if opt_state is None:
        opt_state = opt.init(params)

    def loss_fn(p, rng):
        k_sub, k_pde, k_i, k_j, k_lam, k_geo = jax.random.split(rng, 6)
        if eff_batch < n_runs:
            replay_idx = jax.random.choice(
                k_sub, n_runs - 1, shape=(eff_batch - 1,), replace=False
            )
            idx = jnp.concatenate([jnp.array([n_runs - 1]), replay_idx])
        else:
            idx = jnp.arange(n_runs)

        c_b = conds[idx]
        xy_b = coords[idx]
        u_b = fields[idx]
        ic_b = ic_vals[idx]
        bcl_b = bc_left[idx]
        bcr_b = bc_right[idx]
        lfo_b = log_fos[idx]
        fo_b = fos[idx]
        pf_b = phys_feats[idx]

        zs = jax.vmap(lambda c: meta_model.apply(p, c, method=meta_model.encode))(c_b)
        pred_data = jax.vmap(decode_batch, in_axes=(None, 0, 0))(p, xy_b, zs)
        l_data = jnp.mean((pred_data - u_b) ** 2)

        pred_ic = jax.vmap(lambda z: decode_batch(p, xt_ic, z))(zs)
        pred_bcl = jax.vmap(lambda z: decode_batch(p, xt_bcl, z))(zs)
        pred_bcr = jax.vmap(lambda z: decode_batch(p, xt_bcr, z))(zs)
        l_icbc = (
            jnp.mean((pred_ic - ic_b) ** 2)
            + 0.5 * jnp.mean((pred_bcl - bcl_b) ** 2)
            + 0.5 * jnp.mean((pred_bcr - bcr_b) ** 2)
        )

        xt_pde = jax.random.uniform(k_pde, (eff_batch, n_pde, 2), minval=0.01, maxval=0.99)
        res = jax.vmap(diffusion_residual, in_axes=(None, None, 0, 0, 0))(
            meta_model, p, xt_pde, zs, fo_b
        )
        l_pde = jnp.mean(res ** 2)

        # Nonlinear-safe condition-space geodesic mixing
        if eff_batch >= 2 and w_geodesic > 0.0:
            idx_i = jax.random.randint(k_i, (eff_batch,), 0, eff_batch)
            offset = jax.random.randint(k_j, (eff_batch,), 1, eff_batch)
            idx_j = (idx_i + offset) % eff_batch
            lam = jax.random.uniform(k_lam, (eff_batch,), minval=0.2, maxval=0.8)

            c_mix = lam[:, None] * c_b[idx_i] + (1.0 - lam[:, None]) * c_b[idx_j]
            z_lin = lam[:, None] * zs[idx_i] + (1.0 - lam[:, None]) * zs[idx_j]
            z_mix = jax.vmap(lambda c: meta_model.apply(p, c, method=meta_model.encode))(c_mix)

            fo_mix = jnp.exp(lam * lfo_b[idx_i] + (1.0 - lam) * lfo_b[idx_j])
            u0_mix = lam[:, None] * ic_b[idx_i] + (1.0 - lam[:, None]) * ic_b[idx_j]
            bcl_mix = lam[:, None] * bcl_b[idx_i] + (1.0 - lam[:, None]) * bcl_b[idx_j]
            bcr_mix = lam[:, None] * bcr_b[idx_i] + (1.0 - lam[:, None]) * bcr_b[idx_j]

            xt_geo = jax.random.uniform(k_geo, (eff_batch, n_pde, 2), minval=0.01, maxval=0.99)
            res_mix = jax.vmap(diffusion_residual, in_axes=(None, None, 0, 0, 0))(
                meta_model, p, xt_geo, z_mix, fo_mix
            )
            ic_mix = jax.vmap(lambda z: decode_batch(p, xt_ic, z))(z_mix)
            bcl_p = jax.vmap(lambda z: decode_batch(p, xt_bcl, z))(z_mix)
            bcr_p = jax.vmap(lambda z: decode_batch(p, xt_bcr, z))(z_mix)
            l_geo = (
                jnp.mean(res_mix ** 2)
                + jnp.mean((ic_mix - u0_mix) ** 2)
                + 0.5 * jnp.mean((bcl_p - bcl_mix) ** 2)
                + 0.5 * jnp.mean((bcr_p - bcr_mix) ** 2)
                + w_geo_z * jnp.mean((z_mix - z_lin) ** 2)
            )
        else:
            l_geo = jnp.asarray(0.0, dtype=jnp.float32)

        l_phys = jnp.mean((zs[:, :n_phys] - pf_b[:, :n_phys]) ** 2)
        if zs.shape[1] > n_phys:
            l_zreg = jnp.mean(zs[:, n_phys:] ** 2)
            l_decorr = _cross_cov_penalty(zs[:, :n_phys], zs[:, n_phys:])
        else:
            l_zreg = jnp.asarray(0.0, dtype=jnp.float32)
            l_decorr = jnp.asarray(0.0, dtype=jnp.float32)

        if use_distill:
            is_old = (idx < n_runs - 1).astype(jnp.float32)[:, None]
            l_distill = jnp.sum(is_old * (pred_data - old_preds[idx]) ** 2) / (
                jnp.sum(is_old) * pred_data.shape[1] + 1e-8
            )
        else:
            l_distill = jnp.asarray(0.0, dtype=jnp.float32)

        total = (
            w_data * l_data
            + w_icbc * l_icbc
            + w_pde * l_pde
            + w_geodesic * l_geo
            + w_phys * l_phys
            + w_decorr * l_decorr
            + w_distill * l_distill
            + w_z_reg * l_zreg
        )
        return total, (l_data, l_icbc, l_pde, l_geo, l_phys, l_decorr, l_distill)

    def scan_body(carry, rng):
        p, s = carry
        (val, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, rng)
        upd, s_new = opt.update(g, s, p)
        return (optax.apply_updates(p, upd), s_new), (val, aux)

    keys = jax.random.split(jax.random.PRNGKey(seed), steps)
    (new_params, new_opt_state), (vals, auxs) = jax.jit(
        lambda p0, s0, ks: jax.lax.scan(scan_body, (p0, s0), ks)
    )(params, opt_state, keys)

    l_data, l_icbc, l_pde, l_geo, l_phys, l_decorr, l_distill = auxs
    metrics = {
        "loss": float(vals[-1]),
        "data_rms": float(jnp.sqrt(l_data[-1])),
        "icbc_rms": float(jnp.sqrt(l_icbc[-1])),
        "pde_rms": float(jnp.sqrt(l_pde[-1])),
        "geodesic_rms": float(jnp.sqrt(l_geo[-1])),
        "phys_rms": float(jnp.sqrt(l_phys[-1])),
        "decorr": float(l_decorr[-1]),
        "distill_rms": float(jnp.sqrt(l_distill[-1])),
    }
    return new_params, new_opt_state, metrics


def geodesic_physics_check(
    meta_model: EquationMetaModel,
    params,
    c1: np.ndarray,
    c2: np.ndarray,
    fo1: float,
    fo2: float,
    *,
    n_alphas: int = 7,
    n_pts: int = 64,
    seed: int = 0,
) -> dict:
    """Evaluate PDE residual and field magnitude along a linear latent geodesic."""
    z1 = meta_model.apply(params, jnp.asarray(c1, dtype=jnp.float32), method=meta_model.encode)
    z2 = meta_model.apply(params, jnp.asarray(c2, dtype=jnp.float32), method=meta_model.encode)
    alphas = np.linspace(0.0, 1.0, int(n_alphas), dtype=np.float32)
    xt = jax.random.uniform(jax.random.PRNGKey(seed), (n_pts, 2), minval=0.02, maxval=0.98)
    log_fo1 = float(np.log(max(fo1, 1e-12)))
    log_fo2 = float(np.log(max(fo2, 1e-12)))

    pde_rms = []
    field_rms = []
    for a in alphas:
        z_a = (1.0 - a) * z1 + a * z2
        fo_a = float(np.exp((1.0 - a) * log_fo1 + a * log_fo2))
        res = diffusion_residual(meta_model, params, xt, z_a, fo_a)
        u = meta_model.apply(params, xt, z_a, method=meta_model.decode)[:, 0]
        pde_rms.append(float(jnp.sqrt(jnp.mean(res ** 2))))
        field_rms.append(float(jnp.sqrt(jnp.mean(u ** 2))))

    return {
        "alphas": alphas.tolist(),
        "pde_rms": pde_rms,
        "field_rms": field_rms,
        "max_pde_rms": max(pde_rms),
        "min_field_rms": min(field_rms),
    }


def infer_diffusivity(
    meta_model: EquationMetaModel,
    params,
    xt_obs: jnp.ndarray,
    u_obs: jnp.ndarray,
    *,
    L: float = 1.0,
    T: float = 1.0,
    store: Optional[MetaReplayStore] = None,
    w_prior: float = 1e-4,
    steps: int = 300,
    refine_steps: int = 200,
    lr: float = 5e-2,
    refine_lr: float = 1e-2,
    w_pde: float = 0.01,
    n_pde: int = 64,
    seed: int = 0,
) -> Tuple[float, jnp.ndarray, dict]:
    """Infer diffusivity ``alpha`` from sparse noisy observations with frozen ``params``.

    Uses a 3-stage scheme that avoids PDE-induced flattening:
    1. Fit the latent code ``z`` to ``u_obs`` alone (with optional manifold prior).
    2. Compute closed-form least-squares ``Fo_LS = <u_t, u_xx> / (<u_xx, u_xx> + eps)``.
    3. Jointly refine ``(z, log_fo)`` against observation + ``w_pde`` residual loss.
    """
    params_frozen = jax.lax.stop_gradient(params)
    xt_nd = jnp.stack([xt_obs[:, 0] / float(L), xt_obs[:, 1] / float(T)], axis=-1)
    u_target = jnp.asarray(u_obs, dtype=jnp.float32).reshape(-1)
    xt_pde = jax.random.uniform(jax.random.PRNGKey(seed), (n_pde, 2), minval=0.02, maxval=0.98)

    prior = _latent_prior_stats(meta_model, params_frozen, store)
    if prior is not None:
        mu_z, sigma_z = prior
        z0 = mu_z

        def prior_loss(z):
            return w_prior * jnp.mean(((z - mu_z) / sigma_z) ** 2)
    else:
        z0 = jnp.zeros((meta_model.latent_dim,), dtype=jnp.float32)

        def prior_loss(z):
            return 1e-5 * jnp.mean(z ** 2)

    opt_z = optax.adam(lr)

    def data_loss(z):
        u_pred = meta_model.apply(params_frozen, xt_nd, z, method=meta_model.decode)[:, 0]
        return jnp.mean((u_pred - u_target) ** 2) + prior_loss(z)

    def scan_data(carry, _):
        z, os_ = carry
        _, g = jax.value_and_grad(data_loss)(z)
        upd, os_new = opt_z.update(g, os_, z)
        return (optax.apply_updates(z, upd), os_new), None

    (z_fit, _), _ = jax.jit(
        lambda: jax.lax.scan(scan_data, (z0, opt_z.init(z0)), None, length=steps)
    )()

    def u_single(xy_i):
        return meta_model.apply(
            params_frozen, xy_i[None, :], z_fit, method=meta_model.decode
        )[0, 0]

    def ut_uxx(xy_i):
        def grad_only(pt):
            return jax.vjp(u_single, pt)[1](jnp.asarray(1.0, dtype=pt.dtype))[0]

        grad_vec, jvp_out = jax.jvp(
            grad_only, (xy_i,), (jnp.array([1.0, 0.0], dtype=xy_i.dtype),)
        )
        return grad_vec[1], jvp_out[0]

    ut, uxx = jax.jit(jax.vmap(ut_uxx))(xt_pde)
    fo_ls = jnp.sum(ut * uxx) / (jnp.sum(uxx * uxx) + 1e-12)
    log_fo0 = jnp.log(jnp.clip(fo_ls, 1e-4, 2.0))

    opt_j = optax.adam(refine_lr)
    state0 = (z_fit, log_fo0)

    def joint_loss(state):
        z, log_fo = state
        fo = jnp.exp(jnp.clip(log_fo, -8.0, 2.0))
        u_pred = meta_model.apply(params_frozen, xt_nd, z, method=meta_model.decode)[:, 0]
        l_obs = jnp.mean((u_pred - u_target) ** 2)
        res = diffusion_residual(meta_model, params_frozen, xt_pde, z, fo)
        l_pde = jnp.mean(res ** 2)
        total = l_obs + w_pde * l_pde + prior_loss(z)
        return total, (l_obs, l_pde)

    def scan_joint(carry, _):
        st, os_ = carry
        (_, _), g = jax.value_and_grad(joint_loss, has_aux=True)(st)
        upd, os_new = opt_j.update(g, os_, st)
        return (optax.apply_updates(st, upd), os_new), None

    (state_f, _), _ = jax.jit(
        lambda: jax.lax.scan(scan_joint, (state0, opt_j.init(state0)), None, length=refine_steps)
    )()

    total, (l_obs, l_pde) = joint_loss(state_f)
    z_hat = state_f[0]
    log_fo_hat = float(jnp.clip(state_f[1], -8.0, 2.0))
    fo_hat = float(np.exp(log_fo_hat))
    alpha_hat = fo_hat * (float(L) ** 2) / float(T)
    metrics = {
        "fo_ls": float(fo_ls),
        "log_fo": log_fo_hat,
        "fo": fo_hat,
        "total_loss": float(total),
        "obs_rms": float(jnp.sqrt(l_obs)),
        "pde_rms": float(jnp.sqrt(l_pde)),
    }
    return alpha_hat, z_hat, metrics


class ContinualMetaCallback(Callback):
    """Harvest converged 1-D diffusion PINN solves into a ``MetaReplayStore``."""

    def __init__(
        self,
        meta_model: EquationMetaModel,
        meta_params,
        store: MetaReplayStore,
        condition: Diffusion1DCondition,
        *,
        n_sample: int = 256,
        update_steps: int = 300,
        lr: float = 2e-3,
        max_residual: Optional[float] = None,
        tag: str = "",
        solver_ref=None,
        auto_save: bool = True,
        seed: int = 0,
    ):
        self.meta_model = meta_model
        self.meta_params = meta_params
        self.meta_opt_state = None
        self.store = store
        self.condition = condition
        self.n_sample = int(n_sample)
        self.update_steps = int(update_steps)
        self.lr = float(lr)
        self.max_residual = max_residual
        self.tag = tag
        self.solver_ref = solver_ref
        self.auto_save = auto_save
        self.seed = int(seed)
        self.ingested: bool = False
        self.last_metrics: Optional[dict] = None

    def on_train_end(self, logs: dict) -> None:
        if self.solver_ref is None:
            return
        solver = self.solver_ref
        params = solver.params
        L, T = self.condition.L, self.condition.T

        xt_nd = jax.random.uniform(
            jax.random.PRNGKey(self.seed), (self.n_sample, 2), minval=0.0, maxval=1.0
        )
        xt_phys = jnp.stack([xt_nd[:, 0] * L, xt_nd[:, 1] * T], axis=-1)
        fields = solver.model.apply(params, xt_phys)
        res = solver.pde.residual(params, xt_phys) * T
        pde_rms = float(jnp.sqrt(jnp.mean(res ** 2)))

        snap = FlowSnapshot(
            condition=self.condition.condition,
            coords=np.asarray(xt_nd),
            fields=np.asarray(fields),
            ic_vals=self.condition.ic_vals,
            bc_left=self.condition.bc_left,
            bc_right=self.condition.bc_right,
            log_fo=self.condition.log_fo,
            phys_features=self.condition.phys_features,
            pde_residual=pde_rms,
            tag=self.tag,
        )
        self.ingested = self.store.ingest(snap, max_residual=self.max_residual)
        if not self.ingested:
            return

        self.meta_params, self.meta_opt_state, self.last_metrics = update_meta_model(
            self.meta_model,
            self.meta_params,
            self.store,
            steps=self.update_steps,
            lr=self.lr,
            opt_state=self.meta_opt_state,
            seed=self.seed,
        )
        if self.auto_save:
            self.store.save()
            self.store.save_params(self.meta_params, self.meta_opt_state)


def solve_with_meta(
    meta_model: EquationMetaModel,
    meta_params,
    cond: Diffusion1DCondition,
    *,
    store: Optional[MetaReplayStore] = None,
    tol: float = 5e-2,
    adapt_method: str = "gn",
    adapt_steps: int = 25,
    n_int: int = 128,
    pinn_epochs: int = 80,
    pinn_lr: float = 5e-3,
    delta_layers: Sequence[int] = (48, 48, 1),
    update_store: bool = True,
    update_steps: int = 200,
    max_residual: Optional[float] = None,
    tag: str = "",
    seed: int = 0,
) -> MetaSolveResult:
    """Automatic Stage 1 → Stage 2 → Stage 3 (+ optional Stage 4) 1-D diffusion solver."""
    t0 = time.perf_counter()
    xt_int = jax.random.uniform(jax.random.PRNGKey(seed), (n_int, 2), minval=0.01, maxval=0.99)

    # Stage 1: zero-shot prediction check
    z0 = meta_model.apply(
        meta_params, jnp.asarray(cond.condition, dtype=jnp.float32), method=meta_model.encode
    )
    m1 = _eval_condition_metrics(meta_model, meta_params, z0, cond, xt_int, 1.0, 20.0, 20.0)
    if max(m1["pde_rms"], m1["ic_rms"], m1["bc_rms"]) <= tol:
        return MetaSolveResult(
            stage_used=1,
            predict_fn=lambda xt: meta_model.apply(
                meta_params, xt, z0, method=meta_model.decode
            )[:, 0],
            z_star=z0,
            metrics=m1,
            meta_params=meta_params,
            ingested=False,
            wall_time_s=time.perf_counter() - t0,
        )

    # Stage 2: fast latent-only adaptation (LM Gauss-Newton by default)
    z_star, m2 = adapt_latent(
        meta_model,
        meta_params,
        cond,
        method=adapt_method,
        gn_steps=adapt_steps,
        steps=max(adapt_steps, 200),
        n_int=n_int,
        seed=seed,
    )
    if max(m2["pde_rms"], m2["ic_rms"], m2["bc_rms"]) <= tol:
        ingested = False
        new_meta_params = meta_params
        if store is not None and update_store:
            n_pts = store.n_points if store.n_points is not None else 96
            xt_s = jax.random.uniform(jax.random.PRNGKey(seed + 1), (n_pts, 2))
            u_s = meta_model.apply(meta_params, xt_s, z_star, method=meta_model.decode)
            snap = FlowSnapshot(
                condition=cond.condition,
                coords=np.asarray(xt_s),
                fields=np.asarray(u_s),
                ic_vals=cond.ic_vals,
                bc_left=cond.bc_left,
                bc_right=cond.bc_right,
                log_fo=cond.log_fo,
                phys_features=cond.phys_features,
                pde_residual=m2["pde_rms"],
                tag=tag,
            )
            ingested = store.ingest(snap, max_residual=max_residual)
            if ingested:
                new_meta_params, _, _ = update_meta_model(
                    meta_model, meta_params, store, steps=update_steps, seed=seed
                )
        return MetaSolveResult(
            stage_used=2,
            predict_fn=lambda xt: meta_model.apply(
                meta_params, xt, z_star, method=meta_model.decode
            )[:, 0],
            z_star=z_star,
            metrics=m2,
            meta_params=new_meta_params,
            ingested=ingested,
            wall_time_s=time.perf_counter() - t0,
        )

    # Stage 3: escalate to zero-init ResidualCorrectedModel PINN
    stage3_model = build_warm_started_pinn(meta_model, meta_params, z_star, delta_layers)
    pde = DiffusionPDE(stage3_model, alpha=cond.fo)
    loss = PINNLoss(stage3_model, pde, ic_weight=20.0, bc_weight=20.0)
    solver = FBPINNSolver(stage3_model, pde, loss, lr=pinn_lr)
    solver.init(jax.random.PRNGKey(seed + 2))

    callbacks = []
    cb = None
    if store is not None and update_store:
        cb = ContinualMetaCallback(
            meta_model, meta_params, store, cond,
            n_sample=store.n_points if store.n_points is not None else 96,
            update_steps=update_steps,
            max_residual=max_residual,
            tag=tag,
            auto_save=False,
            seed=seed,
        )
        callbacks.append(cb)

    x_i = jnp.asarray(cond.x_ic, dtype=jnp.float32)
    u_i = jnp.asarray(cond.ic_vals, dtype=jnp.float32)
    t_b = jnp.asarray(cond.t_bc, dtype=jnp.float32)
    x_bl = jnp.zeros_like(t_b)
    x_br = jnp.ones_like(t_b)
    u_bl = jnp.asarray(cond.bc_left, dtype=jnp.float32)
    u_br = jnp.asarray(cond.bc_right, dtype=jnp.float32)

    x_b = jnp.concatenate([x_bl, x_br])
    t_b_all = jnp.concatenate([t_b, t_b])
    u_b = jnp.concatenate([u_bl, u_br])

    cfg = TrainingConfig(
        epochs=pinn_epochs,
        lr=pinn_lr,
        batch_r=min(n_int, 128),
        batch_i=len(x_i),
        batch_b=len(x_b),
        callbacks=callbacks,
    )
    solver.train(xt_int[:, 0], xt_int[:, 1], x_i, u_i, x_b, t_b_all, u_b, config=cfg)
    final_res = float(jnp.sqrt(jnp.mean(pde.residual(solver.params, xt_int) ** 2)))
    m3 = {
        "total_loss": float(solver.loss_hist[-1]),
        "pde_rms": final_res,
        "ic_rms": float(jnp.sqrt(solver.ic_hist[-1])) if solver.ic_hist else 0.0,
        "bc_rms": float(jnp.sqrt(solver.bc_hist[-1])) if solver.bc_hist else 0.0,
    }
    return MetaSolveResult(
        stage_used=3,
        predict_fn=lambda xt: stage3_model.apply(solver.params, xt)[:, 0],
        z_star=z_star,
        metrics=m3,
        meta_params=cb.meta_params if (cb is not None and cb.ingested) else meta_params,
        ingested=bool(cb.ingested) if cb is not None else False,
        wall_time_s=time.perf_counter() - t0,
        pinn_loss_hist=list(solver.loss_hist),
    )
