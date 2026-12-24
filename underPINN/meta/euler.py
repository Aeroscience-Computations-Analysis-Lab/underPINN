"""Continual equation meta-learning pipeline for 1-D Compressible Euler systems."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

from underPINN.diagnostics.representation import erank
from underPINN.meta.burgers import sample_spacetime_boxes
from underPINN.meta.diffusion import (
    MetaSolveResult,
    _anchor_coords,
    _cross_cov_penalty,
    _lm_gn_adapt,
)
from underPINN.meta.models import (
    MixtureOfChartsMetaModel,
    MixtureOfChartsResidualModel,
    ResidualCorrectedModel,
)
from underPINN.meta.store import MetaReplayStore

_GL4_XI = (0.06943184, 0.33000948, 0.66999052, 0.93056816)
_GL4_W = (0.17392742, 0.32607258, 0.32607258, 0.17392742)
_EULER_CONS_SCALE = (1.0, 1.0, 0.4)


@dataclass
class Euler1DCondition:
    """Nondimensional condition bundle for one 1-D Compressible Euler problem."""
    condition: np.ndarray
    ic_vals: np.ndarray
    bc_left: np.ndarray
    bc_right: np.ndarray
    x_ic: np.ndarray
    t_bc: np.ndarray
    left: np.ndarray
    right: np.ndarray
    x0: float
    gamma: float
    t_final: float
    phys_features: np.ndarray
    L: float = 1.0


def compute_euler_flow_features(
    left,
    right,
    x0: float,
    gamma: float = 1.4,
) -> np.ndarray:
    """Compute 12-D compressible Riemann invariants from left/right primitive states.

    Returns ``[log(rhoL), uL, log(pL), log(rhoR), uR, log(pR), x0, log(pL/pR),
    log(rhoL/rhoR), (uL - uR)/(cL + cR), cL, cR]``.
    """
    rL, uL, pL = (float(left[0]), float(left[1]), float(left[2]))
    rR, uR, pR = (float(right[0]), float(right[1]), float(right[2]))
    g = float(gamma)
    cL = float(np.sqrt(g * max(pL, 1e-12) / max(rL, 1e-12)))
    cR = float(np.sqrt(g * max(pR, 1e-12) / max(rR, 1e-12)))
    return np.array(
        [
            np.log(max(rL, 1e-12)),
            uL,
            np.log(max(pL, 1e-12)),
            np.log(max(rR, 1e-12)),
            uR,
            np.log(max(pR, 1e-12)),
            float(x0),
            np.log(max(pL, 1e-12) / max(pR, 1e-12)),
            np.log(max(rL, 1e-12) / max(rR, 1e-12)),
            (uL - uR) / max(cL + cR, 1e-8),
            cL,
            cR,
        ],
        dtype=np.float32,
    )


def make_euler_condition(
    left=None,
    right=None,
    x0: float = 0.5,
    *,
    gamma: float = 1.4,
    t_final: float = 0.2,
    n_ic: int = 64,
    n_bc: int = 32,
    ic_fn: Optional[Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Euler1DCondition:
    """Build an :class:`Euler1DCondition` for a Riemann or general shock-tube IC."""
    x_ic = np.linspace(0.01, 0.99, int(n_ic), dtype=np.float32)
    t_bc = np.linspace(0.0, 1.0, int(n_bc), dtype=np.float32)

    if ic_fn is not None:
        r0, u0, p0 = ic_fn(x_ic.astype(np.float64))
        ic_vals = np.stack([r0, u0, p0], axis=-1).astype(np.float32)
        left_arr = (
            np.asarray(left, dtype=np.float32)
            if left is not None
            else ic_vals[0].copy()
        )
        right_arr = (
            np.asarray(right, dtype=np.float32)
            if right is not None
            else ic_vals[-1].copy()
        )
    else:
        if left is None or right is None:
            raise ValueError("Provide either both left/right states or ic_fn")
        left_arr = np.asarray(left, dtype=np.float32)
        right_arr = np.asarray(right, dtype=np.float32)
        ic_vals = np.where(
            x_ic[:, None] < float(x0), left_arr[None, :], right_arr[None, :]
        ).astype(np.float32)

    bc_left = np.broadcast_to(left_arr[None, :], (int(n_bc), 3)).copy()
    bc_right = np.broadcast_to(right_arr[None, :], (int(n_bc), 3)).copy()
    phys_features = compute_euler_flow_features(left_arr, right_arr, x0, gamma=gamma)
    condition = phys_features.copy()

    return Euler1DCondition(
        condition=condition,
        ic_vals=ic_vals,
        bc_left=bc_left,
        bc_right=bc_right,
        x_ic=x_ic,
        t_bc=t_bc,
        left=left_arr,
        right=right_arr,
        x0=float(x0),
        gamma=float(gamma),
        t_final=float(t_final),
        phys_features=phys_features,
    )


def euler_1d_reference(
    ic_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    nx: int = 256,
    nt: int = 81,
    t_final: float = 0.2,
    gamma: float = 1.4,
    cfl: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve 1-D compressible Euler with 2nd-order MUSCL-TVD (Van Leer) + HLLC + SSP-RK2.

    Returns ``(x_centers, t_out, prim_grid)`` with ``prim_grid.shape == (nx, nt, 3)``
    holding primitive states ``(rho, u, p)``.
    """
    nx_i = int(nx)
    nt_i = int(nt)
    g = float(gamma)
    dx = 1.0 / nx_i
    xc = (np.arange(nx_i, dtype=np.float64) + 0.5) * dx
    rho0, u0, p0 = ic_fn(xc)
    rho0 = np.asarray(rho0, dtype=np.float64)
    u0 = np.asarray(u0, dtype=np.float64)
    p0 = np.asarray(p0, dtype=np.float64)
    U = np.stack(
        [rho0, rho0 * u0, p0 / (g - 1.0) + 0.5 * rho0 * u0 * u0], axis=-1
    )

    def _prim(U_arr: np.ndarray):
        rho = np.maximum(U_arr[:, 0], 1e-10)
        u = U_arr[:, 1] / rho
        p = np.maximum((g - 1.0) * (U_arr[:, 2] - 0.5 * rho * u * u), 1e-10)
        return rho, u, p

    def _flux(rho: np.ndarray, u: np.ndarray, p: np.ndarray) -> np.ndarray:
        E = p / (g - 1.0) + 0.5 * rho * u * u
        return np.stack([rho * u, rho * u * u + p, (E + p) * u], axis=-1)

    def _van_leer(r: np.ndarray) -> np.ndarray:
        return (r + np.abs(r)) / (1.0 + np.abs(r) + 1e-12)

    def _hllc_rhs(Uc: np.ndarray) -> np.ndarray:
        Ug = np.concatenate([Uc[:1], Uc[:1], Uc, Uc[-1:], Uc[-1:]], axis=0)
        rho_g, u_g, p_g = _prim(Ug)
        W = np.stack([rho_g, u_g, p_g], axis=-1)
        dL = W[1:-1] - W[:-2]
        dR = W[2:] - W[1:-1]
        denom = np.where(np.abs(dR) > 1e-12, dR, 1e-12)
        phi = _van_leer(dL / denom)
        WL = W[1:-1] + 0.5 * phi * dR
        WR = W[1:-1] - 0.5 * phi * dR
        wL = WL[:-1]
        wR = WR[1:]

        rL = np.maximum(wL[:, 0], 1e-10)
        uL = wL[:, 1]
        pL = np.maximum(wL[:, 2], 1e-10)
        rR = np.maximum(wR[:, 0], 1e-10)
        uR = wR[:, 1]
        pR = np.maximum(wR[:, 2], 1e-10)

        cL = np.sqrt(g * pL / rL)
        cR = np.sqrt(g * pR / rR)
        SL = np.minimum(uL - cL, uR - cR)
        SR = np.maximum(uL + cL, uR + cR)
        Sstar = (
            pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)
        ) / (rL * (SL - uL) - rR * (SR - uR) + 1e-12)

        FL = _flux(rL, uL, pL)
        FR = _flux(rR, uR, pR)
        EL = pL / (g - 1.0) + 0.5 * rL * uL * uL
        ER = pR / (g - 1.0) + 0.5 * rR * uR * uR
        UL = np.stack([rL, rL * uL, EL], axis=-1)
        UR = np.stack([rR, rR * uR, ER], axis=-1)

        fL_fac = rL * (SL - uL) / (SL - Sstar + 1e-12)
        UstarL = np.stack(
            [
                fL_fac,
                fL_fac * Sstar,
                fL_fac * (EL / rL + (Sstar - uL) * (Sstar + pL / (rL * (SL - uL) + 1e-12))),
            ],
            axis=-1,
        )
        fR_fac = rR * (SR - uR) / (SR - Sstar + 1e-12)
        UstarR = np.stack(
            [
                fR_fac,
                fR_fac * Sstar,
                fR_fac * (ER / rR + (Sstar - uR) * (Sstar + pR / (rR * (SR - uR) + 1e-12))),
            ],
            axis=-1,
        )

        FstarL = FL + SL[:, None] * (UstarL - UL)
        FstarR = FR + SR[:, None] * (UstarR - UR)
        F = np.where(
            SL[:, None] >= 0.0,
            FL,
            np.where(
                Sstar[:, None] >= 0.0,
                FstarL,
                np.where(SR[:, None] >= 0.0, FstarR, FR),
            ),
        )
        return -(F[1:] - F[:-1]) / dx

    t_out = np.linspace(0.0, float(t_final), nt_i, dtype=np.float64)
    out = np.zeros((nx_i, nt_i, 3), dtype=np.float32)
    r, u, p = _prim(U)
    out[:, 0, :] = np.stack([r, u, p], axis=-1)
    t = 0.0
    for k in range(1, nt_i):
        tgt = float(t_out[k])
        while t < tgt - 1e-12:
            r, u, p = _prim(U)
            c = np.sqrt(g * p / r)
            smax = float(np.max(np.abs(u) + c))
            dt = min(float(cfl) * dx / max(smax, 1e-6), tgt - t)
            U1 = U + dt * _hllc_rhs(U)
            U = 0.5 * U + 0.5 * (U1 + dt * _hllc_rhs(U1))
            t += dt
        r, u, p = _prim(U)
        out[:, k, :] = np.stack([r, u, p], axis=-1)

    return xc.astype(np.float32), t_out.astype(np.float32), out


def euler_1d_reference_fn(
    ic_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    nx: int = 256,
    nt: int = 81,
    t_final: float = 0.2,
    gamma: float = 1.4,
    cfl: float = 0.45,
) -> Callable[[np.ndarray], np.ndarray]:
    """Return a vectorized bilinear interpolator ``interp(xt_nd) -> (N, 3)``."""
    xc, t_out, grid = euler_1d_reference(
        ic_fn, nx=nx, nt=nt, t_final=t_final, gamma=gamma, cfl=cfl
    )
    dx = float(xc[1] - xc[0])
    dt = float(t_out[1] - t_out[0])
    x0 = float(xc[0])
    nx_m1 = xc.shape[0] - 1
    nt_m1 = t_out.shape[0] - 1

    def interp(xt_nd: np.ndarray) -> np.ndarray:
        pts = np.asarray(xt_nd, dtype=np.float64)
        xq = np.clip(pts[:, 0], x0, float(xc[-1]))
        tq = np.clip(pts[:, 1] * float(t_final), 0.0, float(t_final))
        fx = (xq - x0) / dx
        ft = tq / max(dt, 1e-12)
        ix = np.clip(np.floor(fx).astype(np.int64), 0, nx_m1 - 1)
        it = np.clip(np.floor(ft).astype(np.int64), 0, nt_m1 - 1)
        wx = (fx - ix)[:, None]
        wt = (ft - it)[:, None]
        v00 = grid[ix, it]
        v10 = grid[ix + 1, it]
        v01 = grid[ix, it + 1]
        v11 = grid[ix + 1, it + 1]
        return (
            (1.0 - wx) * (1.0 - wt) * v00
            + wx * (1.0 - wt) * v10
            + (1.0 - wx) * wt * v01
            + wx * wt * v11
        ).astype(np.float32)

    return interp


def euler_raw_to_prim(raw: jnp.ndarray, eps: float = 1e-4) -> jnp.ndarray:
    """Map raw network outputs ``(f_rho, u, f_p)`` to positive primitives ``(rho, u, p)``."""
    rho = jax.nn.softplus(raw[..., 0]) + eps
    u = raw[..., 1]
    p = jax.nn.softplus(raw[..., 2]) + eps
    return jnp.stack([rho, u, p], axis=-1)


def euler_prim_to_cons_flux(
    prim: jnp.ndarray, gamma: float = 1.4
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Convert primitives ``(rho, u, p)`` to ``(U, F, eta, q)`` with mathematical entropy pair."""
    rho, u, p = prim[..., 0], prim[..., 1], prim[..., 2]
    E = p / (gamma - 1.0) + 0.5 * rho * u * u
    U = jnp.stack([rho, rho * u, E], axis=-1)
    F = jnp.stack([rho * u, rho * u * u + p, (E + p) * u], axis=-1)
    S = jnp.log(jnp.maximum(p, 1e-6)) - gamma * jnp.log(jnp.maximum(rho, 1e-6))
    eta = -rho * S
    q = u * eta
    return U, F, eta, q


def euler_spacetime_fv_residual(
    raw_fn: Callable[[jnp.ndarray], jnp.ndarray],
    boxes: jnp.ndarray,
    *,
    t_final: float = 0.2,
    gamma: float = 1.4,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Local 4-pt Gauss-Legendre space-time FV conservation + Lax entropy residuals.

    Parameters
    ----------
    raw_fn : callable mapping normalized ``(N, 2) = (x, t_nd)`` to raw ``(N, 3)``.
    boxes  : ``(B, 4)`` array ``[a, b, t1, t2]`` in normalized ``[0, 1]^2``.

    Returns
    -------
    ``(r_fv, r_ent)`` where ``r_fv`` has shape ``(B, 3)`` and ``r_ent`` has shape ``(B,)``.
    """
    a, b, t1, t2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    dx = b - a
    dt_nd = t2 - t1
    dt = dt_nd * float(t_final)

    gl_xi = jnp.array(_GL4_XI, dtype=boxes.dtype)
    gl_w = jnp.array(_GL4_W, dtype=boxes.dtype)
    scale = jnp.array(_EULER_CONS_SCALE, dtype=boxes.dtype)

    x_q = a[:, None] + dx[:, None] * gl_xi[None, :]
    xt_t1 = jnp.stack([x_q, jnp.broadcast_to(t1[:, None], x_q.shape)], axis=-1).reshape(-1, 2)
    xt_t2 = jnp.stack([x_q, jnp.broadcast_to(t2[:, None], x_q.shape)], axis=-1).reshape(-1, 2)
    U1, _, e1, _ = euler_prim_to_cons_flux(euler_raw_to_prim(raw_fn(xt_t1)), gamma=gamma)
    U2, _, e2, _ = euler_prim_to_cons_flux(euler_raw_to_prim(raw_fn(xt_t2)), gamma=gamma)
    dU = dx[:, None] * jnp.sum(
        gl_w[None, :, None] * (U2.reshape(-1, 4, 3) - U1.reshape(-1, 4, 3)), axis=1
    )
    de = dx * jnp.sum(gl_w[None, :] * (e2.reshape(-1, 4) - e1.reshape(-1, 4)), axis=1)

    t_q = t1[:, None] + dt_nd[:, None] * gl_xi[None, :]
    xt_a = jnp.stack([jnp.broadcast_to(a[:, None], t_q.shape), t_q], axis=-1).reshape(-1, 2)
    xt_b = jnp.stack([jnp.broadcast_to(b[:, None], t_q.shape), t_q], axis=-1).reshape(-1, 2)
    _, Fa, _, qa = euler_prim_to_cons_flux(euler_raw_to_prim(raw_fn(xt_a)), gamma=gamma)
    _, Fb, _, qb = euler_prim_to_cons_flux(euler_raw_to_prim(raw_fn(xt_b)), gamma=gamma)
    dF = dt[:, None] * jnp.sum(
        gl_w[None, :, None] * (Fb.reshape(-1, 4, 3) - Fa.reshape(-1, 4, 3)), axis=1
    )
    dq = dt * jnp.sum(gl_w[None, :] * (qb.reshape(-1, 4) - qa.reshape(-1, 4)), axis=1)

    norm = dx * dt_nd + 1e-5
    r_fv = ((dU + dF) / norm[:, None]) * scale[None, :]
    r_ent = jnp.maximum((de + dq) / norm, 0.0)
    return r_fv, r_ent


def euler_strong_residual(
    raw_fn: Callable[[jnp.ndarray], jnp.ndarray],
    xt: jnp.ndarray,
    *,
    t_final: float = 0.2,
    gamma: float = 1.4,
    art_visc: float = 0.002,
) -> jnp.ndarray:
    """Balanced conservative strong residual ``dU/dt_nd + t_final * (dF/dx - av * d2U/dx2)``."""
    scale = jnp.array(_EULER_CONS_SCALE, dtype=xt.dtype)
    tf = float(t_final)
    av = float(art_visc)

    def _UF(pt):
        prim = euler_raw_to_prim(raw_fn(pt[None, :])[0])
        U, F, _, _ = euler_prim_to_cons_flux(prim, gamma=gamma)
        return jnp.stack([U, F], axis=1)

    def _U(pt):
        prim = euler_raw_to_prim(raw_fn(pt[None, :])[0])
        return euler_prim_to_cons_flux(prim, gamma=gamma)[0]

    def _per_pt(pt):
        ex = jnp.array([1.0, 0.0], dtype=pt.dtype)
        et = jnp.array([0.0, 1.0], dtype=pt.dtype)
        _, dUF_dx = jax.jvp(_UF, (pt,), (ex,))
        _, dUF_dt = jax.jvp(_UF, (pt,), (et,))
        res = dUF_dt[:, 0] + tf * dUF_dx[:, 1]
        if av > 0.0:
            def _dU_dx(q):
                return jax.jvp(_U, (q,), (ex,))[1]

            _, d2U_dx2 = jax.jvp(_dU_dx, (pt,), (ex,))
            res = res - (tf * av) * d2U_dx2
        return res * scale

    return jax.vmap(_per_pt)(xt)


def _sample_euler_boxes(key: jax.Array, n_boxes: int) -> jnp.ndarray:
    return sample_spacetime_boxes(
        key,
        int(n_boxes),
        x_min=0.01,
        x_max=0.99,
        t_min=0.01,
        t_max=0.99,
        min_dx=0.03,
        max_dx=0.08,
        min_dt=0.04,
        max_dt=0.10,
    )


def update_euler_meta_model(
    meta_model: nn.Module,
    params,
    store: MetaReplayStore,
    *,
    t_final: float = 0.2,
    gamma: float = 1.4,
    steps: int = 600,
    lr: float = 3e-3,
    n_boxes: int = 32,
    batch_runs: Optional[int] = None,
    w_data: float = 30.0,
    w_ic: float = 15.0,
    w_bc: float = 10.0,
    w_fv: float = 1.0,
    w_ent: float = 0.2,
    w_geodesic: float = 0.4,
    w_geo_z: float = 0.1,
    w_phys: float = 1.0,
    w_decorr: float = 0.05,
    w_distill: float = 0.0,
    w_z_reg: float = 1e-4,
    opt_state=None,
    seed: int = 0,
):
    """Train a Mixture-of-Charts or FiLM meta-model on 1-D Compressible Euler flows."""
    if len(store) == 0:
        raise ValueError("Cannot update Euler meta-model from an empty MetaReplayStore")

    conds = jnp.asarray(np.stack([s.condition for s in store.snapshots]), dtype=jnp.float32)
    coords = jnp.asarray(np.stack([s.coords for s in store.snapshots]), dtype=jnp.float32)
    fields = jnp.asarray(np.stack([s.fields for s in store.snapshots]), dtype=jnp.float32)
    ic_all = jnp.asarray(np.stack([s.ic_vals for s in store.snapshots]), dtype=jnp.float32)
    bcl_all = jnp.asarray(np.stack([s.bc_left for s in store.snapshots]), dtype=jnp.float32)
    bcr_all = jnp.asarray(np.stack([s.bc_right for s in store.snapshots]), dtype=jnp.float32)
    phys_feats = jnp.asarray(
        np.stack([s.phys_features for s in store.snapshots]), dtype=jnp.float32
    )

    n_runs = conds.shape[0]
    eff_batch = n_runs if (batch_runs is None or batch_runs >= n_runs) else max(2, int(batch_runs))
    n_phys = min(phys_feats.shape[1], int(meta_model.latent_dim))
    xt_ic, xt_bcl, xt_bcr = _anchor_coords(ic_all.shape[1], bcl_all.shape[1])

    use_distill = (w_distill > 0.0) and (n_runs >= 2)
    if use_distill:
        old_zs = jax.vmap(lambda c: meta_model.apply(params, c, method=meta_model.encode))(conds)
        old_preds = jax.lax.stop_gradient(
            jax.vmap(
                lambda xy, z: euler_raw_to_prim(
                    meta_model.apply(params, xy, z, method=meta_model.decode)
                )
            )(coords, old_zs)
        )
    else:
        old_preds = fields

    opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr))
    if opt_state is None:
        opt_state = opt.init(params)

    def loss_fn(p, rng):
        k_sub, k_box, k_i, k_j, k_lam, k_geo = jax.random.split(rng, 6)
        if eff_batch < n_runs:
            replay_idx = jax.random.choice(
                k_sub, n_runs - 1, shape=(eff_batch - 1,), replace=False
            )
            idx = jnp.concatenate([jnp.array([n_runs - 1]), replay_idx])
        else:
            idx = jnp.arange(n_runs)

        c_b = conds[idx]
        xy_b = coords[idx]
        f_b = fields[idx]
        ic_b = ic_all[idx]
        bcl_b = bcl_all[idx]
        bcr_b = bcr_all[idx]
        pf_b = phys_feats[idx]

        zs = jax.vmap(lambda c: meta_model.apply(p, c, method=meta_model.encode))(c_b)
        preds = jax.vmap(
            lambda xy, z: euler_raw_to_prim(
                meta_model.apply(p, xy, z, method=meta_model.decode)
            )
        )(xy_b, zs)
        l_data = jnp.mean((preds - f_b) ** 2)

        p_ic = jax.vmap(
            lambda z: euler_raw_to_prim(
                meta_model.apply(p, xt_ic, z, method=meta_model.decode)
            )
        )(zs)
        p_bl = jax.vmap(
            lambda z: euler_raw_to_prim(
                meta_model.apply(p, xt_bcl, z, method=meta_model.decode)
            )
        )(zs)
        p_br = jax.vmap(
            lambda z: euler_raw_to_prim(
                meta_model.apply(p, xt_bcr, z, method=meta_model.decode)
            )
        )(zs)
        l_ic = jnp.mean((p_ic - ic_b) ** 2)
        l_bc = 0.5 * (jnp.mean((p_bl - bcl_b) ** 2) + jnp.mean((p_br - bcr_b) ** 2))

        bkeys = jax.random.split(k_box, eff_batch)
        boxes = jax.vmap(lambda kb: _sample_euler_boxes(kb, n_boxes))(bkeys)
        rfv, rent = jax.vmap(
            lambda z, bx: euler_spacetime_fv_residual(
                lambda xt: meta_model.apply(p, xt, z, method=meta_model.decode),
                bx,
                t_final=t_final,
                gamma=gamma,
            )
        )(zs, boxes)
        l_fv = jnp.mean(rfv ** 2)
        l_ent = jnp.mean(rent ** 2)

        if eff_batch >= 2 and w_geodesic > 0.0:
            idx_i = jax.random.randint(k_i, (eff_batch,), 0, eff_batch)
            offset = jax.random.randint(k_j, (eff_batch,), 1, eff_batch)
            idx_j = (idx_i + offset) % eff_batch
            lam = jax.random.uniform(k_lam, (eff_batch,), minval=0.2, maxval=0.8)
            c_mix = lam[:, None] * c_b[idx_i] + (1.0 - lam[:, None]) * c_b[idx_j]
            z_lin = lam[:, None] * zs[idx_i] + (1.0 - lam[:, None]) * zs[idx_j]
            z_mix = jax.vmap(lambda c: meta_model.apply(p, c, method=meta_model.encode))(c_mix)
            gkeys = jax.random.split(k_geo, eff_batch)
            gboxes = jax.vmap(lambda kb: _sample_euler_boxes(kb, max(8, int(n_boxes) // 2)))(
                gkeys
            )
            rg, reg = jax.vmap(
                lambda z, bx: euler_spacetime_fv_residual(
                    lambda xt: meta_model.apply(p, xt, z, method=meta_model.decode),
                    bx,
                    t_final=t_final,
                    gamma=gamma,
                )
            )(z_mix, gboxes)
            l_geo = (
                jnp.mean(rg ** 2)
                + 0.2 * jnp.mean(reg ** 2)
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
            is_old = (idx < n_runs - 1).astype(jnp.float32)[:, None, None]
            l_distill = jnp.sum(is_old * (preds - old_preds[idx]) ** 2) / (
                jnp.sum(is_old) * preds.shape[1] * preds.shape[2] + 1e-8
            )
        else:
            l_distill = jnp.asarray(0.0, dtype=jnp.float32)

        total = (
            w_data * l_data
            + w_ic * l_ic
            + w_bc * l_bc
            + w_fv * l_fv
            + w_ent * l_ent
            + w_geodesic * l_geo
            + w_phys * l_phys
            + w_decorr * l_decorr
            + w_distill * l_distill
            + w_z_reg * l_zreg
        )
        return total, (l_data, l_ic, l_bc, l_fv, l_ent, l_geo, l_phys, l_decorr, l_distill)

    def scan_body(carry, rng):
        p, s = carry
        (val, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, rng)
        upd, s_new = opt.update(g, s, p)
        return (optax.apply_updates(p, upd), s_new), (val, aux)

    keys = jax.random.split(jax.random.PRNGKey(seed), int(steps))
    (new_params, new_opt_state), (vals, auxs) = jax.jit(
        lambda p0, s0, ks: jax.lax.scan(scan_body, (p0, s0), ks)
    )(params, opt_state, keys)

    l_data, l_ic, l_bc, l_fv, l_ent, l_geo, l_phys, l_decorr, l_distill = auxs
    metrics = {
        "loss": float(vals[-1]),
        "data_rms": float(jnp.sqrt(l_data[-1])),
        "ic_rms": float(jnp.sqrt(l_ic[-1])),
        "bc_rms": float(jnp.sqrt(l_bc[-1])),
        "fv_rms": float(jnp.sqrt(l_fv[-1])),
        "ent_rms": float(jnp.sqrt(l_ent[-1])),
        "geodesic_rms": float(jnp.sqrt(l_geo[-1])),
        "phys_rms": float(jnp.sqrt(l_phys[-1])),
        "decorr": float(l_decorr[-1]),
        "distill_rms": float(jnp.sqrt(l_distill[-1])),
    }
    return new_params, new_opt_state, metrics


def _eval_euler_metrics(
    raw_fn: Callable[[jnp.ndarray], jnp.ndarray],
    cond: Euler1DCondition,
    boxes: jnp.ndarray,
    w_fv: float,
    w_ent: float,
    w_ic: float,
    w_bc: float,
) -> dict:
    xt_ic, xt_bcl, xt_bcr = _anchor_coords(len(cond.ic_vals), len(cond.bc_left))
    ic_t = jnp.asarray(cond.ic_vals, dtype=jnp.float32)
    bcl_t = jnp.asarray(cond.bc_left, dtype=jnp.float32)
    bcr_t = jnp.asarray(cond.bc_right, dtype=jnp.float32)

    rfv, rent = euler_spacetime_fv_residual(
        raw_fn, boxes, t_final=cond.t_final, gamma=cond.gamma
    )
    ric = euler_raw_to_prim(raw_fn(xt_ic)) - ic_t
    rbl = euler_raw_to_prim(raw_fn(xt_bcl)) - bcl_t
    rbr = euler_raw_to_prim(raw_fn(xt_bcr)) - bcr_t

    l_fv = jnp.mean(rfv ** 2)
    l_ent = jnp.mean(rent ** 2)
    l_ic = jnp.mean(ric ** 2)
    l_bc = 0.5 * (jnp.mean(rbl ** 2) + jnp.mean(rbr ** 2))
    total = w_fv * l_fv + w_ent * l_ent + w_ic * l_ic + w_bc * l_bc
    return {
        "total_loss": float(total),
        "fv_rms": float(jnp.sqrt(l_fv)),
        "pde_rms": float(jnp.sqrt(l_fv)),
        "ent_rms": float(jnp.sqrt(l_ent)),
        "ic_rms": float(jnp.sqrt(l_ic)),
        "bc_rms": float(jnp.sqrt(l_bc)),
    }


def adapt_euler_latent(
    meta_model: nn.Module,
    params,
    cond: Euler1DCondition,
    *,
    method: str = "gn",
    gn_steps: int = 25,
    damping: float = 3e-2,
    steps: int = 200,
    lr: float = 2e-2,
    n_boxes: int = 96,
    w_fv: float = 1.0,
    w_ent: float = 0.3,
    w_ic: float = 15.0,
    w_bc: float = 10.0,
    w_z: float = 1e-2,
    seed: int = 0,
) -> Tuple[jnp.ndarray, dict]:
    """Stage-2 latent-only adaptation for 1-D Euler using local FV + Lax entropy + IC/BC."""
    params_frozen = jax.lax.stop_gradient(params)
    z0 = meta_model.apply(
        params_frozen, jnp.asarray(cond.condition, dtype=jnp.float32), method=meta_model.encode
    )
    xt_ic, xt_bcl, xt_bcr = _anchor_coords(len(cond.ic_vals), len(cond.bc_left))
    ic_t = jnp.asarray(cond.ic_vals, dtype=jnp.float32)
    bcl_t = jnp.asarray(cond.bc_left, dtype=jnp.float32)
    bcr_t = jnp.asarray(cond.bc_right, dtype=jnp.float32)
    boxes = _sample_euler_boxes(jax.random.PRNGKey(seed), int(n_boxes))

    mode = method.lower()
    if mode == "gn":
        s_fv = float(np.sqrt(w_fv / max(int(n_boxes) * 3, 1)))
        s_ent = float(np.sqrt(w_ent / max(int(n_boxes), 1)))
        s_ic = float(np.sqrt(w_ic / max(ic_t.size, 1)))
        s_bc = float(np.sqrt(0.5 * w_bc / max(bcl_t.size, 1)))
        s_z = float(np.sqrt(w_z / max(int(z0.shape[0]), 1))) if w_z > 0.0 else 0.0

        def residual_vec(z):
            def _raw(xt):
                return meta_model.apply(params_frozen, xt, z, method=meta_model.decode)

            rfv, rent = euler_spacetime_fv_residual(
                _raw, boxes, t_final=cond.t_final, gamma=cond.gamma
            )
            ric = euler_raw_to_prim(_raw(xt_ic)) - ic_t
            rbl = euler_raw_to_prim(_raw(xt_bcl)) - bcl_t
            rbr = euler_raw_to_prim(_raw(xt_bcr)) - bcr_t
            parts = [
                s_fv * rfv.ravel(),
                s_ent * rent.ravel(),
                s_ic * ric.ravel(),
                s_bc * rbl.ravel(),
                s_bc * rbr.ravel(),
            ]
            if w_z > 0.0:
                parts.append(s_z * (z - z0))
            return jnp.concatenate(parts)

        z_cand = _lm_gn_adapt(residual_vec, z0, gn_steps=int(gn_steps), damping=float(damping))
    elif mode == "adam":
        opt = optax.adam(lr)
        opt_state = opt.init(z0)

        def loss_fn(z):
            def _raw(xt):
                return meta_model.apply(params_frozen, xt, z, method=meta_model.decode)

            rfv, rent = euler_spacetime_fv_residual(
                _raw, boxes, t_final=cond.t_final, gamma=cond.gamma
            )
            ric = euler_raw_to_prim(_raw(xt_ic)) - ic_t
            rbl = euler_raw_to_prim(_raw(xt_bcl)) - bcl_t
            rbr = euler_raw_to_prim(_raw(xt_bcr)) - bcr_t
            total = (
                w_fv * jnp.mean(rfv ** 2)
                + w_ent * jnp.mean(rent ** 2)
                + w_ic * jnp.mean(ric ** 2)
                + 0.5 * w_bc * (jnp.mean(rbl ** 2) + jnp.mean(rbr ** 2))
            )
            if w_z > 0.0:
                total = total + w_z * jnp.mean((z - z0) ** 2)
            return total

        def scan_body(carry, _):
            z, s = carry
            val, g = jax.value_and_grad(loss_fn)(z)
            upd, s_new = opt.update(g, s, z)
            return (optax.apply_updates(z, upd), s_new), val

        (z_cand, _), _ = jax.jit(
            lambda zi, si: jax.lax.scan(scan_body, (zi, si), None, length=int(steps))
        )(z0, opt_state)
    else:
        raise ValueError(f"Unknown adapt_euler_latent method '{method}'; expected 'gn' or 'adam'")

    m_cand = _eval_euler_metrics(
        lambda xt: meta_model.apply(params_frozen, xt, z_cand, method=meta_model.decode),
        cond, boxes, w_fv, w_ent, w_ic, w_bc,
    )
    m0 = _eval_euler_metrics(
        lambda xt: meta_model.apply(params_frozen, xt, z0, method=meta_model.decode),
        cond, boxes, w_fv, w_ent, w_ic, w_bc,
    )
    if not np.isfinite(m_cand["total_loss"]) or m_cand["total_loss"] > m0["total_loss"]:
        return z0, m0
    return z_cand, m_cand


def solve_euler_with_meta(
    meta_model: nn.Module,
    meta_params,
    cond: Euler1DCondition,
    *,
    store: Optional[MetaReplayStore] = None,
    tol: float = 5e-2,
    adapt_method: str = "gn",
    adapt_steps: int = 25,
    n_boxes: int = 96,
    stage3_steps: int = 500,
    stage3_lr: float = 1.5e-3,
    delta_width: int = 64,
    delta_depth: int = 3,
    causal_eps: float = 1.0,
    art_visc: float = 0.001,
    w_fv: float = 1.0,
    w_pde: float = 0.25,
    w_ent: float = 0.5,
    w_ic: float = 25.0,
    w_bc: float = 10.0,
    seed: int = 0,
) -> MetaSolveResult:
    """Automatic Stage 1 → 2 → 3 solver for 1-D Compressible Euler shock tubes.

    Returns a :class:`MetaSolveResult` whose ``predict_fn(xt)`` yields physical
    primitive states ``(N, 3) = (rho, u, p)``.
    """
    t0 = time.perf_counter()
    boxes_eval = _sample_euler_boxes(jax.random.PRNGKey(seed), int(n_boxes))
    z0 = meta_model.apply(
        meta_params, jnp.asarray(cond.condition, dtype=jnp.float32), method=meta_model.encode
    )
    m1 = _eval_euler_metrics(
        lambda xt: meta_model.apply(meta_params, xt, z0, method=meta_model.decode),
        cond, boxes_eval, w_fv, w_ent, w_ic, w_bc,
    )
    if max(m1["fv_rms"], m1["ic_rms"], m1["bc_rms"]) <= tol:
        return MetaSolveResult(
            stage_used=1,
            predict_fn=lambda xt: euler_raw_to_prim(
                meta_model.apply(meta_params, xt, z0, method=meta_model.decode)
            ),
            z_star=z0,
            metrics=m1,
            meta_params=meta_params,
            ingested=False,
            wall_time_s=time.perf_counter() - t0,
        )

    z_star, m2 = adapt_euler_latent(
        meta_model,
        meta_params,
        cond,
        method=adapt_method,
        gn_steps=adapt_steps,
        steps=max(adapt_steps, 200),
        n_boxes=n_boxes,
        w_fv=w_fv,
        w_ent=w_ent,
        w_ic=w_ic,
        w_bc=w_bc,
        seed=seed,
    )
    if max(m2["fv_rms"], m2["ic_rms"], m2["bc_rms"]) <= tol:
        return MetaSolveResult(
            stage_used=2,
            predict_fn=lambda xt: euler_raw_to_prim(
                meta_model.apply(meta_params, xt, z_star, method=meta_model.decode)
            ),
            z_star=z_star,
            metrics=m2,
            meta_params=meta_params,
            ingested=False,
            wall_time_s=time.perf_counter() - t0,
        )

    if isinstance(meta_model, MixtureOfChartsMetaModel):
        stage3_model: nn.Module = MixtureOfChartsResidualModel(
            meta_model=meta_model,
            meta_params=meta_params,
            z_star=z_star,
            width=int(delta_width),
            depth=int(delta_depth),
        )
    else:
        stage3_model = ResidualCorrectedModel(
            meta_model=meta_model,
            meta_params=meta_params,
            z_star=z_star,
            delta_layers=(int(delta_width), int(delta_width), 3),
            delta_num_freq=2,
        )
    p3 = stage3_model.init(jax.random.PRNGKey(seed + 2), jnp.zeros((4, 2)))

    xt_ic, xt_bcl, xt_bcr = _anchor_coords(len(cond.ic_vals), len(cond.bc_left))
    ic_t = jnp.asarray(cond.ic_vals, dtype=jnp.float32)
    bcl_t = jnp.asarray(cond.bc_left, dtype=jnp.float32)
    bcr_t = jnp.asarray(cond.bc_right, dtype=jnp.float32)
    n_bins = 8
    edges = jnp.linspace(0.0, 1.0, n_bins + 1)

    sched = optax.cosine_decay_schedule(stage3_lr, int(stage3_steps), alpha=0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))

    def loss_fn(p, inp):
        bx, xt_p = inp
        def _raw(xt):
            return stage3_model.apply(p, xt)

        rfv, rent = euler_spacetime_fv_residual(
            _raw, bx, t_final=cond.t_final, gamma=cond.gamma
        )
        r2_fv = jnp.mean(rfv ** 2, axis=-1)
        if causal_eps > 0.0:
            t_mid = 0.5 * (bx[:, 2] + bx[:, 3])
            bin_losses = []
            for k in range(n_bins):
                mask = ((t_mid >= edges[k]) & (t_mid < edges[k + 1])).astype(jnp.float32)
                bin_losses.append(jnp.sum(r2_fv * mask) / (jnp.sum(mask) + 1e-6))
            bl = jnp.stack(bin_losses)
            cum = jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(bl[:-1])])
            w_c = jax.lax.stop_gradient(jnp.exp(-causal_eps * cum))
            l_fv = jnp.mean(w_c * bl)
        else:
            l_fv = jnp.mean(r2_fv)

        if w_pde > 0.0:
            rpde = euler_strong_residual(
                _raw, xt_p, t_final=cond.t_final, gamma=cond.gamma, art_visc=art_visc
            )
            l_pde = jnp.mean(rpde ** 2)
        else:
            l_pde = jnp.asarray(0.0, dtype=jnp.float32)

        l_ent = jnp.mean(rent ** 2)
        ric = euler_raw_to_prim(_raw(xt_ic)) - ic_t
        rbl = euler_raw_to_prim(_raw(xt_bcl)) - bcl_t
        rbr = euler_raw_to_prim(_raw(xt_bcr)) - bcr_t
        l_ic = jnp.mean(ric ** 2)
        l_bc = 0.5 * (jnp.mean(rbl ** 2) + jnp.mean(rbr ** 2))
        total = w_fv * l_fv + w_pde * l_pde + w_ent * l_ent + w_ic * l_ic + w_bc * l_bc
        return total

    def make_batch(k):
        k1, k2 = jax.random.split(k)
        return (
            _sample_euler_boxes(k1, 64),
            jax.random.uniform(k2, (128, 2), minval=0.01, maxval=0.99),
        )

    batches = jax.vmap(make_batch)(jax.random.split(jax.random.PRNGKey(seed + 4), int(stage3_steps)))

    @jax.jit
    def run_scan(p0, s0, inps):
        def body(carry, inp):
            p, s = carry
            val, g = jax.value_and_grad(loss_fn)(p, inp)
            upd, sn = opt.update(g, s, p)
            return (optax.apply_updates(p, upd), sn), val

        return jax.lax.scan(body, (p0, s0), inps)

    (p3_f, _), vals = run_scan(p3, opt.init(p3), batches)
    m3 = _eval_euler_metrics(
        lambda xt: stage3_model.apply(p3_f, xt),
        cond, boxes_eval, w_fv, w_ent, w_ic, w_bc,
    )
    if not np.isfinite(m3["total_loss"]) or m3["total_loss"] > m2["total_loss"]:
        return MetaSolveResult(
            stage_used=2,
            predict_fn=lambda xt: euler_raw_to_prim(
                meta_model.apply(meta_params, xt, z_star, method=meta_model.decode)
            ),
            z_star=z_star,
            metrics=m2,
            meta_params=meta_params,
            ingested=False,
            wall_time_s=time.perf_counter() - t0,
            pinn_loss_hist=[float(v) for v in vals],
        )

    pred_jit = jax.jit(lambda xt: euler_raw_to_prim(stage3_model.apply(p3_f, xt)))
    return MetaSolveResult(
        stage_used=3,
        predict_fn=pred_jit,
        z_star=z_star,
        metrics=m3,
        meta_params=meta_params,
        ingested=False,
        wall_time_s=time.perf_counter() - t0,
        pinn_loss_hist=[float(v) for v in vals],
    )


def diagnose_euler_meta(
    meta_model: nn.Module,
    params,
    store: Optional[MetaReplayStore],
    cond: Euler1DCondition,
    ref_prim: jnp.ndarray,
    xt_eval: jnp.ndarray,
    *,
    z: Optional[jnp.ndarray] = None,
    n_boxes: int = 96,
    seed: int = 0,
) -> dict:
    """Compute relative L2 errors, FV/entropy conservation, OOD, and chart diagnostics."""
    if z is None:
        z = meta_model.apply(
            params, jnp.asarray(cond.condition, dtype=jnp.float32), method=meta_model.encode
        )

    def _raw(xt):
        return meta_model.apply(params, xt, z, method=meta_model.decode)

    pred_np = np.asarray(euler_raw_to_prim(_raw(xt_eval)), dtype=np.float64)
    ref_np = np.asarray(ref_prim, dtype=np.float64)
    rel_rho = float(np.linalg.norm(pred_np[:, 0] - ref_np[:, 0]) / (np.linalg.norm(ref_np[:, 0]) + 1e-12))
    rel_u = float(np.linalg.norm(pred_np[:, 1] - ref_np[:, 1]) / (np.linalg.norm(ref_np[:, 1]) + 1e-12))
    rel_p = float(np.linalg.norm(pred_np[:, 2] - ref_np[:, 2]) / (np.linalg.norm(ref_np[:, 2]) + 1e-12))

    boxes = _sample_euler_boxes(jax.random.PRNGKey(seed), int(n_boxes))
    met = _eval_euler_metrics(_raw, cond, boxes, 1.0, 0.5, 15.0, 10.0)

    if store is not None and len(store) > 0:
        conds = jnp.asarray(np.stack([s.condition for s in store.snapshots]), dtype=jnp.float32)
        z_tr = np.asarray(
            jax.vmap(lambda c: meta_model.apply(params, c, method=meta_model.encode))(conds),
            dtype=np.float64,
        )
        latent_erank = float(erank(z_tr)) if len(store) >= 2 else 0.0
        mu_z = z_tr.mean(axis=0)
        sigma_z = np.maximum(z_tr.std(axis=0), 0.25)
        ood_mahal = float(np.sqrt(np.mean(((np.asarray(z) - mu_z) / sigma_z) ** 2)))
    else:
        latent_erank = 0.0
        ood_mahal = 0.0

    out = {
        "rel_l2_rho": rel_rho,
        "rel_l2_u": rel_u,
        "rel_l2_p": rel_p,
        "rel_l2_mean": float((rel_rho + rel_u + rel_p) / 3.0),
        "fv_rms": met["fv_rms"],
        "ent_rms": met["ent_rms"],
        "ic_rms": met["ic_rms"],
        "bc_rms": met["bc_rms"],
        "latent_erank": latent_erank,
        "ood_mahalanobis": ood_mahal,
        "z_norm": float(jnp.linalg.norm(z)),
    }

    if isinstance(meta_model, MixtureOfChartsMetaModel):
        w = np.asarray(
            meta_model.apply(params, xt_eval, z, method=meta_model.chart_weights),
            dtype=np.float64,
        )
        w_clip = np.clip(w, 1e-12, 1.0)
        out["chart_entropy"] = float(np.mean(-np.sum(w_clip * np.log(w_clip), axis=-1)))
        out["active_charts"] = int(np.sum(np.mean(w, axis=0) > 0.05))
    return out
