"""Continual equation meta-learning pipeline for the 1-D Viscous Burgers PDE."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

from underPINN.callbacks.base import Callback
from underPINN.core.config import TrainingConfig
from underPINN.diagnostics.modal import modal_error, sine_coefficients
from underPINN.diagnostics.profile import binned_mean
from underPINN.diagnostics.representation import erank
from underPINN.losses.loss import PINNLoss
from underPINN.meta.diffusion import (
    MetaSolveResult,
    _anchor_coords,
    _cross_cov_penalty,
    _latent_prior_stats,
    _lm_gn_adapt,
    build_warm_started_pinn,
)
from underPINN.meta.models import EquationMetaModel
from underPINN.meta.store import FlowSnapshot, MetaReplayStore
from underPINN.pde.burgers import BurgersPDE
from underPINN.solver.fbpinn import FBPINNSolver


@dataclass
class Burgers1DCondition:
    """Nondimensional condition bundle for one 1-D Viscous Burgers problem."""
    condition: np.ndarray
    ic_vals: np.ndarray
    bc_left: np.ndarray
    bc_right: np.ndarray
    x_ic: np.ndarray
    t_bc: np.ndarray
    nu: float
    log_nu: float
    phys_features: np.ndarray
    L: float = 1.0
    T: float = 1.0
    dst_modes: Optional[np.ndarray] = None
    flow_features: Optional[np.ndarray] = None


def compute_burgers_flow_features(
    nu: float,
    u0: np.ndarray,
    x_ic: np.ndarray,
    bc_l0: float = 0.0,
    bc_r0: float = 0.0,
    n_modes: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute DST spectral modes and 8-D nonlinear Burgers regime invariants.

    Returns ``(dst_modes, flow_features)`` where ``flow_features`` is:
    ``[log_nu, log_re, log_compress, mean_u0, grad_rms, k_eff, signed_mom, high_freq_frac]``.
    """
    nu_f = float(nu)
    u0_a = np.asarray(u0, dtype=np.float64)
    x_a = np.asarray(x_ic, dtype=np.float64)
    u_bc_lin = float(bc_l0) + (float(bc_r0) - float(bc_l0)) * x_a
    u0_hom = u0_a - u_bc_lin

    dst_modes = np.asarray(
        sine_coefficients(u0_hom, x_a, n_modes=int(n_modes), x0=0.0, length=1.0),
        dtype=np.float32,
    )

    du = np.diff(u0_a) / np.maximum(np.diff(x_a), 1e-8)
    log_nu = float(np.log(max(nu_f, 1e-12)))
    max_abs_u0 = float(np.max(np.abs(u0_a)))
    u_rms = float(np.sqrt(np.mean(u0_a ** 2)))
    grad_rms = float(np.sqrt(np.mean(du ** 2)))
    log_re = float(np.log(max(max_abs_u0, 1e-4) / max(nu_f, 1e-6)))
    log_compress = float(np.log(1.0 + max(0.0, float(-np.min(du)))))
    mean_u0 = float(np.mean(u0_a))
    k_eff = float(grad_rms / (np.pi * u_rms + 1e-6))
    signed_mom = float(np.mean(u0_a * np.abs(u0_a)))
    energy_tot = float(np.sum(dst_modes ** 2)) + 1e-8
    high_freq_frac = float(np.sum(dst_modes[2:] ** 2) / energy_tot)

    flow_features = np.array(
        [
            log_nu,
            log_re,
            log_compress,
            mean_u0,
            grad_rms,
            k_eff,
            signed_mom,
            high_freq_frac,
        ],
        dtype=np.float32,
    )
    return dst_modes, flow_features


def make_burgers_condition(
    nu: float,
    u0_fn: Callable,
    bc_left_fn: Callable,
    bc_right_fn: Callable,
    *,
    L: float = 1.0,
    T: float = 1.0,
    n_ic: int = 64,
    n_bc: int = 32,
    n_modes: int = 16,
    rich_condition: bool = False,
) -> Burgers1DCondition:
    """Sample physical IC/BC functions into a Burgers condition vector.

    When ``rich_condition=True``, ``phys_features`` holds the 8-D Burgers regime
    invariants and ``condition = [flow_features, dst_modes, bc_l, bc_r]``.
    """
    nu_f = float(nu)
    log_nu = float(np.log(max(nu_f, 1e-12)))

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

    dst_modes, flow_features = compute_burgers_flow_features(
        nu_f, u0, x_ic, bc_l0=float(bc_l[0]), bc_r0=float(bc_r[0]), n_modes=n_modes
    )

    if rich_condition:
        phys_features = flow_features.copy()
        condition = np.concatenate([flow_features, dst_modes, bc_l, bc_r]).astype(np.float32)
    else:
        dx = 1.0 / max(int(n_ic) - 1, 1)
        grad_rms = float(np.sqrt(np.mean((np.diff(u0) / dx) ** 2)))
        max_abs_u0 = float(np.max(np.abs(u0)))
        phys_features = np.array(
            [log_nu, float(np.mean(u0)), grad_rms, max_abs_u0],
            dtype=np.float32,
        )
        condition = np.concatenate([[log_nu], u0, bc_l, bc_r]).astype(np.float32)

    return Burgers1DCondition(
        condition=condition,
        ic_vals=u0,
        bc_left=bc_l,
        bc_right=bc_r,
        x_ic=x_ic,
        t_bc=t_bc,
        nu=nu_f,
        log_nu=log_nu,
        phys_features=phys_features,
        L=float(L),
        T=float(T),
        dst_modes=dst_modes,
        flow_features=flow_features,
    )


def _eval_bc(bc, t: float) -> float:
    return float(bc(t)) if callable(bc) else float(bc)


def burgers_1d_reference(
    nu: float,
    u0_fn: Callable,
    bc_left=0.0,
    bc_right=0.0,
    *,
    nx: int = 129,
    nt: int = 400,
    scheme: str = "auto",
    cfl: float = 0.35,
) -> Callable[[np.ndarray], np.ndarray]:
    """Solve 1-D viscous Burgers ``u_t + u u_x = nu u_xx`` on ``[0, 1]^2``.

    Supports two schemes (``scheme="auto"`` picks ``"tvd"`` for ``nu < 0.01``
    and ``"central"`` otherwise):
    - ``"central"``: semi-implicit Crank–Nicolson diffusion + 2nd-order conservative
      central advection (Heun predictor–corrector).
    - ``"tvd"``: shock-capturing conservative MUSCL (Van Leer TVD limiter) +
      Rusanov flux + SSP-RK2 advection + O(N) Thomas Crank–Nicolson diffusion,
      with automatic CFL time-stepping and zero Gibbs oscillations at low ``nu``.
    Returns a vectorized bilinear interpolator ``interp(xt)``.
    """
    mode = scheme.lower()
    if mode not in ("auto", "central", "tvd"):
        raise ValueError(f"Unknown scheme '{scheme}'; expected 'auto', 'central', or 'tvd'")
    use_tvd = (mode == "tvd") or (mode == "auto" and float(nu) < 0.01)

    if use_tvd:
        nx = max(int(nx), 257)
        x = np.linspace(0.0, 1.0, nx, dtype=np.float64)
        dx = x[1] - x[0]
        u0 = np.asarray(u0_fn(x), dtype=np.float64).copy()
        u0[0] = _eval_bc(bc_left, 0.0)
        u0[-1] = _eval_bc(bc_right, 0.0)
        umax = max(float(np.max(np.abs(u0))), 0.5)
        nt = max(int(nt), int(np.ceil(1.0 / (float(cfl) * dx / umax))))
        t = np.linspace(0.0, 1.0, nt + 1, dtype=np.float64)
        dt = t[1] - t[0]

        m = nx - 2
        r = 0.5 * dt * float(nu) / (dx * dx)
        a_sub = -r * np.ones(m - 1, dtype=np.float64)
        b_diag = (1.0 + 2.0 * r) * np.ones(m, dtype=np.float64)
        c_sup = -r * np.ones(m - 1, dtype=np.float64)
        c_p = np.zeros(m - 1, dtype=np.float64)
        d_inv = np.zeros(m, dtype=np.float64)
        d_inv[0] = 1.0 / b_diag[0]
        c_p[0] = c_sup[0] * d_inv[0]
        for i in range(1, m - 1):
            d_inv[i] = 1.0 / (b_diag[i] - a_sub[i - 1] * c_p[i - 1])
            c_p[i] = c_sup[i] * d_inv[i]
        d_inv[m - 1] = 1.0 / (b_diag[m - 1] - a_sub[m - 2] * c_p[m - 2])

        def _thomas(rhs: np.ndarray) -> np.ndarray:
            y = np.empty(m, dtype=np.float64)
            y[0] = rhs[0] * d_inv[0]
            for i in range(1, m):
                y[i] = (rhs[i] - a_sub[i - 1] * y[i - 1]) * d_inv[i]
            out = np.empty(m, dtype=np.float64)
            out[m - 1] = y[m - 1]
            for i in range(m - 2, -1, -1):
                out[i] = y[i] - c_p[i] * out[i + 1]
            return out

        def _rusanov_muscl(u_f: np.ndarray, bl: float, br: float) -> np.ndarray:
            g = np.empty(nx + 2, dtype=np.float64)
            g[1:-1] = u_f
            g[0] = 2.0 * bl - u_f[1]
            g[-1] = 2.0 * br - u_f[-2]
            dL = g[1:-1] - g[:-2]
            dR = g[2:] - g[1:-1]
            prod = dL * dR
            slope = np.where(prod > 0.0, 2.0 * prod / (dL + dR + 1e-30), 0.0)
            uL = u_f[:-1] + 0.5 * slope[:-1]
            uR = u_f[1:] - 0.5 * slope[1:]
            alpha = np.maximum(np.abs(uL), np.abs(uR))
            flux = 0.5 * (0.5 * uL ** 2 + 0.5 * uR ** 2) - 0.5 * alpha * (uR - uL)
            return -(flux[1:] - flux[:-1]) / dx

        U = np.zeros((nt + 1, nx), dtype=np.float64)
        U[0] = u0
        bc_rhs = np.zeros(m, dtype=np.float64)
        for n in range(nt):
            un = U[n]
            bl_n = _eval_bc(bc_left, t[n])
            br_n = _eval_bc(bc_right, t[n])
            bl_np1 = _eval_bc(bc_left, t[n + 1])
            br_np1 = _eval_bc(bc_right, t[n + 1])

            diff_rhs = r * (un[:-2] - 2.0 * un[1:-1] + un[2:])
            bc_rhs[0] = r * (bl_n + bl_np1)
            bc_rhs[-1] = r * (br_n + br_np1)
            base = un[1:-1] + diff_rhs + bc_rhs

            k1 = _rusanov_muscl(un, bl_n, br_n)
            u_s = un.copy()
            u_s[1:-1] = _thomas(base + dt * k1)
            u_s[0] = bl_np1
            u_s[-1] = br_np1

            k2 = _rusanov_muscl(u_s, bl_np1, br_np1)
            u_np1 = un.copy()
            u_np1[1:-1] = _thomas(base + 0.5 * dt * (k1 + k2))
            u_np1[0] = bl_np1
            u_np1[-1] = br_np1
            U[n + 1] = u_np1
    else:
        nx = int(nx)
        nt = int(nt)
        x = np.linspace(0.0, 1.0, nx, dtype=np.float64)
        t = np.linspace(0.0, 1.0, nt + 1, dtype=np.float64)
        dx = x[1] - x[0]
        dt = t[1] - t[0]

        U = np.zeros((nt + 1, nx), dtype=np.float64)
        U[0] = np.asarray(u0_fn(x), dtype=np.float64)
        U[0, 0] = _eval_bc(bc_left, 0.0)
        U[0, -1] = _eval_bc(bc_right, 0.0)

        m = nx - 2
        r = float(nu) / (dx * dx)
        main = -2.0 * r * np.ones(m, dtype=np.float64)
        off = r * np.ones(m - 1, dtype=np.float64)
        L_mat = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        eye = np.eye(m, dtype=np.float64)
        B_rhs = eye + 0.5 * dt * L_mat
        A_inv = np.linalg.inv(eye - 0.5 * dt * L_mat)

        def _adv(u_full: np.ndarray) -> np.ndarray:
            return -(u_full[2:] ** 2 - u_full[:-2] ** 2) / (4.0 * dx)

        bc_vec = np.zeros(m, dtype=np.float64)
        for n in range(nt):
            u_n = U[n]
            bl_n = _eval_bc(bc_left, t[n])
            br_n = _eval_bc(bc_right, t[n])
            bl_np1 = _eval_bc(bc_left, t[n + 1])
            br_np1 = _eval_bc(bc_right, t[n + 1])

            bc_vec[0] = 0.5 * dt * r * (bl_n + bl_np1)
            bc_vec[-1] = 0.5 * dt * r * (br_n + br_np1)

            base = B_rhs @ u_n[1:-1] + bc_vec
            adv_n = _adv(u_n)

            u_star = np.empty(nx, dtype=np.float64)
            u_star[0] = bl_np1
            u_star[-1] = br_np1
            u_star[1:-1] = A_inv @ (base + dt * adv_n)

            adv_star = _adv(u_star)
            u_np1 = np.empty(nx, dtype=np.float64)
            u_np1[0] = bl_np1
            u_np1[-1] = br_np1
            u_np1[1:-1] = A_inv @ (base + 0.5 * dt * (adv_n + adv_star))
            U[n + 1] = u_np1

    def interp(xt: np.ndarray) -> np.ndarray:
        pts = np.asarray(xt, dtype=np.float64)
        xq = np.clip(pts[:, 0], 0.0, 1.0)
        tq = np.clip(pts[:, 1], 0.0, 1.0)

        fx = xq * (nx - 1)
        ft = tq * nt
        ix = np.clip(np.floor(fx).astype(np.int64), 0, nx - 2)
        it = np.clip(np.floor(ft).astype(np.int64), 0, nt - 1)
        wx = fx - ix
        wt = ft - it

        u00 = U[it, ix]
        u10 = U[it, ix + 1]
        u01 = U[it + 1, ix]
        u11 = U[it + 1, ix + 1]
        u_val = (
            (1.0 - wt) * ((1.0 - wx) * u00 + wx * u10)
            + wt * ((1.0 - wx) * u01 + wx * u11)
        )
        return u_val.astype(np.float32)

    return interp


def burgers_envelope(xt: jnp.ndarray) -> jnp.ndarray:
    """Smooth ``C^inf`` envelope vanishing on ``t=0, x=0, x=1`` and ``O(1)`` inside."""
    return jnp.tanh(4.0 * xt[..., 1]) * 4.0 * xt[..., 0] * (1.0 - xt[..., 0])


def burgers_heat_lift(
    xt: jnp.ndarray,
    dst_modes: jnp.ndarray,
    nu,
    bc_left=0.0,
    bc_right=0.0,
) -> jnp.ndarray:
    """Analytical linear-diffusion lift satisfying exact IC and linear Dirichlet BCs."""
    x = xt[..., 0]
    t = xt[..., 1]
    ks = jnp.arange(1, dst_modes.shape[0] + 1, dtype=xt.dtype)
    angles = jnp.pi * x[..., None] * ks
    decay = jnp.exp(-((jnp.pi * ks) ** 2) * nu * t[..., None])
    u_bc = bc_left + (bc_right - bc_left) * x
    return u_bc + jnp.sum(dst_modes * jnp.sin(angles) * decay, axis=-1)


def predict_burgers_lifted(
    meta_model: EquationMetaModel,
    params,
    xt: jnp.ndarray,
    z: jnp.ndarray,
    dst_modes: jnp.ndarray,
    nu,
    bc_left=0.0,
    bc_right=0.0,
) -> jnp.ndarray:
    """Evaluate hard-lifted Burgers field ``u_heat(xt) + env(xt) * f_theta(xt, z)``."""
    u_lift = burgers_heat_lift(xt, dst_modes, nu, bc_left=bc_left, bc_right=bc_right)
    env = burgers_envelope(xt)
    u_corr = meta_model.apply(params, xt, z, method=meta_model.decode)[:, 0]
    return u_lift + env * u_corr


class LiftedResidualBurgersModel(nn.Module):
    """Stage-3 hard-lifted Burgers PINN with Fourier residual branch.

    Computes ``u(xt) = u_heat(xt) + env(xt) * (f_theta(xt, z*) + delta_psi(xt))``
    with ``delta_psi`` zero-initialized at the output layer so epoch 0 matches
    Stage 2 identically and IC/BC error stays identically zero.
    """
    meta_model: EquationMetaModel
    meta_params: Any
    z_star: jnp.ndarray
    dst_modes: jnp.ndarray
    nu: float
    bc_left: float = 0.0
    bc_right: float = 0.0
    delta_layers: Tuple[int, ...] = (48, 48, 1)
    delta_num_freq: int = 2
    meta_scale: float = 1.0

    @nn.compact
    def __call__(self, xt: jnp.ndarray) -> jnp.ndarray:
        dst_sg = jax.lax.stop_gradient(jnp.asarray(self.dst_modes, dtype=xt.dtype))
        nu_sg = jax.lax.stop_gradient(jnp.asarray(self.nu, dtype=xt.dtype))
        bl_sg = jax.lax.stop_gradient(jnp.asarray(self.bc_left, dtype=xt.dtype))
        br_sg = jax.lax.stop_gradient(jnp.asarray(self.bc_right, dtype=xt.dtype))
        u_lift = burgers_heat_lift(xt, dst_sg, nu_sg, bc_left=bl_sg, bc_right=br_sg)
        env = burgers_envelope(xt)
        u_meta = float(self.meta_scale) * self.meta_model.apply(
            jax.lax.stop_gradient(self.meta_params),
            xt,
            jax.lax.stop_gradient(self.z_star),
            method=self.meta_model.decode,
        )[:, 0]

        lead = xt.shape[:-1]
        if self.delta_num_freq > 0:
            freqs = jnp.arange(1, self.delta_num_freq + 1, dtype=xt.dtype)
            angles = 2.0 * jnp.pi * xt[..., None] * freqs
            sin = jnp.sin(angles).reshape(*lead, -1)
            cos = jnp.cos(angles).reshape(*lead, -1)
            h = jnp.concatenate([xt, sin, cos], axis=-1)
        else:
            h = xt
        for w in self.delta_layers[:-1]:
            h = nn.tanh(nn.Dense(w)(h))
        delta = nn.Dense(
            self.delta_layers[-1],
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )(h)[..., 0]
        return (u_lift + env * (u_meta + delta))[..., None]


def burgers_residual(
    meta_model: EquationMetaModel,
    params,
    xt: jnp.ndarray,
    z: jnp.ndarray,
    nu,
) -> jnp.ndarray:
    """Compute ``u_t + u * u_x - nu * u_xx`` using single-pass ``jvp(val_and_grad)``."""
    def u_single(xy_i):
        return meta_model.apply(
            params, xy_i[None, :], z, method=meta_model.decode
        )[0, 0]

    def per_point(xy_i):
        def val_and_grad(pt):
            u_val, vjp_fn = jax.vjp(u_single, pt)
            grad_vec = vjp_fn(jnp.asarray(1.0, dtype=pt.dtype))[0]
            return grad_vec, u_val

        (grad_vec, u_val), (jvp_grad, _) = jax.jvp(
            val_and_grad, (xy_i,), (jnp.array([1.0, 0.0], dtype=xy_i.dtype),)
        )
        return grad_vec[1] + u_val * grad_vec[0] - nu * jvp_grad[0]

    return jax.vmap(per_point)(xt)


def burgers_lifted_residual(
    meta_model: EquationMetaModel,
    params,
    xt: jnp.ndarray,
    z: jnp.ndarray,
    dst_modes: jnp.ndarray,
    nu,
    bc_left=0.0,
    bc_right=0.0,
) -> jnp.ndarray:
    """Compute Burgers residual ``u_t + u u_x - nu u_xx`` for the lifted field."""
    def u_single(xy_i):
        return predict_burgers_lifted(
            meta_model, params, xy_i[None, :], z, dst_modes, nu, bc_left=bc_left, bc_right=bc_right
        )[0]

    def per_point(xy_i):
        def val_and_grad(pt):
            u_val, vjp_fn = jax.vjp(u_single, pt)
            grad_vec = vjp_fn(jnp.asarray(1.0, dtype=pt.dtype))[0]
            return grad_vec, u_val

        (grad_vec, u_val), (jvp_grad, _) = jax.jvp(
            val_and_grad, (xy_i,), (jnp.array([1.0, 0.0], dtype=xy_i.dtype),)
        )
        return grad_vec[1] + u_val * grad_vec[0] - nu * jvp_grad[0]

    return jax.vmap(per_point)(xt)


def _burgers_heat_pde_rms(
    xt: jnp.ndarray,
    dst_modes: jnp.ndarray,
    nu,
    bc_left=0.0,
    bc_right=0.0,
) -> float:
    """Compute Burgers PDE residual RMS of the pure analytical linear-diffusion lift."""
    def u_single(xy_i):
        return burgers_heat_lift(
            xy_i[None, :], dst_modes, nu, bc_left=bc_left, bc_right=bc_right
        )[0]

    def per_point(xy_i):
        def val_and_grad(pt):
            u_val, vjp_fn = jax.vjp(u_single, pt)
            grad_vec = vjp_fn(jnp.asarray(1.0, dtype=pt.dtype))[0]
            return grad_vec, u_val

        (grad_vec, u_val), (jvp_grad, _) = jax.jvp(
            val_and_grad, (xy_i,), (jnp.array([1.0, 0.0], dtype=xy_i.dtype),)
        )
        return grad_vec[1] + u_val * grad_vec[0] - nu * jvp_grad[0]

    r = jax.vmap(per_point)(xt)
    return float(jnp.sqrt(jnp.mean(r ** 2)))


def _select_rar_points(
    res_fn: Callable[[jnp.ndarray], jnp.ndarray],
    n_int: int,
    rar_candidates: int,
    seed: int,
) -> jnp.ndarray:
    """Return half top-residual (RAR) points + half uniform points on ``[0.01, 0.99]^2``."""
    k_cand, k_uni = jax.random.split(jax.random.PRNGKey(seed))
    if rar_candidates <= n_int:
        return jax.random.uniform(k_cand, (n_int, 2), minval=0.01, maxval=0.99)
    xt_cand = jax.random.uniform(k_cand, (int(rar_candidates), 2), minval=0.01, maxval=0.99)
    abs_r = jnp.abs(res_fn(xt_cand))
    n_top = int(n_int) // 2
    n_uni = int(n_int) - n_top
    top_idx = jnp.argsort(abs_r)[-n_top:]
    xt_top = xt_cand[top_idx]
    xt_uni = jax.random.uniform(k_uni, (n_uni, 2), minval=0.01, maxval=0.99)
    return jnp.concatenate([xt_top, xt_uni], axis=0)


def _ensure_dst_modes(cond: Burgers1DCondition, n_modes: int = 16) -> np.ndarray:
    if cond.dst_modes is not None:
        return np.asarray(cond.dst_modes, dtype=np.float32)
    dst, _ = compute_burgers_flow_features(
        cond.nu,
        cond.ic_vals,
        cond.x_ic,
        bc_l0=float(cond.bc_left[0]),
        bc_r0=float(cond.bc_right[0]),
        n_modes=n_modes,
    )
    return dst


def _eval_burgers_metrics(
    meta_model: EquationMetaModel,
    params,
    z: jnp.ndarray,
    cond: Burgers1DCondition,
    xt_int: jnp.ndarray,
    w_pde: float,
    w_ic: float,
    w_bc: float,
    *,
    lifted: bool = False,
    n_modes: int = 16,
) -> dict:
    xt_ic, xt_bcl, xt_bcr = _anchor_coords(len(cond.ic_vals), len(cond.bc_left))
    u0 = jnp.asarray(cond.ic_vals, dtype=jnp.float32)
    bcl = jnp.asarray(cond.bc_left, dtype=jnp.float32)
    bcr = jnp.asarray(cond.bc_right, dtype=jnp.float32)
    nu = jnp.asarray(cond.nu, dtype=jnp.float32)

    if lifted:
        dst = jnp.asarray(_ensure_dst_modes(cond, n_modes=n_modes), dtype=jnp.float32)
        bl0 = jnp.asarray(float(cond.bc_left[0]), dtype=jnp.float32)
        br0 = jnp.asarray(float(cond.bc_right[0]), dtype=jnp.float32)
        res = burgers_lifted_residual(
            meta_model, params, xt_int, z, dst, nu, bc_left=bl0, bc_right=br0
        )
        u_ic = predict_burgers_lifted(
            meta_model, params, xt_ic, z, dst, nu, bc_left=bl0, bc_right=br0
        )
        u_bcl = predict_burgers_lifted(
            meta_model, params, xt_bcl, z, dst, nu, bc_left=bl0, bc_right=br0
        )
        u_bcr = predict_burgers_lifted(
            meta_model, params, xt_bcr, z, dst, nu, bc_left=bl0, bc_right=br0
        )
        l_pde = jnp.mean(res ** 2)
        l_ic = jnp.mean((u_ic - u0) ** 2)
        l_bc = 0.5 * (jnp.mean((u_bcl - bcl) ** 2) + jnp.mean((u_bcr - bcr) ** 2))
        total = w_pde * l_pde
    else:
        res = burgers_residual(meta_model, params, xt_int, z, nu)
        u_ic = meta_model.apply(params, xt_ic, z, method=meta_model.decode)[:, 0]
        u_bcl = meta_model.apply(params, xt_bcl, z, method=meta_model.decode)[:, 0]
        u_bcr = meta_model.apply(params, xt_bcr, z, method=meta_model.decode)[:, 0]
        l_pde = jnp.mean(res ** 2)
        l_ic = jnp.mean((u_ic - u0) ** 2)
        l_bc = 0.5 * (jnp.mean((u_bcl - bcl) ** 2) + jnp.mean((u_bcr - bcr) ** 2))
        total = w_pde * l_pde + w_ic * l_ic + w_bc * l_bc

    return {
        "total_loss": float(total),
        "pde_rms": float(jnp.sqrt(l_pde)),
        "ic_rms": float(jnp.sqrt(l_ic)),
        "bc_rms": float(jnp.sqrt(l_bc)),
    }


def adapt_burgers_latent(
    meta_model: EquationMetaModel,
    params,
    cond: Burgers1DCondition,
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
    lifted: bool = False,
    n_modes: int = 16,
    rar_candidates: int = 0,
    seed: int = 0,
) -> Tuple[jnp.ndarray, dict]:
    """Stage 2: freeze ``params`` and optimize only ``z`` (``"gn"`` or ``"adam"``).

    When ``lifted=True``, optimizes only the PDE residual (IC/BC are hard-enforced),
    supports RAR collocation via ``rar_candidates``, and guards against OOD drift by
    reverting to ``z0`` if ``pde_rms`` does not improve.
    """
    params_frozen = jax.lax.stop_gradient(params)
    z0 = meta_model.apply(
        params_frozen, jnp.asarray(cond.condition, dtype=jnp.float32), method=meta_model.encode
    )
    xt_ic, xt_bcl, xt_bcr = _anchor_coords(len(cond.ic_vals), len(cond.bc_left))
    u0 = jnp.asarray(cond.ic_vals, dtype=jnp.float32)
    bcl = jnp.asarray(cond.bc_left, dtype=jnp.float32)
    bcr = jnp.asarray(cond.bc_right, dtype=jnp.float32)
    nu = jnp.asarray(cond.nu, dtype=jnp.float32)

    if lifted:
        dst = jnp.asarray(_ensure_dst_modes(cond, n_modes=n_modes), dtype=jnp.float32)
        bl0 = jnp.asarray(float(cond.bc_left[0]), dtype=jnp.float32)
        br0 = jnp.asarray(float(cond.bc_right[0]), dtype=jnp.float32)
        if rar_candidates > n_int:
            xt_int = _select_rar_points(
                lambda pts: burgers_lifted_residual(
                    meta_model, params_frozen, pts, z0, dst, nu, bc_left=bl0, bc_right=br0
                ),
                n_int=n_int,
                rar_candidates=rar_candidates,
                seed=seed,
            )
        else:
            xt_int = jax.random.uniform(
                jax.random.PRNGKey(seed), (n_int, 2), minval=0.01, maxval=0.99
            )
    else:
        xt_int = jax.random.uniform(
            jax.random.PRNGKey(seed), (n_int, 2), minval=0.01, maxval=0.99
        )

    mode = method.lower()
    if mode == "gn":
        s_pde = float(np.sqrt(w_pde / max(n_int, 1)))
        s_ic = float(np.sqrt(w_ic / max(len(cond.ic_vals), 1)))
        s_bc = float(np.sqrt(0.5 * w_bc / max(len(cond.bc_left), 1)))
        s_z = float(np.sqrt(w_z / max(int(z0.shape[0]), 1))) if w_z > 0.0 else 0.0

        def residual_vec(z):
            if lifted:
                res = burgers_lifted_residual(
                    meta_model, params_frozen, xt_int, z, dst, nu, bc_left=bl0, bc_right=br0
                )
                parts = [s_pde * res]
            else:
                res = burgers_residual(meta_model, params_frozen, xt_int, z, nu)
                u_ic = meta_model.apply(params_frozen, xt_ic, z, method=meta_model.decode)[:, 0]
                u_bcl = meta_model.apply(params_frozen, xt_bcl, z, method=meta_model.decode)[:, 0]
                u_bcr = meta_model.apply(params_frozen, xt_bcr, z, method=meta_model.decode)[:, 0]
                parts = [
                    s_pde * res,
                    s_ic * (u_ic - u0),
                    s_bc * (u_bcl - bcl),
                    s_bc * (u_bcr - bcr),
                ]
            if w_z > 0.0:
                parts.append(s_z * (z - z0))
            return jnp.concatenate(parts)

        z_cand = _lm_gn_adapt(residual_vec, z0, gn_steps=gn_steps, damping=damping)
    elif mode == "adam":
        opt = optax.adam(lr)
        opt_state = opt.init(z0)

        def loss_fn(z):
            if lifted:
                res = burgers_lifted_residual(
                    meta_model, params_frozen, xt_int, z, dst, nu, bc_left=bl0, bc_right=br0
                )
                total = w_pde * jnp.mean(res ** 2)
            else:
                res = burgers_residual(meta_model, params_frozen, xt_int, z, nu)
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

        (z_cand, _), _ = jax.jit(
            lambda zi, si: jax.lax.scan(scan_body, (zi, si), None, length=steps)
        )(z0, opt_state)
    else:
        raise ValueError(
            f"Unknown adapt_burgers_latent method '{method}'; expected 'gn' or 'adam'"
        )

    m_cand = _eval_burgers_metrics(
        meta_model, params_frozen, z_cand, cond, xt_int, w_pde, w_ic, w_bc,
        lifted=lifted, n_modes=n_modes,
    )
    if lifted:
        m0 = _eval_burgers_metrics(
            meta_model, params_frozen, z0, cond, xt_int, w_pde, w_ic, w_bc,
            lifted=True, n_modes=n_modes,
        )
        if not np.isfinite(m_cand["pde_rms"]) or m_cand["pde_rms"] > m0["pde_rms"]:
            return z0, m0
    return z_cand, m_cand


def update_burgers_meta_model(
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
    lifted: bool = False,
    n_modes: int = 16,
    opt_state=None,
    seed: int = 0,
):
    """Stage 4: amortized replay update for nonlinear 1-D Burgers with condition geodesics.

    Reads ``log_nu`` from ``FlowSnapshot.log_fo`` so ``MetaReplayStore`` works unchanged.
    When ``lifted=True``, computes ``dst_modes`` per snapshot on the fly and trains only
    the nonlinear correction residual around the analytical linear-diffusion lift.
    """
    if len(store) == 0:
        raise ValueError("Cannot update Burgers meta-model from an empty MetaReplayStore")

    conds = jnp.asarray(np.stack([s.condition for s in store.snapshots]), dtype=jnp.float32)
    coords = jnp.asarray(np.stack([s.coords for s in store.snapshots]), dtype=jnp.float32)
    fields = jnp.asarray(np.stack([s.fields[:, 0] for s in store.snapshots]), dtype=jnp.float32)
    ic_vals = jnp.asarray(np.stack([s.ic_vals for s in store.snapshots]), dtype=jnp.float32)
    bc_left = jnp.asarray(np.stack([s.bc_left for s in store.snapshots]), dtype=jnp.float32)
    bc_right = jnp.asarray(np.stack([s.bc_right for s in store.snapshots]), dtype=jnp.float32)
    log_nus = jnp.asarray([s.log_fo for s in store.snapshots], dtype=jnp.float32)
    nus = jnp.exp(log_nus)
    phys_feats = jnp.asarray(
        np.stack([s.phys_features for s in store.snapshots]), dtype=jnp.float32
    )

    if lifted:
        dst_list = []
        for s in store.snapshots:
            x_ic = np.linspace(0.0, 1.0, len(s.ic_vals), dtype=np.float32)
            dst_s, _ = compute_burgers_flow_features(
                float(np.exp(s.log_fo)),
                s.ic_vals,
                x_ic,
                bc_l0=float(s.bc_left[0]),
                bc_r0=float(s.bc_right[0]),
                n_modes=n_modes,
            )
            dst_list.append(dst_s)
        dst_all = jnp.asarray(np.stack(dst_list), dtype=jnp.float32)
        bl0_all = bc_left[:, 0]
        br0_all = bc_right[:, 0]
    else:
        dst_all = jnp.zeros((conds.shape[0], n_modes), dtype=jnp.float32)
        bl0_all = jnp.zeros((conds.shape[0],), dtype=jnp.float32)
        br0_all = jnp.zeros((conds.shape[0],), dtype=jnp.float32)

    n_runs = conds.shape[0]
    eff_batch = n_runs if (batch_runs is None or batch_runs >= n_runs) else max(2, int(batch_runs))
    n_phys = min(phys_feats.shape[1], meta_model.latent_dim)
    xt_ic, xt_bcl, xt_bcr = _anchor_coords(ic_vals.shape[1], bc_left.shape[1])

    def decode_raw(p, xt_s, z_s):
        return meta_model.apply(p, xt_s, z_s, method=meta_model.decode)[:, 0]

    def decode_lifted(p, xt_s, z_s, dst_s, nu_s, bl0_s, br0_s):
        return predict_burgers_lifted(
            meta_model, p, xt_s, z_s, dst_s, nu_s, bc_left=bl0_s, bc_right=br0_s
        )

    use_distill = (w_distill > 0.0) and (n_runs >= 2)
    if use_distill:
        old_zs = jax.vmap(lambda c: meta_model.apply(params, c, method=meta_model.encode))(conds)
        if lifted:
            old_preds = jax.lax.stop_gradient(
                jax.vmap(decode_lifted, in_axes=(None, 0, 0, 0, 0, 0, 0))(
                    params, coords, old_zs, dst_all, nus, bl0_all, br0_all
                )
            )
        else:
            old_preds = jax.lax.stop_gradient(
                jax.vmap(decode_raw, in_axes=(None, 0, 0))(params, coords, old_zs)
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
        lnu_b = log_nus[idx]
        nu_b = nus[idx]
        pf_b = phys_feats[idx]
        dst_b = dst_all[idx]
        bl0_b = bl0_all[idx]
        br0_b = br0_all[idx]

        zs = jax.vmap(lambda c: meta_model.apply(p, c, method=meta_model.encode))(c_b)
        xt_pde = jax.random.uniform(k_pde, (eff_batch, n_pde, 2), minval=0.01, maxval=0.99)

        if lifted:
            pred_data = jax.vmap(decode_lifted, in_axes=(None, 0, 0, 0, 0, 0, 0))(
                p, xy_b, zs, dst_b, nu_b, bl0_b, br0_b
            )
            l_data = jnp.mean((pred_data - u_b) ** 2)
            l_icbc = jnp.asarray(0.0, dtype=jnp.float32)
            res = jax.vmap(burgers_lifted_residual, in_axes=(None, None, 0, 0, 0, 0, 0, 0))(
                meta_model, p, xt_pde, zs, dst_b, nu_b, bl0_b, br0_b
            )
            l_pde = jnp.mean(res ** 2)
        else:
            pred_data = jax.vmap(decode_raw, in_axes=(None, 0, 0))(p, xy_b, zs)
            l_data = jnp.mean((pred_data - u_b) ** 2)
            pred_ic = jax.vmap(lambda z: decode_raw(p, xt_ic, z))(zs)
            pred_bcl = jax.vmap(lambda z: decode_raw(p, xt_bcl, z))(zs)
            pred_bcr = jax.vmap(lambda z: decode_raw(p, xt_bcr, z))(zs)
            l_icbc = (
                jnp.mean((pred_ic - ic_b) ** 2)
                + 0.5 * jnp.mean((pred_bcl - bcl_b) ** 2)
                + 0.5 * jnp.mean((pred_bcr - bcr_b) ** 2)
            )
            res = jax.vmap(burgers_residual, in_axes=(None, None, 0, 0, 0))(
                meta_model, p, xt_pde, zs, nu_b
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

            nu_mix = jnp.exp(lam * lnu_b[idx_i] + (1.0 - lam) * lnu_b[idx_j])
            xt_geo = jax.random.uniform(k_geo, (eff_batch, n_pde, 2), minval=0.01, maxval=0.99)

            if lifted:
                dst_mix = lam[:, None] * dst_b[idx_i] + (1.0 - lam[:, None]) * dst_b[idx_j]
                bl0_mix = lam * bl0_b[idx_i] + (1.0 - lam) * bl0_b[idx_j]
                br0_mix = lam * br0_b[idx_i] + (1.0 - lam) * br0_b[idx_j]
                res_mix = jax.vmap(
                    burgers_lifted_residual, in_axes=(None, None, 0, 0, 0, 0, 0, 0)
                )(meta_model, p, xt_geo, z_mix, dst_mix, nu_mix, bl0_mix, br0_mix)
                l_geo = jnp.mean(res_mix ** 2) + w_geo_z * jnp.mean((z_mix - z_lin) ** 2)
            else:
                u0_mix = lam[:, None] * ic_b[idx_i] + (1.0 - lam[:, None]) * ic_b[idx_j]
                bcl_mix = lam[:, None] * bcl_b[idx_i] + (1.0 - lam[:, None]) * bcl_b[idx_j]
                bcr_mix = lam[:, None] * bcr_b[idx_i] + (1.0 - lam[:, None]) * bcr_b[idx_j]
                res_mix = jax.vmap(burgers_residual, in_axes=(None, None, 0, 0, 0))(
                    meta_model, p, xt_geo, z_mix, nu_mix
                )
                ic_mix = jax.vmap(lambda z: decode_raw(p, xt_ic, z))(z_mix)
                bcl_p = jax.vmap(lambda z: decode_raw(p, xt_bcl, z))(z_mix)
                bcr_p = jax.vmap(lambda z: decode_raw(p, xt_bcr, z))(z_mix)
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


def geodesic_burgers_check(
    meta_model: EquationMetaModel,
    params,
    c1: np.ndarray,
    c2: np.ndarray,
    nu1: float,
    nu2: float,
    *,
    n_alphas: int = 7,
    n_pts: int = 64,
    lifted: bool = False,
    dst1: Optional[np.ndarray] = None,
    dst2: Optional[np.ndarray] = None,
    seed: int = 0,
) -> dict:
    """Evaluate Burgers residual and field RMS along a condition-space geodesic."""
    c1_a = jnp.asarray(c1, dtype=jnp.float32)
    c2_a = jnp.asarray(c2, dtype=jnp.float32)
    alphas = np.linspace(0.0, 1.0, int(n_alphas), dtype=np.float32)
    xt = jax.random.uniform(jax.random.PRNGKey(seed), (n_pts, 2), minval=0.02, maxval=0.98)
    log_nu1 = float(np.log(max(nu1, 1e-12)))
    log_nu2 = float(np.log(max(nu2, 1e-12)))
    d1_a = jnp.asarray(dst1, dtype=jnp.float32) if (lifted and dst1 is not None) else None
    d2_a = jnp.asarray(dst2, dtype=jnp.float32) if (lifted and dst2 is not None) else None

    pde_rms = []
    field_rms = []
    for a in alphas:
        c_a = (1.0 - a) * c1_a + a * c2_a
        z_a = meta_model.apply(params, c_a, method=meta_model.encode)
        nu_a = float(np.exp((1.0 - a) * log_nu1 + a * log_nu2))
        if lifted and d1_a is not None and d2_a is not None:
            dst_a = (1.0 - a) * d1_a + a * d2_a
            res = burgers_lifted_residual(meta_model, params, xt, z_a, dst_a, nu_a)
            u = predict_burgers_lifted(meta_model, params, xt, z_a, dst_a, nu_a)
        else:
            res = burgers_residual(meta_model, params, xt, z_a, nu_a)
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


def infer_viscosity(
    meta_model: EquationMetaModel,
    params,
    xt_obs: jnp.ndarray,
    u_obs: jnp.ndarray,
    *,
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
    """Infer viscosity ``nu`` from sparse noisy observations with frozen ``params``."""
    params_frozen = jax.lax.stop_gradient(params)
    xt_nd = jnp.asarray(xt_obs, dtype=jnp.float32)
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

    def lhs_uxx(xy_i):
        def val_and_grad(pt):
            u_val, vjp_fn = jax.vjp(u_single, pt)
            grad_vec = vjp_fn(jnp.asarray(1.0, dtype=pt.dtype))[0]
            return grad_vec, u_val

        (grad_vec, u_val), (jvp_grad, _) = jax.jvp(
            val_and_grad, (xy_i,), (jnp.array([1.0, 0.0], dtype=xy_i.dtype),)
        )
        return grad_vec[1] + u_val * grad_vec[0], jvp_grad[0]

    lhs, uxx = jax.jit(jax.vmap(lhs_uxx))(xt_pde)
    nu_ls = jnp.sum(lhs * uxx) / (jnp.sum(uxx * uxx) + 1e-12)
    log_nu0 = jnp.log(jnp.clip(nu_ls, 1e-4, 2.0))

    opt_j = optax.adam(refine_lr)
    state0 = (z_fit, log_nu0)

    def joint_loss(state):
        z, log_nu = state
        nu = jnp.exp(jnp.clip(log_nu, -8.0, 2.0))
        u_pred = meta_model.apply(params_frozen, xt_nd, z, method=meta_model.decode)[:, 0]
        l_obs = jnp.mean((u_pred - u_target) ** 2)
        res = burgers_residual(meta_model, params_frozen, xt_pde, z, nu)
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
    log_nu_hat = float(jnp.clip(state_f[1], -8.0, 2.0))
    nu_hat = float(np.exp(log_nu_hat))
    metrics = {
        "nu_ls": float(nu_ls),
        "log_nu": log_nu_hat,
        "nu": nu_hat,
        "total_loss": float(total),
        "obs_rms": float(jnp.sqrt(l_obs)),
        "pde_rms": float(jnp.sqrt(l_pde)),
    }
    return nu_hat, z_hat, metrics


def diagnose_burgers_meta(
    meta_model: EquationMetaModel,
    params,
    store: Optional[MetaReplayStore],
    cond: Burgers1DCondition,
    u_ref: jnp.ndarray,
    xt_eval: jnp.ndarray,
    *,
    z: Optional[jnp.ndarray] = None,
    lifted: bool = False,
    potential: bool = False,
    n_modes: int = 16,
    nx: int = 41,
    nt: int = 41,
) -> dict:
    """Run ``underPINN.diagnostics`` checks on a Burgers meta-model prediction."""
    if z is None:
        z = meta_model.apply(
            params, jnp.asarray(cond.condition, dtype=jnp.float32), method=meta_model.encode
        )

    dst = jnp.asarray(_ensure_dst_modes(cond, n_modes=n_modes), dtype=jnp.float32)
    bl0 = float(cond.bc_left[0])
    br0 = float(cond.bc_right[0])
    u_heat = np.asarray(
        burgers_heat_lift(xt_eval, dst, cond.nu, bc_left=bl0, bc_right=br0), dtype=np.float64
    )
    u_ref_np = np.asarray(u_ref, dtype=np.float64)
    ref_norm = float(np.linalg.norm(u_ref_np)) + 1e-12
    heat_lift_rel_l2 = float(np.linalg.norm(u_heat - u_ref_np) / ref_norm)

    if potential:
        res_j, u_pred_j = burgers_hj_residual(
            meta_model, params, xt_eval, z, dst, cond.nu, bc_left=bl0, bc_right=br0
        )
        u_pred = np.asarray(u_pred_j, dtype=np.float64)
        res = np.asarray(res_j, dtype=np.float64)
    elif lifted:
        u_pred = np.asarray(
            predict_burgers_lifted(
                meta_model, params, xt_eval, z, dst, cond.nu, bc_left=bl0, bc_right=br0
            ),
            dtype=np.float64,
        )
        res = np.asarray(
            burgers_lifted_residual(
                meta_model, params, xt_eval, z, dst, cond.nu, bc_left=bl0, bc_right=br0
            ),
            dtype=np.float64,
        )
    else:
        u_pred = np.asarray(
            meta_model.apply(params, xt_eval, z, method=meta_model.decode)[:, 0],
            dtype=np.float64,
        )
        res = np.asarray(
            burgers_residual(meta_model, params, xt_eval, z, cond.nu),
            dtype=np.float64,
        )

    rel_l2 = float(np.linalg.norm(u_pred - u_ref_np) / ref_norm)
    pde_rms = float(np.sqrt(np.mean(res ** 2)))
    r2 = res ** 2
    residual_top10_share = float(
        np.sort(r2)[-max(1, len(r2) // 10):].sum() / (r2.sum() + 1e-12)
    )
    xt_train_sample = jax.random.uniform(
        jax.random.PRNGKey(0), (192, 2), minval=0.01, maxval=0.99
    )
    if potential:
        res_tr = np.asarray(
            burgers_hj_residual(
                meta_model, params, xt_train_sample, z, dst, cond.nu, bc_left=bl0, bc_right=br0
            )[0],
            dtype=np.float64,
        )
    elif lifted:
        res_tr = np.asarray(
            burgers_lifted_residual(
                meta_model, params, xt_train_sample, z, dst, cond.nu, bc_left=bl0, bc_right=br0
            ),
            dtype=np.float64,
        )
    else:
        res_tr = np.asarray(
            burgers_residual(meta_model, params, xt_train_sample, z, cond.nu),
            dtype=np.float64,
        )
    pde_tr_rms = float(np.sqrt(np.mean(res_tr ** 2)))
    offgrid_residual_ratio = float(pde_rms / (pde_tr_rms + 1e-12))

    u_ref_g = u_ref_np.reshape(nx, nt)
    u_pred_g = u_pred.reshape(nx, nt)
    xg = np.linspace(0.0, 1.0, nx, dtype=np.float64)
    t25_idx = min(nt - 1, max(0, int(round(0.25 * (nt - 1)))))
    ic_rms = float(np.sqrt(np.mean((u_pred_g[:, 0] - u_ref_g[:, 0]) ** 2)))
    me0 = np.abs(modal_error(u_pred_g[:, 0], u_ref_g[:, 0], xg, n_modes=6, x0=0.0, length=1.0))
    me25 = np.abs(
        modal_error(u_pred_g[:, t25_idx], u_ref_g[:, t25_idx], xg, n_modes=6, x0=0.0, length=1.0)
    )
    _, t_bins, _ = binned_mean(np.asarray(xt_eval[:, 1]), np.abs(u_pred - u_ref_np), n_bins=5)

    if store is not None and len(store) > 0:
        conds = jnp.asarray(np.stack([s.condition for s in store.snapshots]), dtype=jnp.float32)
        z_tr = np.asarray(
            jax.vmap(lambda c: meta_model.apply(params, c, method=meta_model.encode))(conds),
            dtype=np.float64,
        )
        latent_erank = float(erank(z_tr))
        sv = np.linalg.svd(z_tr - z_tr.mean(axis=0, keepdims=True), compute_uv=False)
        top_sv = sv[:6].tolist()
        mu_z = z_tr.mean(axis=0)
        sigma_z = np.maximum(z_tr.std(axis=0), 0.25)
        ood_mahal = float(np.sqrt(np.mean(((np.asarray(z) - mu_z) / sigma_z) ** 2)))
    else:
        latent_erank = 0.0
        top_sv = []
        ood_mahal = 0.0

    return {
        "latent_erank": latent_erank,
        "top_sv": top_sv,
        "ood_mahalanobis": ood_mahal,
        "rel_l2": rel_l2,
        "heat_lift_rel_l2": heat_lift_rel_l2,
        "ic_rms": ic_rms,
        "pde_rms": pde_rms,
        "modal_err_t0": me0.tolist(),
        "modal_err_t25": me25.tolist(),
        "temporal_err_bins": np.asarray(t_bins, dtype=np.float64).tolist(),
        "residual_top10_share": residual_top10_share,
        "offgrid_residual_ratio": offgrid_residual_ratio,
        "z_norm": float(jnp.linalg.norm(z)),
    }


class ContinualBurgersMetaCallback(Callback):
    """Harvest converged 1-D Burgers PINN solves into a ``MetaReplayStore``."""

    def __init__(
        self,
        meta_model: EquationMetaModel,
        meta_params,
        store: MetaReplayStore,
        condition: Burgers1DCondition,
        *,
        n_sample: int = 256,
        update_steps: int = 300,
        lr: float = 2e-3,
        max_residual: Optional[float] = None,
        lifted: bool = False,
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
        self.lifted = bool(lifted)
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
            log_fo=self.condition.log_nu,
            phys_features=self.condition.phys_features,
            pde_residual=pde_rms,
            tag=self.tag,
        )
        self.ingested = self.store.ingest(snap, max_residual=self.max_residual)
        if not self.ingested:
            return

        self.meta_params, self.meta_opt_state, self.last_metrics = update_burgers_meta_model(
            self.meta_model,
            self.meta_params,
            self.store,
            steps=self.update_steps,
            lr=self.lr,
            lifted=self.lifted,
            opt_state=self.meta_opt_state,
            seed=self.seed,
        )
        if self.auto_save:
            self.store.save()
            self.store.save_params(self.meta_params, self.meta_opt_state)


def solve_burgers_with_meta(
    meta_model: EquationMetaModel,
    meta_params,
    cond: Burgers1DCondition,
    *,
    store: Optional[MetaReplayStore] = None,
    tol: float = 5e-2,
    adapt_method: str = "gn",
    adapt_steps: int = 25,
    n_int: int = 128,
    pinn_epochs: int = 100,
    pinn_lr: float = 5e-3,
    delta_layers: Sequence[int] = (48, 48, 1),
    lifted: bool = False,
    n_modes: int = 16,
    delta_num_freq: int = 2,
    rar_candidates: int = 512,
    update_store: bool = True,
    update_steps: int = 200,
    max_residual: Optional[float] = None,
    tag: str = "",
    seed: int = 0,
) -> MetaSolveResult:
    """Automatic Stage 1 → Stage 2 → Stage 3 (+ optional Stage 4) 1-D Burgers solver."""
    t0 = time.perf_counter()
    dst_np = _ensure_dst_modes(cond, n_modes=n_modes) if lifted else None
    dst_j = jnp.asarray(dst_np, dtype=jnp.float32) if lifted else None
    bl0 = float(cond.bc_left[0])
    br0 = float(cond.bc_right[0])

    # Stage 1: zero-shot prediction check
    z0 = meta_model.apply(
        meta_params, jnp.asarray(cond.condition, dtype=jnp.float32), method=meta_model.encode
    )
    xt_int_base = jax.random.uniform(
        jax.random.PRNGKey(seed), (n_int, 2), minval=0.01, maxval=0.99
    )
    m1 = _eval_burgers_metrics(
        meta_model, meta_params, z0, cond, xt_int_base, 1.0, 20.0, 20.0,
        lifted=lifted, n_modes=n_modes,
    )
    if max(m1["pde_rms"], m1["ic_rms"], m1["bc_rms"]) <= tol:
        if lifted:
            def pred1(xt):
                return predict_burgers_lifted(
                    meta_model, meta_params, xt, z0, dst_j, cond.nu, bc_left=bl0, bc_right=br0
                )
        else:
            def pred1(xt):
                return meta_model.apply(meta_params, xt, z0, method=meta_model.decode)[:, 0]
        return MetaSolveResult(
            stage_used=1,
            predict_fn=pred1,
            z_star=z0,
            metrics=m1,
            meta_params=meta_params,
            ingested=False,
            wall_time_s=time.perf_counter() - t0,
        )

    # Stage 2: fast latent-only adaptation (RAR + OOD guard when lifted=True)
    z_star, m2 = adapt_burgers_latent(
        meta_model,
        meta_params,
        cond,
        method=adapt_method,
        gn_steps=adapt_steps,
        steps=max(adapt_steps, 200),
        n_int=n_int,
        lifted=lifted,
        n_modes=n_modes,
        rar_candidates=rar_candidates if lifted else 0,
        seed=seed,
    )
    if max(m2["pde_rms"], m2["ic_rms"], m2["bc_rms"]) <= tol:
        ingested = False
        new_meta_params = meta_params
        if store is not None and update_store:
            n_pts = store.n_points if store.n_points is not None else 96
            xt_s = jax.random.uniform(jax.random.PRNGKey(seed + 1), (n_pts, 2))
            if lifted:
                u_s = predict_burgers_lifted(
                    meta_model, meta_params, xt_s, z_star, dst_j, cond.nu, bc_left=bl0, bc_right=br0
                )[:, None]
            else:
                u_s = meta_model.apply(meta_params, xt_s, z_star, method=meta_model.decode)
            snap = FlowSnapshot(
                condition=cond.condition,
                coords=np.asarray(xt_s),
                fields=np.asarray(u_s),
                ic_vals=cond.ic_vals,
                bc_left=cond.bc_left,
                bc_right=cond.bc_right,
                log_fo=cond.log_nu,
                phys_features=cond.phys_features,
                pde_residual=m2["pde_rms"],
                tag=tag,
            )
            ingested = store.ingest(snap, max_residual=max_residual)
            if ingested:
                new_meta_params, _, _ = update_burgers_meta_model(
                    meta_model, meta_params, store, steps=update_steps, lifted=lifted, seed=seed
                )
        if lifted:
            def pred2(xt):
                return predict_burgers_lifted(
                    meta_model, meta_params, xt, z_star, dst_j, cond.nu, bc_left=bl0, bc_right=br0
                )
        else:
            def pred2(xt):
                return meta_model.apply(meta_params, xt, z_star, method=meta_model.decode)[:, 0]
        return MetaSolveResult(
            stage_used=2,
            predict_fn=pred2,
            z_star=z_star,
            metrics=m2,
            meta_params=new_meta_params,
            ingested=ingested,
            wall_time_s=time.perf_counter() - t0,
        )

    # Stage 3: escalate to zero-init residual PINN (hard-lifted + Fourier branch if lifted=True)
    if lifted:
        xt_int = _select_rar_points(
            lambda pts: burgers_lifted_residual(
                meta_model, meta_params, pts, z_star, dst_j, cond.nu, bc_left=bl0, bc_right=br0
            ),
            n_int=n_int,
            rar_candidates=rar_candidates,
            seed=seed,
        )
        pde_heat = _burgers_heat_pde_rms(xt_int, dst_j, cond.nu, bc_left=bl0, bc_right=br0)
        pde_s2 = float(
            jnp.sqrt(
                jnp.mean(
                    burgers_lifted_residual(
                        meta_model,
                        meta_params,
                        xt_int,
                        z_star,
                        dst_j,
                        cond.nu,
                        bc_left=bl0,
                        bc_right=br0,
                    )
                    ** 2
                )
            )
        )
        meta_scale = 1.0 if pde_s2 <= pde_heat else 0.0
        stage3_model: nn.Module = LiftedResidualBurgersModel(
            meta_model=meta_model,
            meta_params=meta_params,
            z_star=z_star,
            dst_modes=dst_j,
            nu=float(cond.nu),
            bc_left=bl0,
            bc_right=br0,
            delta_layers=tuple(int(w) for w in delta_layers),
            delta_num_freq=int(delta_num_freq),
            meta_scale=meta_scale,
        )
        pde = BurgersPDE(stage3_model, nu=cond.nu)
        loss = PINNLoss(stage3_model, pde, ic_weight=0.0, bc_weight=0.0)
    else:
        stage3_model = build_warm_started_pinn(meta_model, meta_params, z_star, delta_layers)
        pde = BurgersPDE(stage3_model, nu=cond.nu)
        loss = PINNLoss(stage3_model, pde, ic_weight=20.0, bc_weight=20.0)
        xt_int = xt_int_base

    solver = FBPINNSolver(stage3_model, pde, loss, lr=pinn_lr)
    solver.init(jax.random.PRNGKey(seed + 2))

    callbacks = []
    cb = None
    if store is not None and update_store:
        cb = ContinualBurgersMetaCallback(
            meta_model,
            meta_params,
            store,
            cond,
            n_sample=store.n_points if store.n_points is not None else 96,
            update_steps=update_steps,
            max_residual=max_residual,
            lifted=lifted,
            tag=tag,
            auto_save=False,
            seed=seed,
        )
        callbacks.append(cb)

    x_i = jnp.asarray(cond.x_ic, dtype=jnp.float32)
    u_i = jnp.asarray(cond.ic_vals, dtype=jnp.float32)
    t_b = jnp.asarray(cond.t_bc, dtype=jnp.float32)
    x_b = jnp.concatenate([jnp.zeros_like(t_b), jnp.ones_like(t_b)])
    t_b_all = jnp.concatenate([t_b, t_b])
    u_b = jnp.concatenate([
        jnp.asarray(cond.bc_left, dtype=jnp.float32),
        jnp.asarray(cond.bc_right, dtype=jnp.float32),
    ])

    cfg = TrainingConfig(
        epochs=pinn_epochs,
        lr=pinn_lr,
        batch_r=min(n_int, 256),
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


# ---------------------------------------------------------------------------
# Hamilton–Jacobi Integrated Conservation Potential (shock-regime Burgers)
#   w_t + 0.5 * (w_x)^2 - nu * w_xx = 0,   u = w_x
#   w(x, t) = w0(x) + t * f_theta(x, t; z)   (C^0 continuous across shocks!)
# ---------------------------------------------------------------------------


def burgers_potential_w0(
    x: jnp.ndarray,
    dst_modes: jnp.ndarray,
    bc_left=0.0,
    bc_right=0.0,
) -> jnp.ndarray:
    """Exact antiderivative ``w0(x) = int_0^x u0(s) ds`` from DST modes + linear BCs."""
    ks = jnp.arange(1, dst_modes.shape[0] + 1, dtype=x.dtype)
    w_bc = bc_left * x + 0.5 * (bc_right - bc_left) * (x ** 2)
    w_modes = jnp.sum(
        dst_modes * (1.0 - jnp.cos(jnp.pi * x[..., None] * ks)) / (jnp.pi * ks),
        axis=-1,
    )
    return w_bc + w_modes


def burgers_tropical_logsumexp(
    psi: jnp.ndarray,
    nu,
    tau_min: float = 1e-4,
) -> jnp.ndarray:
    """Exact Tropical / Hopf-Lax soft-min operator over ``M`` smooth branches.

    Returns ``-tau * (logsumexp(-psi / tau) - log(M))`` with ``tau = max(2*nu, tau_min)``.
    Branch intersections produce razor-sharp shocks of physical width ``4*nu/du`` while
    ``r_HJ[w] = sum_m p_m r_HJ[psi_m]`` cancels ``O(1/nu)`` shock cancellation spikes.
    """
    tau = jnp.maximum(2.0 * nu, jnp.asarray(tau_min, dtype=psi.dtype))
    n_branches = float(psi.shape[-1])
    return -tau * (jax.scipy.special.logsumexp(-psi / tau, axis=-1) - jnp.log(n_branches))


def eval_burgers_tropical_branches(
    meta_model: EquationMetaModel,
    params,
    xt: jnp.ndarray,
    z: jnp.ndarray,
    dst_modes: jnp.ndarray,
    bc_left=0.0,
    bc_right=0.0,
) -> jnp.ndarray:
    """Evaluate ``M`` smooth potential branches ``psi_m = (1 - phi) w0 + phi g_m``."""
    w0 = burgers_potential_w0(xt[..., 0], dst_modes, bc_left=bc_left, bc_right=bc_right)
    g = meta_model.apply(params, xt, z, method=meta_model.decode)
    phi = jnp.tanh(5.0 * xt[..., 1:2])
    return (1.0 - phi) * w0[..., None] + phi * g


def _eval_potential_meta(
    meta_model: EquationMetaModel,
    params,
    xt: jnp.ndarray,
    z: jnp.ndarray,
    dst_modes: jnp.ndarray,
    bc_left=0.0,
    bc_right=0.0,
    nu=None,
) -> jnp.ndarray:
    if meta_model.out_dim > 1:
        if nu is None:
            raise ValueError("nu is required when meta_model.out_dim > 1 (Tropical potential)")
        psi = eval_burgers_tropical_branches(
            meta_model, params, xt, z, dst_modes, bc_left=bc_left, bc_right=bc_right
        )
        return burgers_tropical_logsumexp(psi, nu)
    w0 = burgers_potential_w0(xt[..., 0], dst_modes, bc_left=bc_left, bc_right=bc_right)
    corr = meta_model.apply(params, xt, z, method=meta_model.decode)[..., 0]
    return w0 + xt[..., 1] * corr


def predict_burgers_potential(
    meta_model: EquationMetaModel,
    params,
    xt: jnp.ndarray,
    z: jnp.ndarray,
    dst_modes: jnp.ndarray,
    bc_left=0.0,
    bc_right=0.0,
    nu=None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return ``(w, u=w_x, w_t, w_xx)`` for the HJ-potential or Tropical meta-model."""
    def w_single(xy_i):
        return _eval_potential_meta(
            meta_model,
            params,
            xy_i[None, :],
            z,
            dst_modes,
            bc_left=bc_left,
            bc_right=bc_right,
            nu=nu,
        )[0]

    def per_point(xy_i):
        def val_and_grad(pt):
            w_val, vjp_fn = jax.vjp(w_single, pt)
            grad_vec = vjp_fn(jnp.asarray(1.0, dtype=pt.dtype))[0]
            return grad_vec, w_val

        (grad_vec, w_val), (jvp_grad, _) = jax.jvp(
            val_and_grad, (xy_i,), (jnp.array([1.0, 0.0], dtype=xy_i.dtype),)
        )
        return w_val, grad_vec[0], grad_vec[1], jvp_grad[0]

    return jax.vmap(per_point)(xt)


def burgers_hj_residual(
    meta_model: EquationMetaModel,
    params,
    xt: jnp.ndarray,
    z: jnp.ndarray,
    dst_modes: jnp.ndarray,
    nu,
    bc_left=0.0,
    bc_right=0.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Return ``(w_t + 0.5 * u^2 - nu * w_xx, u)`` for the HJ-potential or Tropical field."""
    _, u, wt, wxx = predict_burgers_potential(
        meta_model, params, xt, z, dst_modes, bc_left=bc_left, bc_right=bc_right, nu=nu
    )
    return wt + 0.5 * (u ** 2) - nu * wxx, u


class PotentialResidualBurgersModel(nn.Module):
    """Stage-3 HJ-potential PINN: ``w(xt) = w_meta(xt; z*) + t * delta_psi(xt)``.

    Uses a residual skip MLP with L-LAAF learnable slopes (``clip(s, 0.2, 8.0)``)
    and zero-initialized final layer so epoch 0 matches Stage 2 identically.
    Output is potential ``w``; physical velocity is ``u = dw/dx``.
    """
    meta_model: EquationMetaModel
    meta_params: Any
    z_star: jnp.ndarray
    dst_modes: jnp.ndarray
    bc_left: float = 0.0
    bc_right: float = 0.0
    width: int = 64
    depth: int = 4

    @nn.compact
    def __call__(self, xt: jnp.ndarray) -> jnp.ndarray:
        dst_sg = jax.lax.stop_gradient(jnp.asarray(self.dst_modes, dtype=xt.dtype))
        bl_sg = jax.lax.stop_gradient(jnp.asarray(self.bc_left, dtype=xt.dtype))
        br_sg = jax.lax.stop_gradient(jnp.asarray(self.bc_right, dtype=xt.dtype))
        w_meta = _eval_potential_meta(
            self.meta_model,
            jax.lax.stop_gradient(self.meta_params),
            xt,
            jax.lax.stop_gradient(self.z_star),
            dst_sg,
            bc_left=bl_sg,
            bc_right=br_sg,
        )
        h = nn.tanh(nn.Dense(self.width)(xt))
        for i in range(max(self.depth - 1, 0)):
            s = self.param(f"slope_{i}", nn.initializers.ones, (self.width,))
            dh = nn.tanh(jnp.clip(s, 0.2, 8.0) * nn.Dense(self.width)(h))
            h = h + 0.5 * dh
        delta = nn.Dense(
            1,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )(h)[..., 0]
        return w_meta + xt[..., 1] * delta


class TropicalPotentialResidualModel(nn.Module):
    """Stage-3 Tropical multi-branch PINN refining ``d_psi_m`` inside ``logsumexp``.

    Computes ``w(xt) = -tau * (logsumexp(-(psi_base + phi(t) * d_psi) / tau) - log(M))``
    with zero-initialized ``d_psi`` so epoch 0 matches Stage 2 identically while allowing
    smooth branch perturbations to shift curved moving shock trajectories without smearing.
    """
    meta_model: EquationMetaModel
    meta_params: Any
    z_star: jnp.ndarray
    dst_modes: jnp.ndarray
    nu: float
    bc_left: float = 0.0
    bc_right: float = 0.0
    width: int = 64
    depth: int = 3
    num_freq: int = 2

    @nn.compact
    def __call__(self, xt: jnp.ndarray) -> jnp.ndarray:
        dst_sg = jax.lax.stop_gradient(jnp.asarray(self.dst_modes, dtype=xt.dtype))
        bl_sg = jax.lax.stop_gradient(jnp.asarray(self.bc_left, dtype=xt.dtype))
        br_sg = jax.lax.stop_gradient(jnp.asarray(self.bc_right, dtype=xt.dtype))
        nu_sg = jax.lax.stop_gradient(jnp.asarray(self.nu, dtype=xt.dtype))
        psi_base = eval_burgers_tropical_branches(
            self.meta_model,
            jax.lax.stop_gradient(self.meta_params),
            xt,
            jax.lax.stop_gradient(self.z_star),
            dst_sg,
            bc_left=bl_sg,
            bc_right=br_sg,
        )
        lead = xt.shape[:-1]
        if self.num_freq > 0:
            freqs = jnp.arange(1, self.num_freq + 1, dtype=xt.dtype)
            ang = 2.0 * jnp.pi * xt[..., None] * freqs
            h = jnp.concatenate(
                [xt, jnp.sin(ang).reshape(*lead, -1), jnp.cos(ang).reshape(*lead, -1)], axis=-1
            )
        else:
            h = xt
        h = nn.tanh(nn.Dense(self.width)(h))
        for _ in range(max(self.depth - 1, 0)):
            h = h + 0.5 * nn.tanh(nn.Dense(self.width)(h))
        d_psi = nn.Dense(
            int(self.meta_model.out_dim),
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )(h)
        phi = jnp.tanh(5.0 * xt[..., 1:2])
        return burgers_tropical_logsumexp(psi_base + phi * d_psi, nu_sg)


def _potential_model_derivs(model: nn.Module, params, xt: jnp.ndarray):
    """Return ``(u=w_x, w_t, w_xx)`` for a :class:`PotentialResidualBurgersModel`."""
    def w_single(xy_i):
        return model.apply(params, xy_i[None, :])[0]

    def per_point(xy_i):
        def grad_only(pt):
            return jax.vjp(w_single, pt)[1](jnp.asarray(1.0, dtype=pt.dtype))[0]

        g, jg = jax.jvp(grad_only, (xy_i,), (jnp.array([1.0, 0.0], dtype=xy_i.dtype),))
        return g[0], g[1], jg[0]

    return jax.vmap(per_point)(xt)


def sample_spacetime_boxes(
    key: jax.Array,
    n_boxes: int,
    *,
    x_min: float = 0.005,
    x_max: float = 0.995,
    t_min: float = 0.005,
    t_max: float = 0.995,
    min_dx: float = 0.05,
    min_dt: float = 0.04,
    max_dx: Optional[float] = None,
    max_dt: Optional[float] = None,
) -> jnp.ndarray:
    """Sample random space-time finite-volume boxes ``(n_boxes, 4) = [a, b, t1, t2]``."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    if max_dx is not None:
        dx = jax.random.uniform(k1, (n_boxes,), minval=min_dx, maxval=max_dx)
        a = jax.random.uniform(k2, (n_boxes,), minval=x_min, maxval=x_max - dx)
        b = a + dx
    else:
        xp = jnp.sort(
            jax.random.uniform(k1, (n_boxes, 2), minval=x_min, maxval=x_max - min_dx),
            axis=-1,
        )
        a = xp[:, 0]
        b = jnp.minimum(xp[:, 1] + min_dx, x_max)

    if max_dt is not None:
        dt = jax.random.uniform(k3, (n_boxes,), minval=min_dt, maxval=max_dt)
        t1 = jax.random.uniform(k4, (n_boxes,), minval=t_min, maxval=t_max - dt)
        t2 = t1 + dt
    else:
        tp = jnp.sort(
            jax.random.uniform(k3, (n_boxes, 2), minval=t_min, maxval=t_max - min_dt),
            axis=-1,
        )
        t1 = tp[:, 0]
        t2 = jnp.minimum(tp[:, 1] + min_dt, t_max)

    return jnp.stack([a, b, t1, t2], axis=-1)


def burgers_spacetime_fv_residual(
    w_fn: Callable[[jnp.ndarray], jnp.ndarray],
    derivs_fn: Callable[[jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]],
    boxes: jnp.ndarray,
    nu,
) -> jnp.ndarray:
    """Weak-form space-time finite-volume conservation residual in potential space.

    Enforces exact integral conservation over each box ``[a, b] x [t1, t2]``:

        [(w(b, t2) - w(a, t2)) - (w(b, t1) - w(a, t1))] / (t2 - t1)
          + mean_{t in [t1, t2]} [0.5 u^2 - nu u_x]_a^b = 0

    Corner potential differences evaluate ``w`` with zero derivatives across
    shock interiors while 3-point Gauss-Legendre quadrature integrates fluxes
    along the vertical faces ``x = a`` and ``x = b``.
    """
    a, b, t1, t2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    dt = t2 - t1
    gl_xi = jnp.array(
        [0.5 - np.sqrt(0.15), 0.5, 0.5 + np.sqrt(0.15)], dtype=boxes.dtype
    )
    gl_w = jnp.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0], dtype=boxes.dtype)

    w_bt2 = w_fn(jnp.stack([b, t2], axis=-1))
    w_at2 = w_fn(jnp.stack([a, t2], axis=-1))
    w_bt1 = w_fn(jnp.stack([b, t1], axis=-1))
    w_at1 = w_fn(jnp.stack([a, t1], axis=-1))
    d_mass = (w_bt2 - w_at2) - (w_bt1 - w_at1)

    t_q = t1[:, None] + dt[:, None] * gl_xi[None, :]
    xa_q = jnp.broadcast_to(a[:, None], t_q.shape)
    xb_q = jnp.broadcast_to(b[:, None], t_q.shape)
    xt_a = jnp.stack([xa_q, t_q], axis=-1).reshape(-1, 2)
    xt_b = jnp.stack([xb_q, t_q], axis=-1).reshape(-1, 2)

    ua, _, wxxa = derivs_fn(xt_a)
    ub, _, wxxb = derivs_fn(xt_b)
    fa = (0.5 * (ua ** 2) - nu * wxxa).reshape(-1, 3)
    fb = (0.5 * (ub ** 2) - nu * wxxb).reshape(-1, 3)
    flux_diff = jnp.sum(gl_w[None, :] * (fb - fa), axis=-1)
    return d_mass / dt + flux_diff


def burgers_potential_fv_residual(
    meta_model: EquationMetaModel,
    params,
    boxes: jnp.ndarray,
    z: jnp.ndarray,
    dst_modes: jnp.ndarray,
    nu,
    bc_left=0.0,
    bc_right=0.0,
) -> jnp.ndarray:
    """Space-time FV conservation residual for an HJ-potential or Tropical meta-model."""
    def _w(xt):
        return _eval_potential_meta(
            meta_model, params, xt, z, dst_modes, bc_left=bc_left, bc_right=bc_right, nu=nu
        )

    def _derivs(xt):
        _, u, wt, wxx = predict_burgers_potential(
            meta_model, params, xt, z, dst_modes, bc_left=bc_left, bc_right=bc_right, nu=nu
        )
        return u, wt, wxx

    return burgers_spacetime_fv_residual(_w, _derivs, boxes, nu)


def select_next_burgers_flow(
    meta_model: EquationMetaModel,
    params,
    store: Optional[MetaReplayStore],
    candidates: Sequence[Burgers1DCondition],
    *,
    mode: str = "potential",
    n_int: int = 128,
    n_modes: int = 16,
    w_res: float = 1.0,
    w_ood: float = 0.5,
    w_div: float = 0.3,
    seed: int = 0,
) -> list:
    """Rank candidate Burgers flows for active continual flywheel acquisition.

    Purely self-supervised (requires no ground-truth reference solutions): scores
    each candidate using zero-shot physics residual, latent OOD Mahalanobis
    distance, and effective-rank (``erank``) diversity gain against ``store``.
    """
    if not candidates:
        return []
    m_key = mode.lower()
    if m_key not in ("potential", "lifted", "raw"):
        raise ValueError(f"Unknown mode '{mode}'; expected 'potential', 'lifted', or 'raw'")

    has_store = store is not None and len(store) > 0
    if has_store:
        conds_tr = jnp.asarray(
            np.stack([s.condition for s in store.snapshots]), dtype=jnp.float32
        )
        z_tr = np.asarray(
            jax.vmap(lambda c: meta_model.apply(params, c, method=meta_model.encode))(
                conds_tr
            ),
            dtype=np.float64,
        )
        base_erank = float(erank(z_tr)) if len(store) >= 2 else 0.0
        mu_z = z_tr.mean(axis=0)
        sigma_z = np.maximum(z_tr.std(axis=0), 0.25)
    else:
        z_tr = None
        base_erank = 0.0
        mu_z = None
        sigma_z = None

    xt_int = jax.random.uniform(
        jax.random.PRNGKey(seed), (int(n_int), 2), minval=0.005, maxval=0.995
    )

    records = []
    for i, cond in enumerate(candidates):
        z_c = meta_model.apply(
            params, jnp.asarray(cond.condition, dtype=jnp.float32), method=meta_model.encode
        )
        z_np = np.asarray(z_c, dtype=np.float64)
        bl0 = float(cond.bc_left[0])
        br0 = float(cond.bc_right[0])
        if m_key == "potential":
            dst = jnp.asarray(_ensure_dst_modes(cond, n_modes=n_modes), dtype=jnp.float32)
            res = burgers_hj_residual(
                meta_model, params, xt_int, z_c, dst, cond.nu, bc_left=bl0, bc_right=br0
            )[0]
        elif m_key == "lifted":
            dst = jnp.asarray(_ensure_dst_modes(cond, n_modes=n_modes), dtype=jnp.float32)
            res = burgers_lifted_residual(
                meta_model, params, xt_int, z_c, dst, cond.nu, bc_left=bl0, bc_right=br0
            )
        else:
            res = burgers_residual(meta_model, params, xt_int, z_c, cond.nu)

        res_rms = float(jnp.sqrt(jnp.mean(res ** 2)))
        if not np.isfinite(res_rms):
            res_rms = 1e6

        if has_store and mu_z is not None and sigma_z is not None:
            ood_m = float(np.sqrt(np.mean(((z_np - mu_z) / sigma_z) ** 2)))
            erank_gain = (
                float(erank(np.vstack([z_tr, z_np])) - base_erank)
                if (z_tr is not None and z_tr.shape[0] >= 2)
                else 0.0
            )
        else:
            ood_m = 0.0
            erank_gain = 0.0

        records.append({
            "index": int(i),
            "res_rms": res_rms,
            "ood_mahalanobis": ood_m,
            "erank_gain": erank_gain,
            "z_norm": float(np.linalg.norm(z_np)),
        })

    res_arr = np.asarray([r["res_rms"] for r in records], dtype=np.float64)
    ood_arr = np.asarray([r["ood_mahalanobis"] for r in records], dtype=np.float64)
    gain_arr = np.maximum(
        np.asarray([r["erank_gain"] for r in records], dtype=np.float64), 0.0
    )

    res_scale = float(np.median(res_arr)) + 1e-6
    ood_scale = float(np.median(ood_arr)) + 1e-6
    gain_scale = max(float(np.max(gain_arr)), 1e-6)

    for i, r in enumerate(records):
        r["score"] = float(
            w_res * (res_arr[i] / res_scale)
            + w_ood * (ood_arr[i] / ood_scale)
            + w_div * (gain_arr[i] / gain_scale)
        )

    records.sort(key=lambda d: d["score"], reverse=True)
    return records


def update_burgers_potential_meta_model(
    meta_model: EquationMetaModel,
    params,
    store: MetaReplayStore,
    *,
    steps: int = 600,
    lr: float = 3e-3,
    n_pde: int = 64,
    batch_runs: Optional[int] = None,
    w_data: float = 25.0,
    w_pde: float = 1.0,
    w_bc: float = 10.0,
    w_fv: float = 0.0,
    n_fv_boxes: int = 32,
    w_geodesic: float = 0.4,
    w_geo_z: float = 0.1,
    w_phys: float = 1.0,
    w_decorr: float = 0.05,
    w_distill: float = 0.0,
    w_z_reg: float = 1e-4,
    n_modes: int = 16,
    opt_state=None,
    seed: int = 0,
):
    """Train ``EquationMetaModel`` in HJ conservation-potential space across decades of ``nu``."""
    if len(store) == 0:
        raise ValueError("Cannot update potential Burgers meta-model from an empty MetaReplayStore")

    conds = jnp.asarray(np.stack([s.condition for s in store.snapshots]), dtype=jnp.float32)
    coords = jnp.asarray(np.stack([s.coords for s in store.snapshots]), dtype=jnp.float32)
    u_fields = jnp.asarray(np.stack([s.fields[:, 0] for s in store.snapshots]), dtype=jnp.float32)
    bc_left = jnp.asarray(np.stack([s.bc_left for s in store.snapshots]), dtype=jnp.float32)
    bc_right = jnp.asarray(np.stack([s.bc_right for s in store.snapshots]), dtype=jnp.float32)
    log_nus = jnp.asarray([s.log_fo for s in store.snapshots], dtype=jnp.float32)
    nus = jnp.exp(log_nus)
    phys_feats = jnp.asarray(
        np.stack([s.phys_features for s in store.snapshots]), dtype=jnp.float32
    )

    dst_list = []
    for s in store.snapshots:
        x_ic = np.linspace(0.0, 1.0, len(s.ic_vals), dtype=np.float32)
        dst_s, _ = compute_burgers_flow_features(
            float(np.exp(s.log_fo)),
            s.ic_vals,
            x_ic,
            bc_l0=float(s.bc_left[0]),
            bc_r0=float(s.bc_right[0]),
            n_modes=n_modes,
        )
        dst_list.append(dst_s)
    dst_all = jnp.asarray(np.stack(dst_list), dtype=jnp.float32)
    bl0_all = bc_left[:, 0]
    br0_all = bc_right[:, 0]

    n_runs = conds.shape[0]
    eff_batch = n_runs if (batch_runs is None or batch_runs >= n_runs) else max(2, int(batch_runs))
    n_phys = min(phys_feats.shape[1], meta_model.latent_dim)
    _, xt_bcl, xt_bcr = _anchor_coords(len(store.snapshots[0].ic_vals), bc_left.shape[1])

    is_tropical = meta_model.out_dim > 1

    def _pred_u(p, xt_s, z_s, dst_s, nu_s, bl0_s, br0_s):
        return predict_burgers_potential(
            meta_model, p, xt_s, z_s, dst_s, bc_left=bl0_s, bc_right=br0_s, nu=nu_s
        )[1]

    use_distill = (w_distill > 0.0) and (n_runs >= 2)
    if use_distill:
        old_zs = jax.vmap(lambda c: meta_model.apply(params, c, method=meta_model.encode))(conds)
        old_preds = jax.lax.stop_gradient(
            jax.vmap(_pred_u, in_axes=(None, 0, 0, 0, 0, 0, 0))(
                params, coords, old_zs, dst_all, nus, bl0_all, br0_all
            )
        )
    else:
        old_preds = u_fields

    opt = (
        optax.chain(optax.clip_by_global_norm(2.0), optax.adam(lr))
        if is_tropical
        else optax.adam(lr)
    )
    if opt_state is None:
        opt_state = opt.init(params)

    def loss_fn(p, rng):
        k_sub, k_pde, k_fv, k_i, k_j, k_lam, k_geo = jax.random.split(rng, 7)
        if eff_batch < n_runs:
            replay_idx = jax.random.choice(
                k_sub, n_runs - 1, shape=(eff_batch - 1,), replace=False
            )
            idx = jnp.concatenate([jnp.array([n_runs - 1]), replay_idx])
        else:
            idx = jnp.arange(n_runs)

        c_b = conds[idx]
        xy_b = coords[idx]
        u_b = u_fields[idx]
        bcl_b = bc_left[idx]
        bcr_b = bc_right[idx]
        lnu_b = log_nus[idx]
        nu_b = nus[idx]
        pf_b = phys_feats[idx]
        dst_b = dst_all[idx]
        bl0_b = bl0_all[idx]
        br0_b = br0_all[idx]

        zs = jax.vmap(lambda c: meta_model.apply(p, c, method=meta_model.encode))(c_b)
        u_pred = jax.vmap(_pred_u, in_axes=(None, 0, 0, 0, 0, 0, 0))(
            p, xy_b, zs, dst_b, nu_b, bl0_b, br0_b
        )
        l_data = jnp.mean((u_pred - u_b) ** 2)

        xt_pde = jax.random.uniform(k_pde, (eff_batch, n_pde, 2), minval=0.005, maxval=0.995)
        res_hj, _ = jax.vmap(burgers_hj_residual, in_axes=(None, None, 0, 0, 0, 0, 0, 0))(
            meta_model, p, xt_pde, zs, dst_b, nu_b, bl0_b, br0_b
        )
        l_pde = jnp.mean(res_hj ** 2)

        if w_fv > 0.0:
            box_keys = jax.random.split(k_fv, eff_batch)
            boxes_b = jax.vmap(lambda kb: sample_spacetime_boxes(kb, int(n_fv_boxes)))(box_keys)
            res_fv = jax.vmap(
                burgers_potential_fv_residual,
                in_axes=(None, None, 0, 0, 0, 0, 0, 0),
            )(meta_model, p, boxes_b, zs, dst_b, nu_b, bl0_b, br0_b)
            l_fv = jnp.mean(res_fv ** 2)
        else:
            l_fv = jnp.asarray(0.0, dtype=jnp.float32)

        ul = jax.vmap(_pred_u, in_axes=(None, None, 0, 0, 0, 0, 0))(
            p, xt_bcl, zs, dst_b, nu_b, bl0_b, br0_b
        )
        ur = jax.vmap(_pred_u, in_axes=(None, None, 0, 0, 0, 0, 0))(
            p, xt_bcr, zs, dst_b, nu_b, bl0_b, br0_b
        )
        l_bc = 0.5 * (jnp.mean((ul - bcl_b) ** 2) + jnp.mean((ur - bcr_b) ** 2))

        if eff_batch >= 2 and w_geodesic > 0.0:
            idx_i = jax.random.randint(k_i, (eff_batch,), 0, eff_batch)
            offset = jax.random.randint(k_j, (eff_batch,), 1, eff_batch)
            idx_j = (idx_i + offset) % eff_batch
            lam = jax.random.uniform(k_lam, (eff_batch,), minval=0.2, maxval=0.8)

            c_mix = lam[:, None] * c_b[idx_i] + (1.0 - lam[:, None]) * c_b[idx_j]
            z_lin = lam[:, None] * zs[idx_i] + (1.0 - lam[:, None]) * zs[idx_j]
            z_mix = jax.vmap(lambda c: meta_model.apply(p, c, method=meta_model.encode))(c_mix)

            nu_mix = jnp.exp(lam * lnu_b[idx_i] + (1.0 - lam) * lnu_b[idx_j])
            dst_mix = lam[:, None] * dst_b[idx_i] + (1.0 - lam[:, None]) * dst_b[idx_j]
            bl0_mix = lam * bl0_b[idx_i] + (1.0 - lam) * bl0_b[idx_j]
            br0_mix = lam * br0_b[idx_i] + (1.0 - lam) * br0_b[idx_j]
            xt_geo = jax.random.uniform(k_geo, (eff_batch, n_pde, 2), minval=0.005, maxval=0.995)
            res_mix, _ = jax.vmap(burgers_hj_residual, in_axes=(None, None, 0, 0, 0, 0, 0, 0))(
                meta_model, p, xt_geo, z_mix, dst_mix, nu_mix, bl0_mix, br0_mix
            )
            l_geo = jnp.mean(res_mix ** 2) + w_geo_z * jnp.mean((z_mix - z_lin) ** 2)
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
            l_distill = jnp.sum(is_old * (u_pred - old_preds[idx]) ** 2) / (
                jnp.sum(is_old) * u_pred.shape[1] + 1e-8
            )
        else:
            l_distill = jnp.asarray(0.0, dtype=jnp.float32)

        total = (
            w_data * l_data
            + w_pde * l_pde
            + w_fv * l_fv
            + w_bc * l_bc
            + w_geodesic * l_geo
            + w_phys * l_phys
            + w_decorr * l_decorr
            + w_distill * l_distill
            + w_z_reg * l_zreg
        )
        return total, (l_data, l_bc, l_pde, l_fv, l_geo, l_phys, l_decorr, l_distill)

    def scan_body(carry, rng):
        p, s = carry
        (val, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, rng)
        upd, s_new = opt.update(g, s, p)
        return (optax.apply_updates(p, upd), s_new), (val, aux)

    keys = jax.random.split(jax.random.PRNGKey(seed), steps)
    (new_params, new_opt_state), (vals, auxs) = jax.jit(
        lambda p0, s0, ks: jax.lax.scan(scan_body, (p0, s0), ks)
    )(params, opt_state, keys)

    l_data, l_bc, l_pde, l_fv, l_geo, l_phys, l_decorr, l_distill = auxs
    metrics = {
        "loss": float(vals[-1]),
        "u_rms": float(jnp.sqrt(l_data[-1])),
        "bc_rms": float(jnp.sqrt(l_bc[-1])),
        "hj_rms": float(jnp.sqrt(l_pde[-1])),
        "fv_rms": float(jnp.sqrt(l_fv[-1])),
        "geodesic_rms": float(jnp.sqrt(l_geo[-1])),
        "phys_rms": float(jnp.sqrt(l_phys[-1])),
        "decorr": float(l_decorr[-1]),
        "distill_rms": float(jnp.sqrt(l_distill[-1])),
    }
    return new_params, new_opt_state, metrics


def _eval_potential_metrics(
    meta_model: EquationMetaModel,
    params,
    z: jnp.ndarray,
    cond: Burgers1DCondition,
    xt_int: jnp.ndarray,
    w_pde: float,
    w_bc: float,
    *,
    w_fv: float = 0.0,
    boxes: Optional[jnp.ndarray] = None,
    n_modes: int = 16,
) -> dict:
    _, xt_bcl, xt_bcr = _anchor_coords(len(cond.ic_vals), len(cond.bc_left))
    bcl = jnp.asarray(cond.bc_left, dtype=jnp.float32)
    bcr = jnp.asarray(cond.bc_right, dtype=jnp.float32)
    dst = jnp.asarray(_ensure_dst_modes(cond, n_modes=n_modes), dtype=jnp.float32)
    bl0 = jnp.asarray(float(cond.bc_left[0]), dtype=jnp.float32)
    br0 = jnp.asarray(float(cond.bc_right[0]), dtype=jnp.float32)
    nu = jnp.asarray(cond.nu, dtype=jnp.float32)

    res_hj, _ = burgers_hj_residual(
        meta_model, params, xt_int, z, dst, nu, bc_left=bl0, bc_right=br0
    )
    ul = predict_burgers_potential(
        meta_model, params, xt_bcl, z, dst, bc_left=bl0, bc_right=br0, nu=nu
    )[1]
    ur = predict_burgers_potential(
        meta_model, params, xt_bcr, z, dst, bc_left=bl0, bc_right=br0, nu=nu
    )[1]
    l_hj = jnp.mean(res_hj ** 2)
    l_bc = 0.5 * (jnp.mean((ul - bcl) ** 2) + jnp.mean((ur - bcr) ** 2))
    if boxes is not None:
        r_fv = burgers_potential_fv_residual(
            meta_model, params, boxes, z, dst, nu, bc_left=bl0, bc_right=br0
        )
        l_fv = jnp.mean(r_fv ** 2)
    else:
        l_fv = jnp.asarray(0.0, dtype=jnp.float32)
    return {
        "total_loss": float(w_pde * l_hj + w_bc * l_bc + w_fv * l_fv),
        "hj_rms": float(jnp.sqrt(l_hj)),
        "pde_rms": float(jnp.sqrt(l_hj)),
        "fv_rms": float(jnp.sqrt(l_fv)),
        "ic_rms": 0.0,
        "bc_rms": float(jnp.sqrt(l_bc)),
    }


def adapt_burgers_potential_latent(
    meta_model: EquationMetaModel,
    params,
    cond: Burgers1DCondition,
    *,
    method: str = "gn",
    gn_steps: int = 25,
    damping: float = 1e-2,
    steps: int = 200,
    lr: float = 2e-2,
    n_int: int = 256,
    w_pde: float = 1.0,
    w_bc: float = 10.0,
    w_fv: float = 0.0,
    n_fv_boxes: int = 48,
    w_oleinik: float = 0.01,
    w_z: float = 5e-3,
    n_modes: int = 16,
    rar_candidates: int = 512,
    seed: int = 0,
) -> Tuple[jnp.ndarray, dict]:
    """Stage 2 in HJ-potential space: anchored LM-GN/Adam + Oleinik + optional FV + RAR."""
    params_frozen = jax.lax.stop_gradient(params)
    z0 = meta_model.apply(
        params_frozen, jnp.asarray(cond.condition, dtype=jnp.float32), method=meta_model.encode
    )
    _, xt_bcl, xt_bcr = _anchor_coords(len(cond.ic_vals), len(cond.bc_left))
    bcl = jnp.asarray(cond.bc_left, dtype=jnp.float32)
    bcr = jnp.asarray(cond.bc_right, dtype=jnp.float32)
    dst = jnp.asarray(_ensure_dst_modes(cond, n_modes=n_modes), dtype=jnp.float32)
    bl0 = jnp.asarray(float(cond.bc_left[0]), dtype=jnp.float32)
    br0 = jnp.asarray(float(cond.bc_right[0]), dtype=jnp.float32)
    nu = jnp.asarray(cond.nu, dtype=jnp.float32)

    if rar_candidates > n_int:
        xt_int = _select_rar_points(
            lambda pts: burgers_hj_residual(
                meta_model, params_frozen, pts, z0, dst, nu, bc_left=bl0, bc_right=br0
            )[0],
            n_int=n_int,
            rar_candidates=rar_candidates,
            seed=seed,
        )
    else:
        xt_int = jax.random.uniform(
            jax.random.PRNGKey(seed), (n_int, 2), minval=0.005, maxval=0.995
        )
    boxes = (
        sample_spacetime_boxes(jax.random.PRNGKey(seed + 17), int(n_fv_boxes))
        if w_fv > 0.0
        else None
    )
    t_int = xt_int[:, 1]
    oleinik_cap = 2.0 / (t_int + 0.1)

    mode = method.lower()
    if mode == "gn":
        s_pde = float(np.sqrt(w_pde / max(n_int, 1)))
        s_bc = float(np.sqrt(0.5 * w_bc / max(len(cond.bc_left), 1)))
        s_fv = float(np.sqrt(w_fv / max(int(n_fv_boxes), 1))) if w_fv > 0.0 else 0.0
        s_ol = float(np.sqrt(w_oleinik / max(n_int, 1))) if w_oleinik > 0.0 else 0.0
        s_z = float(np.sqrt(w_z / max(int(z0.shape[0]), 1))) if w_z > 0.0 else 0.0

        def residual_vec(z):
            _, u_i, wt_i, wxx_i = predict_burgers_potential(
                meta_model, params_frozen, xt_int, z, dst, bc_left=bl0, bc_right=br0, nu=nu
            )
            r_hj = wt_i + 0.5 * (u_i ** 2) - nu * wxx_i
            ul = predict_burgers_potential(
                meta_model, params_frozen, xt_bcl, z, dst, bc_left=bl0, bc_right=br0, nu=nu
            )[1]
            ur = predict_burgers_potential(
                meta_model, params_frozen, xt_bcr, z, dst, bc_left=bl0, bc_right=br0, nu=nu
            )[1]
            parts = [s_pde * r_hj, s_bc * (ul - bcl), s_bc * (ur - bcr)]
            if w_fv > 0.0 and boxes is not None:
                r_fv = burgers_potential_fv_residual(
                    meta_model, params_frozen, boxes, z, dst, nu, bc_left=bl0, bc_right=br0
                )
                parts.append(s_fv * r_fv)
            if w_oleinik > 0.0:
                parts.append(s_ol * jnp.maximum(wxx_i - oleinik_cap, 0.0))
            if w_z > 0.0:
                parts.append(s_z * (z - z0))
            return jnp.concatenate(parts)

        z_cand = _lm_gn_adapt(residual_vec, z0, gn_steps=gn_steps, damping=damping)
    elif mode == "adam":
        opt = optax.adam(lr)
        opt_state = opt.init(z0)

        def loss_fn(z):
            _, u_i, wt_i, wxx_i = predict_burgers_potential(
                meta_model, params_frozen, xt_int, z, dst, bc_left=bl0, bc_right=br0, nu=nu
            )
            r_hj = wt_i + 0.5 * (u_i ** 2) - nu * wxx_i
            ul = predict_burgers_potential(
                meta_model, params_frozen, xt_bcl, z, dst, bc_left=bl0, bc_right=br0, nu=nu
            )[1]
            ur = predict_burgers_potential(
                meta_model, params_frozen, xt_bcr, z, dst, bc_left=bl0, bc_right=br0, nu=nu
            )[1]
            total = (
                w_pde * jnp.mean(r_hj ** 2)
                + 0.5 * w_bc * (jnp.mean((ul - bcl) ** 2) + jnp.mean((ur - bcr) ** 2))
            )
            if w_fv > 0.0 and boxes is not None:
                r_fv = burgers_potential_fv_residual(
                    meta_model, params_frozen, boxes, z, dst, nu, bc_left=bl0, bc_right=br0
                )
                total = total + w_fv * jnp.mean(r_fv ** 2)
            if w_oleinik > 0.0:
                total = total + w_oleinik * jnp.mean(jnp.maximum(wxx_i - oleinik_cap, 0.0) ** 2)
            if w_z > 0.0:
                total = total + w_z * jnp.mean((z - z0) ** 2)
            return total

        def scan_body(carry, _):
            z, s = carry
            val, g = jax.value_and_grad(loss_fn)(z)
            upd, s_new = opt.update(g, s, z)
            return (optax.apply_updates(z, upd), s_new), val

        (z_cand, _), _ = jax.jit(
            lambda zi, si: jax.lax.scan(scan_body, (zi, si), None, length=steps)
        )(z0, opt_state)
    else:
        raise ValueError(
            f"Unknown adapt_burgers_potential_latent method '{method}'; expected 'gn' or 'adam'"
        )

    m_cand = _eval_potential_metrics(
        meta_model, params_frozen, z_cand, cond, xt_int, w_pde, w_bc,
        w_fv=w_fv, boxes=boxes, n_modes=n_modes,
    )
    m0 = _eval_potential_metrics(
        meta_model, params_frozen, z0, cond, xt_int, w_pde, w_bc,
        w_fv=w_fv, boxes=boxes, n_modes=n_modes,
    )
    obj_cand = m_cand["hj_rms"] ** 2 + w_fv * (m_cand["fv_rms"] ** 2)
    obj_0 = m0["hj_rms"] ** 2 + w_fv * (m0["fv_rms"] ** 2)
    if not np.isfinite(m_cand["hj_rms"]) or not np.isfinite(obj_cand) or obj_cand > obj_0:
        return z0, m0
    return z_cand, m_cand


def solve_burgers_potential_with_meta(
    meta_model: EquationMetaModel,
    meta_params,
    cond: Burgers1DCondition,
    *,
    store: Optional[MetaReplayStore] = None,
    tol: float = 5e-2,
    adapt_method: str = "gn",
    adapt_steps: int = 25,
    n_int: int = 512,
    stage3_steps: int = 800,
    stage3_lr: float = 3e-3,
    delta_width: int = 64,
    delta_depth: int = 4,
    causal_eps: float = 0.5,
    w_bc: float = 10.0,
    w_fv: float = 0.0,
    n_fv_boxes: int = 48,
    w_oleinik: float = 0.0,
    rar_candidates: int = 0,
    n_modes: int = 16,
    seed: int = 0,
) -> MetaSolveResult:
    """Automatic Stage 1 → 2 → 3 solver in HJ conservation-potential space.

    Returns a :class:`MetaSolveResult` whose ``predict_fn(xt)`` yields the
    physical velocity ``u = dw/dx``.
    """
    t0 = time.perf_counter()
    dst_np = _ensure_dst_modes(cond, n_modes=n_modes)
    dst_j = jnp.asarray(dst_np, dtype=jnp.float32)
    bl0 = float(cond.bc_left[0])
    br0 = float(cond.bc_right[0])
    nu = float(cond.nu)

    z0 = meta_model.apply(
        meta_params, jnp.asarray(cond.condition, dtype=jnp.float32), method=meta_model.encode
    )
    xt_int_base = jax.random.uniform(
        jax.random.PRNGKey(seed), (n_int, 2), minval=0.002, maxval=0.998
    )
    boxes_eval = (
        sample_spacetime_boxes(jax.random.PRNGKey(seed + 17), int(n_fv_boxes))
        if w_fv > 0.0
        else None
    )
    m1 = _eval_potential_metrics(
        meta_model, meta_params, z0, cond, xt_int_base, 1.0, w_bc,
        w_fv=w_fv, boxes=boxes_eval, n_modes=n_modes,
    )
    if max(m1["hj_rms"], m1["bc_rms"], m1["fv_rms"]) <= tol:
        return MetaSolveResult(
            stage_used=1,
            predict_fn=lambda xt: predict_burgers_potential(
                meta_model, meta_params, xt, z0, dst_j, bc_left=bl0, bc_right=br0, nu=nu
            )[1],
            z_star=z0,
            metrics=m1,
            meta_params=meta_params,
            ingested=False,
            wall_time_s=time.perf_counter() - t0,
        )

    z_star, m2 = adapt_burgers_potential_latent(
        meta_model,
        meta_params,
        cond,
        method=adapt_method,
        gn_steps=adapt_steps,
        steps=max(adapt_steps, 200),
        n_int=min(n_int, 256),
        w_bc=w_bc,
        w_fv=w_fv,
        n_fv_boxes=n_fv_boxes,
        w_oleinik=w_oleinik,
        n_modes=n_modes,
        rar_candidates=min(rar_candidates, 1024),
        seed=seed,
    )
    if max(m2["hj_rms"], m2["bc_rms"], m2["fv_rms"]) <= tol:
        return MetaSolveResult(
            stage_used=2,
            predict_fn=lambda xt: predict_burgers_potential(
                meta_model, meta_params, xt, z_star, dst_j, bc_left=bl0, bc_right=br0, nu=nu
            )[1],
            z_star=z_star,
            metrics=m2,
            meta_params=meta_params,
            ingested=False,
            wall_time_s=time.perf_counter() - t0,
        )

    # Stage 3: Tropical branch-refinement or L-LAAF residual potential model
    if meta_model.out_dim > 1:
        stage3_model: nn.Module = TropicalPotentialResidualModel(
            meta_model=meta_model,
            meta_params=meta_params,
            z_star=z_star,
            dst_modes=dst_j,
            nu=nu,
            bc_left=bl0,
            bc_right=br0,
            width=int(delta_width),
            depth=min(int(delta_depth), 3),
        )
    else:
        stage3_model = PotentialResidualBurgersModel(
            meta_model=meta_model,
            meta_params=meta_params,
            z_star=z_star,
            dst_modes=dst_j,
            bc_left=bl0,
            bc_right=br0,
            width=int(delta_width),
            depth=int(delta_depth),
        )
    p3 = stage3_model.init(jax.random.PRNGKey(seed + 2), jnp.zeros((4, 2)))

    # Optional shock-focused RAR pool (defaults to uniform interior sampling: HJ residual is O(1))
    use_rar = int(rar_candidates) > int(n_int)
    if use_rar:
        xt_cand = jax.random.uniform(
            jax.random.PRNGKey(seed + 3), (int(rar_candidates), 2), minval=0.001, maxval=0.999
        )
        u_c, wt_c, wxx_c = jax.jit(lambda p: _potential_model_derivs(stage3_model, p, xt_cand))(p3)
        score = jnp.abs(wt_c + 0.5 * (u_c ** 2) - nu * wxx_c) + 0.05 * jnp.abs(wxx_c)
        n_pool = min(max(int(n_int), 256), int(rar_candidates))
        xt_rar = xt_cand[jnp.argsort(score)[-n_pool:]]

    _, xt_bcl, xt_bcr = _anchor_coords(len(cond.ic_vals), len(cond.bc_left))
    bcl = jnp.asarray(cond.bc_left, dtype=jnp.float32)
    bcr = jnp.asarray(cond.bc_right, dtype=jnp.float32)
    n_bins = 8
    edges = jnp.linspace(0.0, 1.0, n_bins + 1)

    sched = optax.cosine_decay_schedule(stage3_lr, int(stage3_steps), alpha=0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))

    def loss_fn(p, inp):
        xt_b, boxes_b = inp
        u_i, wt_i, wxx_i = _potential_model_derivs(stage3_model, p, xt_b)
        res = wt_i + 0.5 * (u_i ** 2) - nu * wxx_i
        r2 = res ** 2
        if causal_eps > 0.0:
            t_b = xt_b[:, 1]
            bin_losses = []
            for k in range(n_bins):
                mask = ((t_b >= edges[k]) & (t_b < edges[k + 1])).astype(jnp.float32)
                bin_losses.append(jnp.sum(r2 * mask) / (jnp.sum(mask) + 1e-6))
            bl = jnp.stack(bin_losses)
            cum = jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(bl[:-1])])
            w_c = jax.lax.stop_gradient(jnp.exp(-causal_eps * cum))
            l_pde = jnp.mean(w_c * bl)
        else:
            l_pde = jnp.mean(r2)

        if w_fv > 0.0:
            r_fv = burgers_spacetime_fv_residual(
                lambda pts: stage3_model.apply(p, pts),
                lambda pts: _potential_model_derivs(stage3_model, p, pts),
                boxes_b,
                nu,
            )
            l_fv = jnp.mean(r_fv ** 2)
        else:
            l_fv = jnp.asarray(0.0, dtype=jnp.float32)

        ul, _, _ = _potential_model_derivs(stage3_model, p, xt_bcl)
        ur, _, _ = _potential_model_derivs(stage3_model, p, xt_bcr)
        l_bc = 0.5 * (jnp.mean((ul - bcl) ** 2) + jnp.mean((ur - bcr) ** 2))
        l_ol = jnp.mean(jnp.maximum(wxx_i - 2.0 / (xt_b[:, 1] + 0.1), 0.0) ** 2)
        total = l_pde + w_bc * l_bc + w_fv * l_fv + w_oleinik * l_ol
        return total, (l_pde, l_bc, jnp.sqrt(jnp.mean(r2)), jnp.sqrt(l_fv))

    keys = jax.random.split(jax.random.PRNGKey(seed + 4), int(stage3_steps))

    def make_batch(k):
        k1, k2, k3 = jax.random.split(k, 3)
        if use_rar:
            idx = jax.random.randint(k1, (128,), 0, n_pool)
            uni = jax.random.uniform(k2, (128, 2), minval=0.001, maxval=0.999)
            xt_b = jnp.concatenate([xt_rar[idx], uni], axis=0)
        else:
            xt_b = jax.random.uniform(k1, (256, 2), minval=0.001, maxval=0.999)
        boxes_b = sample_spacetime_boxes(k3, int(n_fv_boxes) if w_fv > 0.0 else 1)
        return xt_b, boxes_b

    batches = jax.vmap(make_batch)(keys)

    @jax.jit
    def run_scan(p0, s0, inps):
        def body(carry, inp):
            p, s = carry
            (val, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, inp)
            upd, sn = opt.update(g, s, p)
            return (optax.apply_updates(p, upd), sn), (val, aux)

        return jax.lax.scan(body, (p0, s0), inps)

    (p3_f, _), (vals, (_, _, _, _)) = run_scan(p3, opt.init(p3), batches)
    # Evaluate Stage 2 and Stage 3 on the exact same fixed collocation set
    u3_ev, wt3_ev, wxx3_ev = _potential_model_derivs(stage3_model, p3_f, xt_int_base)
    res3_ev = wt3_ev + 0.5 * (u3_ev ** 2) - nu * wxx3_ev
    l_hj3 = jnp.mean(res3_ev ** 2)
    ul3_ev, _, _ = _potential_model_derivs(stage3_model, p3_f, xt_bcl)
    ur3_ev, _, _ = _potential_model_derivs(stage3_model, p3_f, xt_bcr)
    l_bc3 = 0.5 * (jnp.mean((ul3_ev - bcl) ** 2) + jnp.mean((ur3_ev - bcr) ** 2))
    if w_fv > 0.0 and boxes_eval is not None:
        r_fv3_ev = burgers_spacetime_fv_residual(
            lambda pts: stage3_model.apply(p3_f, pts),
            lambda pts: _potential_model_derivs(stage3_model, p3_f, pts),
            boxes_eval,
            nu,
        )
        l_fv3 = jnp.mean(r_fv3_ev ** 2)
    else:
        l_fv3 = jnp.asarray(0.0, dtype=jnp.float32)

    m3 = {
        "total_loss": float(l_hj3 + w_bc * l_bc3 + w_fv * l_fv3),
        "hj_rms": float(jnp.sqrt(l_hj3)),
        "pde_rms": float(jnp.sqrt(l_hj3)),
        "fv_rms": float(jnp.sqrt(l_fv3)),
        "ic_rms": 0.0,
        "bc_rms": float(jnp.sqrt(l_bc3)),
    }
    m2_eval = _eval_potential_metrics(
        meta_model, meta_params, z_star, cond, xt_int_base, 1.0, w_bc,
        w_fv=w_fv, boxes=boxes_eval, n_modes=n_modes,
    )
    obj3 = m3["hj_rms"] ** 2 + w_fv * (m3["fv_rms"] ** 2)
    obj2 = m2_eval["hj_rms"] ** 2 + w_fv * (m2_eval["fv_rms"] ** 2)
    if not np.isfinite(m3["hj_rms"]) or not np.isfinite(obj3) or obj3 > obj2:
        return MetaSolveResult(
            stage_used=2,
            predict_fn=lambda xt: predict_burgers_potential(
                meta_model, meta_params, xt, z_star, dst_j, bc_left=bl0, bc_right=br0, nu=nu
            )[1],
            z_star=z_star,
            metrics=m2_eval,
            meta_params=meta_params,
            ingested=False,
            wall_time_s=time.perf_counter() - t0,
            pinn_loss_hist=[float(v) for v in vals],
        )
    pred_u_jit = jax.jit(lambda xt: _potential_model_derivs(stage3_model, p3_f, xt)[0])
    return MetaSolveResult(
        stage_used=3,
        predict_fn=pred_u_jit,
        z_star=z_star,
        metrics=m3,
        meta_params=meta_params,
        ingested=False,
        wall_time_s=time.perf_counter() - t0,
        pinn_loss_hist=[float(v) for v in vals],
    )
