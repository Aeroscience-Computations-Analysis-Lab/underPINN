"""Gauss-Newton / natural-gradient training for PINNs.

This module adds second-order training alongside underPINN's Adam-based
solvers. Plain first-order Adam treats the PDE-residual loss landscape as if it were
well-conditioned; PINN loss surfaces are notoriously not (Wang et al. 2022's
"respecting causality" line of work, and the broader natural-gradient PINN
literature, motivate this), and a Gauss-Newton step -- which approximates the
loss's curvature from the residual's own Jacobian rather than from gradient
statistics -- is the classical way to correct for that.

The method is a standard Levenberg-Marquardt-damped Gauss-Newton method, in
the spirit of natural-gradient PINN training, offered as an alternative to
Adam rather than a reproduction of any one published algorithm.

Algorithm
---------
Write the training loss as a sum of squared residuals ``L(theta) =
0.5 * ||r(theta)||^2`` (true of every underPINN loss: PDE residual plus
weighted IC/BC residuals, all concatenated into one vector). Gauss-Newton
approximates the loss's Hessian by ``J^T J`` (``J`` = the Jacobian of ``r``
w.r.t. the flattened parameters ``theta``) rather than requiring the true,
expensive Hessian, then solves the damped normal equations

    (J^T J + damping * I) @ delta = J^T r
    theta_new = theta - delta

Levenberg-Marquardt trust-region control adapts ``damping``: a step that
reduces the loss is accepted and damping is shrunk (trusting the curvature
model more, moving closer to pure Gauss-Newton); a step that increases the
loss is rejected (parameters unchanged) and damping is grown (falling back
towards gradient descent), then retried next iteration.

Cost and scope
---------------
Each step forms an explicit ``(n_params, n_params)`` matrix and solves a
dense linear system -- ``O(n_res * n_params^2 + n_params^3)`` per step. This
is the well-known limitation of exact Gauss-Newton/natural-gradient methods:
they are only tractable for small networks (low hundreds to a few thousand
parameters) and small-to-moderate residual counts, which is exactly the
regime the natural-gradient PINN literature demonstrates results in. This is
not intended to replace underPINN's Adam-based solvers on the large 3-D /
compressible-flow benchmarks elsewhere in the codebase.

Usage
-----
>>> from jax.flatten_util import ravel_pytree
>>> from underPINN.training.natural_gradient import train_gauss_newton
>>> def residual_fn(params):
...     # any pytree -> flat (or reshape-to-flat) residual vector
...     return pde.residual(params, x_r).reshape(-1)
>>> final_params, loss_hist, damping_hist = train_gauss_newton(
...     residual_fn, params0, epochs=200)
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Callable, List, Optional, Tuple

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

__all__ = [
    "gauss_newton_step",
    "train_gauss_newton",
    "gauss_newton_cg_step",
    "train_gauss_newton_cg",
]


def gauss_newton_step(
    flat_residual_fn: Callable[[jnp.ndarray], jnp.ndarray],
    flat_params: jnp.ndarray,
    damping: float,
) -> jnp.ndarray:
    """One Levenberg-Marquardt-damped Gauss-Newton step on flattened params.

    Parameters
    ----------
    flat_residual_fn : callable ``flat_theta -> r``, ``r`` a 1-D residual
                       vector (``L = 0.5 * ||r||^2``).
    flat_params       : current flattened parameters, shape ``(n_params,)``.
    damping           : Levenberg-Marquardt damping added to the
                        Gauss-Newton matrix's diagonal.

    Returns
    -------
    Trial (not yet accepted/rejected) flattened parameters after one step.

    Notes
    -----
    Two numerical precautions, both found necessary empirically (not just in
    theory) while validating this module on GPU -- Adam's first-order update
    tolerates the precision underPINN's other solvers run at by default, but
    Gauss-Newton's curvature estimate turned out not to:

    1. Solves the damped normal equations via an *augmented least-squares*
       form -- ``lstsq([J; sqrt(damping)*I], [r; 0])`` -- rather than
       explicitly forming ``J^T J + damping*I`` and calling ``solve``. The
       two are mathematically equivalent, but forming ``J^T J`` explicitly
       squares the Jacobian's condition number (the textbook pitfall of
       "naive" Gauss-Newton); the augmented-lstsq form never forms it, so
       the effective condition number is that of ``J`` itself.
    2. Callers (``train_gauss_newton`` below) run this under
       ``jax.default_matmul_precision("highest")``. JAX's default GPU matmul
       precision trades mantissa bits for throughput; that's harmless for
       Adam, but here it corrupts ``jacfwd``'s own internal matmuls (through
       every ``Dense`` layer) enough that the Jacobian itself is wrong in
       the low digits Newton's method depends on. *Precaution 1 alone did
       not fix this* -- a version with the augmented-lstsq solve still
       diverged on GPU at default matmul precision on this exact
       problem/seed, and only converged once "highest" precision was forced;
       we verified both precautions are independently necessary before
       settling on using both.
    """
    r = flat_residual_fn(flat_params)
    J = jax.jacfwd(flat_residual_fn)(flat_params)          # (n_res, n_params)
    n = flat_params.shape[0]
    sqrt_d = jnp.sqrt(damping).astype(flat_params.dtype)
    A = jnp.concatenate(
        [J, sqrt_d * jnp.eye(n, dtype=flat_params.dtype)], axis=0)
    b = jnp.concatenate([r, jnp.zeros(n, dtype=flat_params.dtype)])
    delta, _residuals, _rank, _sv = jnp.linalg.lstsq(A, b)
    return flat_params - delta


def train_gauss_newton(
    residual_fn: Callable,
    params0,
    epochs: int,
    damping0: float = 1e-3,
    damping_up: float = 3.0,
    damping_down: float = 0.5,
    damping_min: float = 1e-10,
    damping_max: float = 1e10,
    log_every: int = 0,
) -> Tuple[object, List[float], List[float]]:
    """Train *params0* for *epochs* Levenberg-Marquardt/Gauss-Newton steps.

    Parameters
    ----------
    residual_fn : callable ``params (pytree) -> r`` returning a 1-D (or
                  reshape-to-1-D) residual vector -- e.g.
                  ``lambda p: pde.residual(p, x_r).reshape(-1)``, optionally
                  concatenated with weighted IC/BC residual terms so the
                  whole loss is captured as one sum-of-squares.
    params0      : initial parameters, any JAX pytree.
    epochs       : number of accept/reject Gauss-Newton iterations.
    damping0     : initial Levenberg-Marquardt damping.
    damping_up   : multiplicative growth applied after a rejected step.
    damping_down : multiplicative shrink applied after an accepted step.
    damping_min, damping_max : clamp bounds on the damping.
    log_every    : if > 0, print progress every this many epochs.

    Returns
    -------
    (final_params, loss_hist, damping_hist) -- ``final_params`` has the same
    pytree structure as ``params0``; ``loss_hist``/``damping_hist`` are
    length ``epochs + 1`` (including the initial, pre-training values).
    """
    flat_params, unravel = ravel_pytree(params0)

    def flat_residual(fp):
        return jnp.asarray(residual_fn(unravel(fp))).reshape(-1)

    # Compile the step and the loss once and reuse the compiled executable
    # every epoch -- an un-jitted Python loop here would retrace the forward
    # pass + jacfwd + linear solve from scratch on every single iteration,
    # the exact per-epoch dispatch/retracing cost the rest of underPINN's
    # jax.jit-per-step design exists to eliminate (see
    # underPINN/solver/*.py). ``damping`` is a traced (not static) argument,
    # so it can change every epoch without triggering a recompile.
    #
    # The whole body below runs under forced "highest" matmul precision --
    # see gauss_newton_step's docstring for why this (and not just the
    # augmented-lstsq solve) turned out to be necessary on GPU. This has to
    # wrap tracing, not just execution: JAX bakes the active precision into
    # the compiled HLO at trace time, so entering the context only around
    # each *call* to an already-traced jit function would be a no-op.
    # "float32" (not the "highest" alias): jax.config's validator for
    # jax_default_matmul_precision accepts only the canonical precision names
    # ('bfloat16', 'tensorfloat32', 'float32') on the JAX versions this project
    # supports (>=0.4.26) and rejects the 'highest'/'high'/'default' aliases
    # with a ValueError. 'float32' *is* HIGHEST -- same semantics, portable.
    with jax.default_matmul_precision("float32"):
        _jit_step = jax.jit(
            lambda fp, d: gauss_newton_step(flat_residual, fp, d))
        _jit_loss = jax.jit(lambda fp: 0.5 * jnp.sum(flat_residual(fp) ** 2))

        def loss_of(fp) -> float:
            return float(_jit_loss(fp))

        damping = damping0
        cur_loss = loss_of(flat_params)
        loss_hist = [cur_loss]
        damping_hist = [damping]

        for ep in range(1, epochs + 1):
            trial = _jit_step(flat_params, damping)
            trial_loss = loss_of(trial)
            if trial_loss < cur_loss:
                flat_params, cur_loss = trial, trial_loss
                damping = max(damping * damping_down, damping_min)
            else:
                damping = min(damping * damping_up, damping_max)
            loss_hist.append(cur_loss)
            damping_hist.append(damping)
            if log_every and (ep % log_every == 0 or ep == epochs):
                print(f"[GaussNewton] epoch {ep:5d}  loss={cur_loss:.6e}  "
                     f"damping={damping:.3e}")

    return unravel(flat_params), loss_hist, damping_hist


# ---------------------------------------------------------------------------
# Matrix-free Preconditioned Conjugate-Gradient Gauss-Newton (O(P) memory)
# ---------------------------------------------------------------------------

def _matmul_ctx(dtype):
    """Force full float32 matmuls on float32 inputs without downgrading float64."""
    if dtype == jnp.float32:
        return jax.default_matmul_precision("float32")
    return nullcontext()


def _gauss_newton_cg_solve(
    flat_residual_fn: Callable[[jnp.ndarray], jnp.ndarray],
    flat_params: jnp.ndarray,
    damping: jnp.ndarray,
    probe_key: jnp.ndarray,
    *,
    cg_maxiter: int = 50,
    cg_tol: Optional[float] = None,
    precond: str = "diag",
    damping_scale: str = "diag",
    n_precond_probes: int = 6,
    diag_floor: float = 1e-6,
):
    """Internal matrix-free CG Gauss-Newton step returning diagnostics for LM control."""
    if precond not in ("diag", "none"):
        raise ValueError(f"precond must be 'diag' or 'none', got {precond!r}")
    if damping_scale not in ("diag", "identity"):
        raise ValueError(f"damping_scale must be 'diag' or 'identity', got {damping_scale!r}")

    dtype = flat_params.dtype
    r, vjp_fn = jax.vjp(flat_residual_fn, flat_params)
    r = r.reshape(-1)
    g = vjp_fn(r)[0]
    cur_loss = 0.5 * jnp.dot(r, r)

    # Diagonal of J^T J via Bekas/Hutchinson Rademacher probes (O(K*(M+P))).
    if precond == "diag" or damping_scale == "diag":
        Z = jax.random.rademacher(probe_key, (n_precond_probes, r.shape[0]), dtype=dtype)
        diag_raw = jnp.mean(jax.vmap(lambda z: vjp_fn(z)[0] ** 2)(Z), axis=0)
        diag_est = jnp.maximum(diag_raw, jnp.asarray(diag_floor, dtype=dtype))
    else:
        diag_est = jnp.ones_like(flat_params)

    D = diag_est if damping_scale == "diag" else jnp.ones_like(flat_params)
    damping_arr = jnp.asarray(damping, dtype=dtype)

    if precond == "diag":
        m_inv = 1.0 / jnp.maximum(diag_est + damping_arr * D, jnp.asarray(diag_floor, dtype=dtype))
    else:
        m_inv = None

    def matvec(v: jnp.ndarray) -> jnp.ndarray:
        _, jv = jax.jvp(flat_residual_fn, (flat_params,), (v,))
        return vjp_fn(jv.reshape(-1))[0] + damping_arr * D * v

    g_norm = jnp.linalg.norm(g)
    if cg_tol is None:
        tol = jnp.clip(
            jnp.asarray(0.5, dtype=dtype) * jnp.sqrt(g_norm),
            jnp.asarray(1e-6, dtype=dtype),
            jnp.asarray(0.05, dtype=dtype),
        )
    else:
        tol = jnp.asarray(cg_tol, dtype=dtype)
    abs_tol_sq = (tol * g_norm) ** 2

    def apply_precond(vec):
        return vec if m_inv is None else m_inv * vec

    x0 = jnp.zeros_like(flat_params)
    r0 = g
    z0 = apply_precond(r0)
    rz0 = jnp.dot(r0, z0)
    init_active = (g_norm > jnp.asarray(1e-30, dtype=dtype)) & (rz0 > 0.0)

    # State: (x, r_cg, z, p, rz, it, active)
    init_state = (x0, r0, z0, z0, rz0, jnp.asarray(0, dtype=jnp.int32), init_active)

    def cond_fn(state):
        _, r_cg, _, _, rz, it, active = state
        return active & (it < cg_maxiter) & (jnp.dot(r_cg, r_cg) > abs_tol_sq) & (rz > 0.0)

    def body_fn(state):
        x, r_cg, z, p, rz, it, _ = state
        Ap = matvec(p)
        pAp = jnp.dot(p, Ap)
        valid = pAp > jnp.asarray(1e-30, dtype=dtype) * jnp.maximum(jnp.dot(p, p), jnp.asarray(1e-30, dtype=dtype))
        alpha = jnp.where(valid, rz / jnp.where(valid, pAp, jnp.asarray(1.0, dtype=dtype)), jnp.asarray(0.0, dtype=dtype))
        x_new = x + alpha * p
        r_new = r_cg - alpha * Ap
        z_new = apply_precond(r_new)
        rz_new = jnp.dot(r_new, z_new)
        beta = jnp.where(valid & (rz > 0.0), rz_new / jnp.where(rz > 0.0, rz, jnp.asarray(1.0, dtype=dtype)), jnp.asarray(0.0, dtype=dtype))
        p_new = z_new + beta * p
        return (x_new, r_new, z_new, p_new, rz_new, it + 1, valid)

    delta, _, _, _, _, cg_iters, _ = jax.lax.while_loop(cond_fn, body_fn, init_state)
    _, j_delta = jax.jvp(flat_residual_fn, (flat_params,), (delta,))
    j_delta = j_delta.reshape(-1)
    pred_red = jnp.dot(delta, g) - 0.5 * jnp.dot(j_delta, j_delta)
    return flat_params - delta, pred_red, cur_loss, cg_iters


def gauss_newton_cg_step(
    flat_residual_fn: Callable[[jnp.ndarray], jnp.ndarray],
    flat_params: jnp.ndarray,
    damping: float,
    *,
    cg_maxiter: int = 50,
    cg_tol: Optional[float] = None,
    precond: str = "diag",
    damping_scale: str = "diag",
    n_precond_probes: int = 6,
    diag_floor: float = 1e-6,
    probe_key: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """One matrix-free preconditioned CG Gauss-Newton step on flattened params.

    Uses ``jax.vjp`` + ``jax.jvp`` inside an XLA-compiled ``lax.while_loop``
    CG solver, requiring only :math:`O(P + M)` memory (no dense Jacobian or
    :math:`P \\times P` matrix is ever materialized).
    """
    if probe_key is None:
        probe_key = jax.random.PRNGKey(0)
    trial, _, _, _ = _gauss_newton_cg_solve(
        flat_residual_fn,
        flat_params,
        jnp.asarray(damping, dtype=flat_params.dtype),
        probe_key,
        cg_maxiter=cg_maxiter,
        cg_tol=cg_tol,
        precond=precond,
        damping_scale=damping_scale,
        n_precond_probes=n_precond_probes,
        diag_floor=diag_floor,
    )
    return trial


def train_gauss_newton_cg(
    residual_fn: Callable,
    params0,
    epochs: int,
    damping0: float = 1e-3,
    *,
    cg_maxiter: int = 50,
    cg_tol: Optional[float] = None,
    precond: str = "diag",
    damping_scale: str = "diag",
    n_precond_probes: int = 6,
    diag_floor: float = 1e-6,
    rho_accept: float = 1e-4,
    damping_min: float = 1e-10,
    damping_max: float = 1e10,
    seed: int = 0,
    log_every: int = 0,
    return_info: bool = False,
):
    """Train *params0* with matrix-free preconditioned CG Gauss-Newton / LM.

    Scales to large PINN parameter counts (:math:`O(P + M)` memory per step)
    and preserves the dtype of ``params0`` (including ``float64`` when
    ``jax_enable_x64`` is active). Uses Nielsen's smooth gain-ratio trust-region
    rule on the exact quadratic model reduction
    :math:`\\Delta_{\\mathrm{pred}} = \\delta^\\top g - \\tfrac{1}{2}\\|J\\delta\\|_2^2`.
    """
    if precond not in ("diag", "none"):
        raise ValueError(f"precond must be 'diag' or 'none', got {precond!r}")
    if damping_scale not in ("diag", "identity"):
        raise ValueError(f"damping_scale must be 'diag' or 'identity', got {damping_scale!r}")

    flat_params, unravel = ravel_pytree(params0)
    dtype = flat_params.dtype

    def flat_residual(fp):
        return jnp.asarray(residual_fn(unravel(fp)), dtype=dtype).reshape(-1)

    with _matmul_ctx(dtype):
        _jit_step = jax.jit(
            lambda fp, d, k: _gauss_newton_cg_solve(
                flat_residual,
                fp,
                d,
                k,
                cg_maxiter=cg_maxiter,
                cg_tol=cg_tol,
                precond=precond,
                damping_scale=damping_scale,
                n_precond_probes=n_precond_probes,
                diag_floor=diag_floor,
            )
        )
        _jit_loss = jax.jit(lambda fp: 0.5 * jnp.sum(flat_residual(fp) ** 2))

        damping = float(damping0)
        nu = 2.0
        cur_loss = float(_jit_loss(flat_params))
        loss_hist: List[float] = [cur_loss]
        damping_hist: List[float] = [damping]
        cg_iters_hist: List[int] = []
        rho_hist: List[float] = []
        accepted = 0
        key = jax.random.PRNGKey(seed)

        for ep in range(1, epochs + 1):
            key, pk = jax.random.split(key)
            trial, pred_red, step_cur_loss, cg_iters = _jit_step(
                flat_params, jnp.asarray(damping, dtype=dtype), pk
            )
            trial_loss = float(_jit_loss(trial))
            pred = float(pred_red)
            cur = float(step_cur_loss)
            cg_iters_hist.append(int(cg_iters))

            if jnp.isfinite(trial_loss) and trial_loss < cur and pred > 0.0:
                rho = (cur - trial_loss) / max(pred, 1e-30)
            else:
                rho = -1.0
            rho_hist.append(float(rho))

            if rho > rho_accept and trial_loss < cur:
                flat_params, cur_loss = trial, trial_loss
                factor = max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                damping = max(damping * factor, damping_min)
                nu = 2.0
                accepted += 1
            else:
                damping = min(damping * nu, damping_max)
                nu = min(2.0 * nu, 64.0)

            loss_hist.append(cur_loss)
            damping_hist.append(damping)
            if log_every and (ep % log_every == 0 or ep == epochs):
                print(
                    f"[GaussNewton-CG] epoch {ep:5d}  loss={cur_loss:.6e}  "
                    f"damping={damping:.3e}  cg={int(cg_iters)}"
                )

    result_params = unravel(flat_params)
    if return_info:
        return result_params, loss_hist, damping_hist, {
            "cg_iters": cg_iters_hist,
            "rho": rho_hist,
            "accepted": accepted,
        }
    return result_params, loss_hist, damping_hist
