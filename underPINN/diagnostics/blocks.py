"""Build a ``Problem`` from loss blocks, so ``loss``, ``rho`` and ``residual`` agree by construction.

A PINN loss is a weighted sum of mean-squared residual blocks:

    L(θ) = Σ_b  w_b · mean( r_b(θ; X_b)² )         r_b : PDE residual, IC misfit, BC misfit, data, ...

Describe each block once with a :class:`LossBlock` and :func:`problem_from_blocks` derives

    loss_terms_fn  {b: w_b · mean(r_b²)}
    rho_fn         concat_b  sqrt(w_b / n_b) · r_b      (so sum(rho²) == loss exactly)
    residual_fn    the block named ``residual_block`` (the PDE), for the NTK and off-grid checks

and keeps the blocks on ``Problem.blocks`` for the per-block diagnostics in
:mod:`underPINN.diagnostics.balance` (gradient conflict, per-term NTK, suggested weights).
Hand-writing ``rho_fn`` is the most common way to get a silently wrong curvature
diagnostic; with blocks it cannot drift from the loss.

:func:`problem_from_pinnloss` does this for underPINN's :class:`~underPINN.losses.loss.PINNLoss`
(PDE / IC / optional initial-velocity / Dirichlet-or-periodic BC), matching its loss value.

Block functions must be *point-separable* — row i of ``fn(params, X)`` may depend only on
``X[i]`` — which every PINN residual is. Points can carry their target values as extra
columns (e.g. ``[x, t, u_target]``) for the function to split off.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import jax
import jax.numpy as jnp

from .core import Problem

__all__ = [
    "LossBlock",
    "problem_from_blocks",
    "problem_from_pinnloss",
    "problem_from_steady_loss",
    "problem_from_operator_loss",
]


@dataclass
class LossBlock:
    """One mean-squared loss block: ``weight * mean(fn(params, points)**2)``.

    fn     : ``(params, points) -> (N,)`` or ``(N, k)`` residual rows (target already subtracted).
    points : ``(N, D)`` array; row i of ``fn`` may depend only on ``points[i]``.
    weight : the block's weight in the loss.
    """
    fn: Callable
    points: Any
    weight: float = 1.0


def _rows(r):
    r = jnp.asarray(r)
    return r[:, None] if r.ndim == 1 else r.reshape(r.shape[0], -1)


def problem_from_blocks(blocks: Dict[str, LossBlock], residual_block: Optional[str] = "pde",
                        apply_fn: Optional[Callable] = None, hidden_fn: Optional[Callable] = None,
                        name: str = "problem", **kw) -> Problem:
    """A :class:`Problem` whose loss, rho and residual are all derived from ``blocks``.

    ``residual_block`` names the PDE block used by the NTK / off-grid diagnostics
    (``None`` if there is none). Extra keyword arguments go to :class:`Problem`.
    """
    if not blocks:
        raise ValueError("problem_from_blocks needs at least one block")
    if residual_block is not None and residual_block not in blocks:
        raise ValueError(f"residual_block={residual_block!r} is not one of {list(blocks)}")
    names = list(blocks)
    batch = {n: jnp.asarray(blocks[n].points) for n in names}

    def terms(params, b):
        return {n: blocks[n].weight * jnp.mean(_rows(blocks[n].fn(params, b[n])) ** 2) for n in names}

    def rho(params, b):
        out = []
        for n in names:
            r = _rows(blocks[n].fn(params, b[n]))
            out.append(jnp.sqrt(blocks[n].weight / r.size) * r.ravel())
        return jnp.concatenate(out)

    res_fn = x_res = None
    if residual_block is not None:
        blk = blocks[residual_block]
        res_fn = lambda params, x: _rows(blk.fn(params, x))           # noqa: E731
        x_res = batch[residual_block]
    return Problem(terms, batch, residual_fn=res_fn, x_res=x_res, rho_fn=rho, apply_fn=apply_fn,
                   hidden_fn=hidden_fn, name=name, blocks=blocks, **kw)


def _pack_xt(x, t):
    x2 = x if x.ndim == 2 else x[:, None]
    t2 = t[:, None] if t.ndim == 1 else t
    return jnp.concatenate([x2, t2], axis=1)


def problem_from_pinnloss(loss, x_r, t_r, x_i, u_i, x_b=None, t_b=None, u_b=None,
                          name: str = "pinn", **kw) -> Problem:
    """Diagnostic :class:`Problem` that reproduces a ``PINNLoss`` on fixed points.

    Same arguments as ``PINNLoss.__call__``. Handles ``ic_weight``, ``bc_weight``,
    ``ic_velocity_weight``, ``periodic_length``, and arbitrary spatial dimensions.
    Residual-based adaptivity (``rba``) and weight regularisation (``reg_weight``) are
    not sums of fixed squares; they are left out with a warning, so the diagnostic loss
    is the plain weighted PINN loss.
    """
    model, pde = loss.model, loss.pde
    if getattr(loss, "rba", False):
        warnings.warn("problem_from_pinnloss: rba=True is not represented; diagnosing the "
                      "unweighted PDE residual", UserWarning, stacklevel=2)
    if getattr(loss, "reg_weight", 0.0):
        warnings.warn("problem_from_pinnloss: reg_weight is not represented", UserWarning, stacklevel=2)
    if getattr(loss, "norm", None) is not None and loss.norm.__name__ != "l2_loss":
        raise ValueError("problem_from_pinnloss supports loss_type='l2' only")

    def u(params, xt):
        return model.apply(params, xt)[:, 0]

    x_r = jnp.asarray(x_r)
    t_r = jnp.asarray(t_r)
    x_i = jnp.asarray(x_i)
    u_i = jnp.asarray(u_i)
    x_i2 = x_i if x_i.ndim == 2 else x_i[:, None]
    dx = x_i2.shape[1]

    blocks = {
        "pde": LossBlock(lambda p, xt: pde.residual(p, xt), _pack_xt(x_r, t_r), 1.0),
        "ic": LossBlock(
            lambda p, z: u(p, jnp.concatenate([z[:, :dx], jnp.zeros((z.shape[0], 1), z.dtype)], 1)) - z[:, dx],
            jnp.concatenate([x_i2, u_i[:, None]], 1),
            loss.ic_weight,
        ),
    }
    vel = getattr(loss, "ic_velocity_weight", 0.0)
    if vel:
        def ut0(p, z):
            def _one(x_vec, tt):
                xt = jnp.concatenate([x_vec, jnp.array([tt], dtype=x_vec.dtype)])[None]
                return model.apply(p, xt)[0, 0]
            return jax.vmap(jax.grad(_one, 1))(z, jnp.zeros((z.shape[0],), z.dtype))
        blocks["ic_velocity"] = LossBlock(ut0, x_i2, loss.ic_weight * vel)
    if x_b is not None:
        x_b = jnp.asarray(x_b)
        t_b = jnp.asarray(t_b)
        x_b2 = x_b if x_b.ndim == 2 else x_b[:, None]
        L = getattr(loss, "periodic_length", None)
        if L is not None:
            def bc_fn(p, z):
                xt = z[:, :dx + 1]
                shift = jnp.zeros_like(xt).at[:, 0].set(L)
                return u(p, xt) - u(p, xt + shift)
        else:
            bc_fn = lambda p, z: u(p, z[:, :dx + 1]) - z[:, dx + 1]               # noqa: E731
        u_b_arr = jnp.asarray(u_b) if u_b is not None else jnp.zeros((x_b2.shape[0],), x_b2.dtype)
        blocks["bc"] = LossBlock(
            bc_fn,
            jnp.concatenate([x_b2, t_b[:, None], u_b_arr[:, None]], 1),
            loss.bc_weight,
        )
    return problem_from_blocks(blocks, "pde", apply_fn=lambda p, x: model.apply(p, x)[:, 0], name=name, **kw)


def problem_from_steady_loss(loss, xy_r, xy_b, u_b, name: str = "steady", **kw) -> Problem:
    """Diagnostic :class:`Problem` reproducing a :class:`~underPINN.losses.steady_loss.SteadyLoss`."""
    pde = loss.pde
    if getattr(loss, "rba", False):
        warnings.warn("problem_from_steady_loss: rba=True is not represented; diagnosing the "
                      "unweighted PDE residual", UserWarning, stacklevel=2)
    if getattr(loss, "reg_weight", 0.0):
        warnings.warn("problem_from_steady_loss: reg_weight is not represented", UserWarning, stacklevel=2)
    if getattr(loss, "norm", None) is not None and loss.norm.__name__ != "l2_loss":
        raise ValueError("problem_from_steady_loss supports loss_type='l2' only")

    xy_r = jnp.asarray(xy_r)
    xy_b = jnp.asarray(xy_b)
    u_b = jnp.asarray(u_b)
    d = xy_b.shape[1]

    blocks = {
        "pde": LossBlock(lambda p, xy: pde.residual(p, xy), xy_r, 1.0),
        "bc": LossBlock(
            lambda p, z: pde.u(p, z[:, :d]) - z[:, d],
            jnp.concatenate([xy_b, u_b[:, None]], axis=1),
            loss.bc_weight,
        ),
    }
    return problem_from_blocks(blocks, "pde", apply_fn=lambda p, xy: pde.u(p, xy), name=name, **kw)


def problem_from_operator_loss(
    loss,
    x_input,
    u_target,
    pde_weight: float = 1.0,
    model_input=None,
    name: str = "operator",
    **kw,
) -> Problem:
    """Diagnostic :class:`Problem` reproducing an :class:`~underPINN.losses.operator_loss.OperatorLoss`."""
    if getattr(loss, "rba", False):
        warnings.warn("problem_from_operator_loss: rba=True is not represented; diagnosing the "
                      "unweighted PDE residual", UserWarning, stacklevel=2)
    if getattr(loss, "_l1", False):
        raise ValueError("problem_from_operator_loss supports loss_type='l2' only")

    x_input = jnp.asarray(x_input)
    u_target = jnp.asarray(u_target)
    m_in = x_input if model_input is None else jnp.asarray(model_input)
    data_mask = getattr(loss, "data_mask", None)

    def data_res(p, x_batch):
        u_pred = loss.predict_fn(p, m_in)
        diff = u_pred - u_target
        if data_mask is not None:
            mb = data_mask.reshape((1,) + data_mask.shape + (1,))
            denom = jnp.sum(data_mask) * u_pred.shape[0] * u_pred.shape[-1] + loss.rba_eps
            scale = jnp.sqrt(jnp.asarray(u_pred.size, diff.dtype) / denom)
            diff = diff * mb * scale
        return diff.reshape(x_batch.shape[0], -1)

    def pde_res(p, x_batch):
        u_pred = loss.predict_fn(p, m_in)
        return loss.pde.residual_from_pred(x_batch, u_pred).reshape(x_batch.shape[0], -1)

    blocks = {
        "data": LossBlock(data_res, x_input, 1.0),
        "pde": LossBlock(pde_res, x_input, float(pde_weight)),
    }
    return problem_from_blocks(blocks, "pde", apply_fn=loss.predict_fn, name=name, **kw)
