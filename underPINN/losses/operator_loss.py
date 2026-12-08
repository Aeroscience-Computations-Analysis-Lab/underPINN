"""Losses for neural-operator (PINO / DeepONet) training.

``OperatorLoss`` is the data + physics loss shared by the grid-based
operators (FNO1D, FNO2D, and CViT via
:func:`underPINN.nn.operators.cvit_grid_predict`) — all three ultimately
produce a full prediction *grid* and pair with a grid-residual PDE from
:mod:`underPINN.pde.burgers_grid` / :mod:`underPINN.pde.navier_stokes_2d_grid`.

``DeepONetLoss`` is purpose-built for the branch/trunk operator: unlike the
data-supervised grid losses, classic DeepONet training is self-supervised —
only the initial condition (exactly what the branch net's sensors already
sample) and, optionally, a boundary constraint are used as "data"; the
interior is fit purely by minimizing the autodiff PDE residual from
:mod:`underPINN.pde.burgers_deeponet`.
"""
from __future__ import annotations

from typing import Sequence, Union

import jax
import jax.numpy as jnp

from underPINN.core.base import BaseLoss
from underPINN.losses.loss import l1_loss, l2_loss


def rel_l2_loss(
    pred: jnp.ndarray,
    target: jnp.ndarray,
    mask=None,
    eps: float = 1e-8,
) -> jnp.ndarray:
    """Mean per-sample relative L2 error: ``mean_b ||pred_b - target_b||_2 / (||target_b||_2 + eps)``."""
    diff = pred - target
    if mask is not None:
        mb = mask.reshape((1,) + mask.shape + (1,))
        diff = diff * mb
        tgt = target * mb
    else:
        tgt = target
    axes = tuple(range(1, pred.ndim))
    num = jnp.sqrt(jnp.sum(diff ** 2, axis=axes) + eps ** 2)
    den = jnp.sqrt(jnp.sum(tgt ** 2, axis=axes)) + eps
    return jnp.mean(num / den)


def sobolev_h1_loss(
    pred: jnp.ndarray,
    target: jnp.ndarray,
    *,
    alpha: float = 1.0,
    L: Union[float, Sequence[float]] = 1.0,
    periodic: bool = True,
    relative: bool = False,
    mask=None,
    eps: float = 1e-8,
) -> jnp.ndarray:
    """Sobolev :math:`H^1` loss ``||e||_{L^2}^2 + alpha ||grad e||_{L^2}^2``.

    Uses the exact Parseval Fourier-space norm when ``periodic=True`` and
    ``mask is None`` (resolution-invariant across 1-D, 2-D, and 3-D grids),
    and finite-difference gradients otherwise.
    """
    diff = pred - target
    spatial_axes = tuple(range(1, pred.ndim - 1))
    n_spatial = len(spatial_axes)
    if n_spatial < 1:
        raise ValueError(f"sobolev_h1_loss expects (B, *spatial, C), got {pred.shape}")
    lengths = (float(L),) * n_spatial if isinstance(L, (int, float)) else tuple(float(v) for v in L)
    if len(lengths) != n_spatial:
        raise ValueError(f"expected {n_spatial} domain lengths, got {len(lengths)}")

    if periodic and mask is None:
        s = tuple(pred.shape[a] for a in spatial_axes)
        diff_ft = jnp.fft.rfftn(diff, axes=spatial_axes)
        tgt_ft = jnp.fft.rfftn(target, axes=spatial_axes)
        # Build broadcastable |k|^2 over spatial dims (without batch/channel)
        k2_spatial = jnp.zeros(tuple(diff_ft.shape[a] for a in spatial_axes), dtype=pred.dtype)
        # Double-count non-DC/non-Nyquist rfft frequencies on the last spatial axis for exact Parseval sum
        w_last = jnp.full((diff_ft.shape[spatial_axes[-1]],), 2.0, dtype=pred.dtype)
        w_last = w_last.at[0].set(1.0)
        if s[-1] % 2 == 0:
            w_last = w_last.at[-1].set(1.0)
        for idx, (n, dom_l) in enumerate(zip(s, lengths)):
            if idx < n_spatial - 1:
                k1d = 2.0 * jnp.pi * jnp.fft.fftfreq(n, d=dom_l / n).astype(pred.dtype)
            else:
                k1d = 2.0 * jnp.pi * jnp.fft.rfftfreq(n, d=dom_l / n).astype(pred.dtype)
            bshape = [1] * n_spatial
            bshape[idx] = k1d.shape[0]
            k2_spatial = k2_spatial + (k1d ** 2).reshape(bshape)
        w_bshape = [1] * n_spatial
        w_bshape[-1] = w_last.shape[0]
        parseval_w = w_last.reshape(w_bshape)
        h1_weight = (1.0 + alpha * k2_spatial) * parseval_w
        h1_weight = h1_weight.reshape((1,) + h1_weight.shape + (1,))
        norm_scale = float(jnp.prod(jnp.array(s))) ** 2
        e_h1_per = jnp.sum(h1_weight * (diff_ft.real ** 2 + diff_ft.imag ** 2), axis=spatial_axes + (pred.ndim - 1,)) / norm_scale
        if not relative:
            n_ch = pred.shape[-1]
            return jnp.mean(e_h1_per / n_ch)
        t_h1_per = jnp.sum(h1_weight * (tgt_ft.real ** 2 + tgt_ft.imag ** 2), axis=spatial_axes + (pred.ndim - 1,)) / norm_scale
        return jnp.mean(jnp.sqrt(e_h1_per + eps ** 2) / (jnp.sqrt(t_h1_per) + eps))

    # Non-periodic or masked finite-difference H1
    def _h1_real(arr):
        val_sq = arr ** 2
        grad_sq = jnp.zeros_like(arr)
        for ax, dom_l in zip(spatial_axes, lengths):
            dx = dom_l / max(arr.shape[ax] - (0 if periodic else 1), 1)
            if periodic:
                d_arr = (jnp.roll(arr, -1, axis=ax) - jnp.roll(arr, 1, axis=ax)) / (2.0 * dx)
            else:
                d_arr = jnp.gradient(arr, dx, axis=ax)
            grad_sq = grad_sq + d_arr ** 2
        density = val_sq + alpha * grad_sq
        if mask is not None:
            mb = mask.reshape((1,) + mask.shape + (1,))
            density = density * mb
        return density

    e_dens = _h1_real(diff)
    if not relative:
        if mask is not None:
            n_valid = jnp.sum(mask) * pred.shape[0] * pred.shape[-1] + eps
            return jnp.sum(e_dens) / n_valid
        return jnp.mean(e_dens)
    t_dens = _h1_real(target)
    axes = tuple(range(1, pred.ndim))
    return jnp.mean(
        jnp.sqrt(jnp.sum(e_dens, axis=axes) + eps ** 2)
        / (jnp.sqrt(jnp.sum(t_dens, axis=axes)) + eps)
    )


class OperatorLoss(BaseLoss):
    """Generic PINO loss: data MSE + weighted PDE grid residual.

    Parameters
    ----------
    predict_fn : ``(params, model_input) -> u_pred`` — a full forward pass
                 producing a prediction grid the same shape as the target
                 (e.g. ``model.apply`` for FNO1D/FNO2D, or a closure around
                 :func:`underPINN.nn.operators.cvit_grid_predict` for CViT).
    pde        : an object with ``residual_from_pred(pde_input, u_pred)``
                 (e.g. :class:`underPINN.pde.burgers_grid.BurgersGrid1D`).
    rba        : residual-based adaptivity — reweight the PDE term by each
                 point's relative residual magnitude (detached), matching
                 the RBA convention used by :class:`underPINN.losses.loss.PINNLoss`.
    data_mask  : optional array, spatial shape only (no batch/channel dims),
                 1 where a grid point counts toward the data loss and 0
                 where it shouldn't (e.g. inside a solid obstacle). None
                 (default): unmasked data loss, every existing example
                 unaffected.
    """

    def __init__(self, predict_fn, pde, loss_type: str = "l2",
                rba: bool = False, rba_eps: float = 1e-6, data_mask=None,
                h1_alpha: float = 1.0, domain_lengths: Union[float, Sequence[float]] = 1.0,
                periodic: bool = True):
        self.predict_fn = predict_fn
        self.pde = pde
        self.rba = rba
        self.rba_eps = rba_eps
        self.h1_alpha = h1_alpha
        self.domain_lengths = domain_lengths
        self.periodic = periodic
        # data_mask: optional array broadcastable against u_pred's spatial
        # dims (shape (Nx,) for FNO1D, (Nx, Ny) for FNO2D/CViT), 1 where a
        # grid point should count toward the data loss and 0 where it
        # shouldn't (e.g. inside a solid obstacle the target is only zero by
        # construction, not something the network should be scored against
        # or pushed to represent -- a low-Fourier-mode FNO structurally
        # cannot fit a sharp obstacle cutout via unmasked MSE, it can only
        # smear it; see examples/operators/fno2d_cylinder). None (default):
        # every existing FNO/CViT example is unaffected, unmasked data loss.
        self.data_mask = data_mask
        self.loss_type = loss_type
        self._l1 = loss_type == "l1"
        if loss_type == "l2":
            self.norm = l2_loss
        elif loss_type == "l1":
            self.norm = l1_loss
        elif loss_type in ("rel_l2", "h1", "rel_h1"):
            self.norm = l2_loss
        else:
            raise ValueError(
                "loss_type must be 'l1', 'l2', 'rel_l2', 'h1', or 'rel_h1'"
            )

    def __call__(self, params, x_input, u_target, pde_weight: float = 1.0,
                model_input=None):
        """
        x_input     : the PDE-facing array (supplies ``u_prev``/``nu`` to the
                      grid residual) — for FNO this is also the model input.
        u_target    : ground-truth next frame, same shape as the prediction.
        pde_weight  : PDE-term weight for this step (pass a warmup-ramped
                      value from the solver; kept as a per-call argument so
                      the ramp doesn't force re-tracing the jitted step).
        model_input : the model-facing input, if different from ``x_input``
                      (CViT: a ``(batch, T, Nx, Ny, C)`` window rather than
                      the FNO-style ``(batch, Nx, Ny, prev_steps+1)`` array).
                      Defaults to ``x_input``.
        """
        u_pred = self.predict_fn(params, x_input if model_input is None else model_input)
        diff = u_pred - u_target
        if self.loss_type == "rel_l2":
            data_loss = rel_l2_loss(u_pred, u_target, mask=self.data_mask, eps=self.rba_eps)
        elif self.loss_type in ("h1", "rel_h1"):
            data_loss = sobolev_h1_loss(
                u_pred,
                u_target,
                alpha=self.h1_alpha,
                L=self.domain_lengths,
                periodic=self.periodic,
                relative=(self.loss_type == "rel_h1"),
                mask=self.data_mask,
                eps=self.rba_eps,
            )
        elif self.data_mask is not None:
            # Broadcast the spatial mask over the leading batch dim and the
            # trailing channel dim, then normalise by the actual number of
            # unmasked (batch, spatial, channel) elements -- not the full
            # array size -- so masked-out points contribute neither to the
            # numerator nor inflate the denominator (matching a plain mean
            # over just the valid points, not a mean-with-zeros).
            mask_b = self.data_mask.reshape((1,) + self.data_mask.shape + (1,))
            n_valid = (jnp.sum(self.data_mask) * u_pred.shape[0] * u_pred.shape[-1]
                      + self.rba_eps)
            elementwise = jnp.abs(diff) if self._l1 else diff ** 2
            data_loss = jnp.sum(elementwise * mask_b) / n_valid
        else:
            data_loss = self.norm(diff)

        res = self.pde.residual_from_pred(x_input, u_pred)
        if self.rba:
            # Detached so RBA reweights step size per point, not gradient direction.
            w = jax.lax.stop_gradient(
                jnp.abs(res) / (jnp.mean(jnp.abs(res)) + self.rba_eps)
            )
            pde_loss = jnp.mean(w * res ** 2)
        else:
            pde_loss = self.norm(res)

        total = data_loss + pde_weight * pde_loss
        return total, (data_loss, pde_loss)


class DeepONetLoss(BaseLoss):
    """Physics-informed DeepONet loss: IC (+ optional BC) + PDE residual.

    No full-field ground truth is required: the initial condition is exactly
    what the branch net's sensors sample, so IC supervision is free, and the
    interior is fit purely by minimizing the PDE residual.
    """

    def __init__(self, model, pde, ics_weight: float = 20.0,
                bcs_weight: float = 1.0, loss_type: str = "l2",
                periodic: bool = True, rba: bool = False, rba_eps: float = 1e-6):
        self.model = model
        self.pde = pde
        self.ics_weight = ics_weight
        self.bcs_weight = bcs_weight
        self.periodic = periodic
        self.rba = rba
        self.rba_eps = rba_eps
        if loss_type == "l2":
            self.norm = l2_loss
        elif loss_type == "l1":
            self.norm = l1_loss
        else:
            raise ValueError("loss_type must be 'l1' or 'l2'")

    def _apply_grid(self, params, u_batch, xt_grid):
        """``u_batch``: (B, m); ``xt_grid``: (Ng, 2) shared query points.
        Returns (B, Ng) — every trajectory queried at every grid point."""
        def per_traj(u_i):
            return jax.vmap(lambda xt_j: self.model.apply(params, u_i, xt_j))(xt_grid)
        return jax.vmap(per_traj)(u_batch)

    def __call__(self, params, u_batch, x_sensors, u_batch_r, xt_r,
                xt_bc_lo=None, xt_bc_hi=None, pde_weight: float = 1.0):
        """
        u_batch    : (B, m) sensor values — also the IC target, since the
                     sensors sample u(x, 0) by construction.
        x_sensors  : (m,) sensor x-locations (shared across the batch).
        u_batch_r  : (B_r, m) sensor values for the residual batch, paired
                     1:1 with ``xt_r`` (may differ in size from ``u_batch``).
        xt_r       : (B_r, 2) packed (x, t) collocation points, one per row.
        xt_bc_lo, xt_bc_hi : (N_bc, 2) shared boundary query points, both
                     required together to enable the BC term.
        """
        xt_ic = jnp.stack([x_sensors, jnp.zeros_like(x_sensors)], axis=1)  # (m, 2)
        u_ic_pred = self._apply_grid(params, u_batch, xt_ic)               # (B, m)
        ics_loss = self.norm(u_ic_pred - u_batch)

        if xt_bc_lo is not None and xt_bc_hi is not None:
            u_lo = self._apply_grid(params, u_batch, xt_bc_lo)
            u_hi = self._apply_grid(params, u_batch, xt_bc_hi)
            bcs_loss = (self.norm(u_lo - u_hi) if self.periodic
                       else self.norm(u_lo) + self.norm(u_hi))
        else:
            bcs_loss = 0.0

        res = self.pde.residual(params, u_batch_r, xt_r)
        if self.rba:
            w = jax.lax.stop_gradient(
                jnp.abs(res) / (jnp.mean(jnp.abs(res)) + self.rba_eps)
            )
            res_loss = jnp.mean(w * res ** 2)
        else:
            res_loss = self.norm(res)

        total = (self.ics_weight * ics_loss + self.bcs_weight * bcs_loss
                + pde_weight * res_loss)
        return total, (ics_loss, bcs_loss, res_loss)


def rollout_loss(
    predict_fn,
    params,
    x_init: jnp.ndarray,
    u_traj: jnp.ndarray,
    step_fn,
    weights=None,
    pushforward: bool = False,
):
    """Multi-step autoregressive rollout loss for grid-based neural operators.

    Parameters
    ----------
    predict_fn  : ``(params, x_state) -> u_pred`` returning the next frame.
    params      : Flax parameter pytree.
    x_init      : initial model input state, shape ``(B, ...)``.
    u_traj      : ground-truth target trajectory, shape ``(B, n_steps, ...)``.
    step_fn     : ``(x_state, u_pred) -> x_next`` advancing the model input state.
    weights     : optional 1-D per-step weights of length ``n_steps``.
    pushforward : if ``True`` (Brandstetter et al., ICLR 2022), stops gradients
                  through the unrolled history fed into the final rollout step
                  and scores only that final shifted-distribution prediction.
    """
    n_steps = u_traj.shape[1]
    u_seq = jnp.swapaxes(u_traj, 0, 1)                         # (n_steps, B, ...)
    w_seq = (
        jnp.ones((n_steps,), dtype=u_traj.dtype)
        if weights is None
        else jnp.asarray(weights, dtype=u_traj.dtype)
    )

    if pushforward and n_steps > 1:
        def unroll_body(x_state, _):
            u_pred = predict_fn(params, x_state)
            return step_fn(x_state, u_pred), None

        x_pre, _ = jax.lax.scan(unroll_body, x_init, jnp.arange(n_steps - 1))
        x_pre = jax.lax.stop_gradient(x_pre)
        u_last = predict_fn(params, x_pre)
        return jnp.mean((u_last - u_seq[-1]) ** 2)

    def scan_step(x_state, inputs):
        u_true, w = inputs
        u_pred = predict_fn(params, x_state)
        err = jnp.mean((u_pred - u_true) ** 2) * w
        x_next = step_fn(x_state, u_pred)
        return x_next, err

    _, step_losses = jax.lax.scan(scan_step, x_init, (u_seq, w_seq))
    return jnp.sum(step_losses) / jnp.maximum(jnp.sum(w_seq), 1e-12)
