"""Differentiable Fourier spectral calculus, dealiasing, and Leray projection.

Provides exact :math:`O(N \\log N)` spectral differentiation, Orszag 2/3-rule
dealiasing, and Helmholtz-Hodge / Leray divergence-free projection for 1-D, 2-D,
and 3-D periodic grid fields and neural-operator outputs.
"""
from __future__ import annotations

from typing import Sequence, Tuple, Union

import flax.linen as nn
import jax.numpy as jnp

__all__ = [
    "spectral_derivative_1d",
    "spectral_grad_2d",
    "spectral_laplacian_2d",
    "dealias_23",
    "leray_project_2d",
    "leray_project_3d",
    "DivergenceFree2D",
    "DivergenceFree3D",
]


def _bcast_shape(ndim: int, axis: int, length: int) -> tuple:
    shape = [1] * ndim
    shape[axis] = length
    return tuple(shape)


def _rfft_wavenumber_1d(n: int, length: float, dtype, zero_nyquist: bool = False) -> jnp.ndarray:
    d = float(length) / float(n)
    k = 2.0 * jnp.pi * jnp.fft.rfftfreq(n, d=d).astype(dtype)
    if zero_nyquist and n % 2 == 0:
        k = k.at[-1].set(0.0)
    return k


def _fft_wavenumber_1d(n: int, length: float, dtype, zero_nyquist: bool = False) -> jnp.ndarray:
    d = float(length) / float(n)
    k = 2.0 * jnp.pi * jnp.fft.fftfreq(n, d=d).astype(dtype)
    if zero_nyquist and n % 2 == 0:
        k = k.at[n // 2].set(0.0)
    return k


def spectral_derivative_1d(
    u: jnp.ndarray,
    L: float = 1.0,
    order: int = 1,
    axis: int = 1,
) -> jnp.ndarray:
    """Exact Fourier derivative of order *order* along *axis* on domain length *L*."""
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")
    if order == 0:
        return u
    n = u.shape[axis]
    axis_norm = axis % u.ndim
    zero_nyq = (order % 2 == 1)
    k = _rfft_wavenumber_1d(n, L, u.dtype, zero_nyquist=zero_nyq)
    k = k.reshape(_bcast_shape(u.ndim, axis_norm, k.shape[0]))
    u_ft = jnp.fft.rfft(u, axis=axis_norm)
    mult = (1j * k) ** order
    return jnp.fft.irfft(u_ft * mult, n=n, axis=axis_norm).astype(u.dtype)


def spectral_grad_2d(
    u: jnp.ndarray,
    Lx: float = 1.0,
    Ly: float = 1.0,
    axes: Tuple[int, int] = (-2, -1),
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact 2-D Fourier gradient ``(du/dx, du/dy)`` along *axes*."""
    ax, ay = axes[0] % u.ndim, axes[1] % u.ndim
    nx, ny = u.shape[ax], u.shape[ay]
    kx = _fft_wavenumber_1d(nx, Lx, u.dtype, zero_nyquist=True)
    ky = _rfft_wavenumber_1d(ny, Ly, u.dtype, zero_nyquist=True)
    kx_b = kx.reshape(_bcast_shape(u.ndim, ax, nx))
    ky_b = ky.reshape(_bcast_shape(u.ndim, ay, ky.shape[0]))
    u_ft = jnp.fft.rfftn(u, axes=(ax, ay))
    du_dx = jnp.fft.irfftn(u_ft * (1j * kx_b), s=(nx, ny), axes=(ax, ay)).astype(u.dtype)
    du_dy = jnp.fft.irfftn(u_ft * (1j * ky_b), s=(nx, ny), axes=(ax, ay)).astype(u.dtype)
    return du_dx, du_dy


def spectral_laplacian_2d(
    u: jnp.ndarray,
    Lx: float = 1.0,
    Ly: float = 1.0,
    axes: Tuple[int, int] = (-2, -1),
) -> jnp.ndarray:
    """Exact 2-D Fourier Laplacian ``d^2u/dx^2 + d^2u/dy^2`` along *axes*."""
    ax, ay = axes[0] % u.ndim, axes[1] % u.ndim
    nx, ny = u.shape[ax], u.shape[ay]
    kx = _fft_wavenumber_1d(nx, Lx, u.dtype, zero_nyquist=False)
    ky = _rfft_wavenumber_1d(ny, Ly, u.dtype, zero_nyquist=False)
    kx_b = kx.reshape(_bcast_shape(u.ndim, ax, nx))
    ky_b = ky.reshape(_bcast_shape(u.ndim, ay, ky.shape[0]))
    k2 = kx_b ** 2 + ky_b ** 2
    u_ft = jnp.fft.rfftn(u, axes=(ax, ay))
    return jnp.fft.irfftn(-k2 * u_ft, s=(nx, ny), axes=(ax, ay)).astype(u.dtype)


def dealias_23(
    u: jnp.ndarray,
    axes: Union[int, Sequence[int]] = (1,),
) -> jnp.ndarray:
    """Orszag 2/3-rule spectral dealiasing filter across *axes*."""
    ax_tuple = (axes,) if isinstance(axes, int) else tuple(axes)
    ax_norm = tuple(a % u.ndim for a in ax_tuple)
    s = tuple(u.shape[a] for a in ax_norm)
    u_ft = jnp.fft.rfftn(u, axes=ax_norm)

    mask = jnp.ones(u_ft.shape, dtype=u.dtype)
    for idx, (ax, n) in enumerate(zip(ax_norm, s)):
        cutoff = n // 3
        if idx < len(ax_norm) - 1:
            freqs = jnp.abs(jnp.fft.fftfreq(n, d=1.0 / n))
        else:
            freqs = jnp.abs(jnp.fft.rfftfreq(n, d=1.0 / n))
        keep = (freqs <= cutoff).astype(u.dtype)
        mask = mask * keep.reshape(_bcast_shape(u_ft.ndim, ax, freqs.shape[0]))

    return jnp.fft.irfftn(u_ft * mask, s=s, axes=ax_norm).astype(u.dtype)


def leray_project_2d(
    uv: jnp.ndarray,
    Lx: float = 1.0,
    Ly: float = 1.0,
) -> jnp.ndarray:
    """Exact Helmholtz-Hodge / Leray projection onto divergence-free 2-D fields.

    Accepts ``(..., Nx, Ny, 2)`` and returns the same shape with
    ``du/dx + dv/dy == 0`` to machine precision while preserving the k=0 mean flow.
    """
    if uv.shape[-1] != 2 or uv.ndim < 3:
        raise ValueError(f"leray_project_2d expects (..., Nx, Ny, 2), got {uv.shape}")
    ax, ay = uv.ndim - 3, uv.ndim - 2
    nx, ny = uv.shape[ax], uv.shape[ay]
    kx = _fft_wavenumber_1d(nx, Lx, uv.dtype, zero_nyquist=True)
    ky = _rfft_wavenumber_1d(ny, Ly, uv.dtype, zero_nyquist=True)
    kx_b = kx.reshape(_bcast_shape(uv.ndim - 1, ax, nx))
    ky_b = ky.reshape(_bcast_shape(uv.ndim - 1, ay, ky.shape[0]))
    k2 = kx_b ** 2 + ky_b ** 2

    u_ft = jnp.fft.rfftn(uv[..., 0], axes=(ax, ay))
    v_ft = jnp.fft.rfftn(uv[..., 1], axes=(ax, ay))
    k_dot_u = kx_b * u_ft + ky_b * v_ft
    inv_k2 = jnp.where(k2 > 0.0, 1.0 / jnp.where(k2 > 0.0, k2, 1.0), 0.0)
    phi = k_dot_u * inv_k2

    u_proj = jnp.fft.irfftn(u_ft - kx_b * phi, s=(nx, ny), axes=(ax, ay)).astype(uv.dtype)
    v_proj = jnp.fft.irfftn(v_ft - ky_b * phi, s=(nx, ny), axes=(ax, ay)).astype(uv.dtype)
    return jnp.stack([u_proj, v_proj], axis=-1)


def leray_project_3d(
    uvw: jnp.ndarray,
    Lx: float = 1.0,
    Ly: float = 1.0,
    Lz: float = 1.0,
) -> jnp.ndarray:
    """Exact Helmholtz-Hodge / Leray projection onto divergence-free 3-D fields.

    Accepts ``(..., Nx, Ny, Nz, 3)`` and preserves the k=0 mean flow.
    """
    if uvw.shape[-1] != 3 or uvw.ndim < 4:
        raise ValueError(f"leray_project_3d expects (..., Nx, Ny, Nz, 3), got {uvw.shape}")
    ax, ay, az = uvw.ndim - 4, uvw.ndim - 3, uvw.ndim - 2
    nx, ny, nz = uvw.shape[ax], uvw.shape[ay], uvw.shape[az]
    kx = _fft_wavenumber_1d(nx, Lx, uvw.dtype, zero_nyquist=True)
    ky = _fft_wavenumber_1d(ny, Ly, uvw.dtype, zero_nyquist=True)
    kz = _rfft_wavenumber_1d(nz, Lz, uvw.dtype, zero_nyquist=True)
    kx_b = kx.reshape(_bcast_shape(uvw.ndim - 1, ax, nx))
    ky_b = ky.reshape(_bcast_shape(uvw.ndim - 1, ay, ny))
    kz_b = kz.reshape(_bcast_shape(uvw.ndim - 1, az, kz.shape[0]))
    k2 = kx_b ** 2 + ky_b ** 2 + kz_b ** 2

    u_ft = jnp.fft.rfftn(uvw[..., 0], axes=(ax, ay, az))
    v_ft = jnp.fft.rfftn(uvw[..., 1], axes=(ax, ay, az))
    w_ft = jnp.fft.rfftn(uvw[..., 2], axes=(ax, ay, az))
    k_dot_u = kx_b * u_ft + ky_b * v_ft + kz_b * w_ft
    inv_k2 = jnp.where(k2 > 0.0, 1.0 / jnp.where(k2 > 0.0, k2, 1.0), 0.0)
    phi = k_dot_u * inv_k2

    u_proj = jnp.fft.irfftn(u_ft - kx_b * phi, s=(nx, ny, nz), axes=(ax, ay, az)).astype(uvw.dtype)
    v_proj = jnp.fft.irfftn(v_ft - ky_b * phi, s=(nx, ny, nz), axes=(ax, ay, az)).astype(uvw.dtype)
    w_proj = jnp.fft.irfftn(w_ft - kz_b * phi, s=(nx, ny, nz), axes=(ax, ay, az)).astype(uvw.dtype)
    return jnp.stack([u_proj, v_proj, w_proj], axis=-1)


class DivergenceFree2D(nn.Module):
    """Wrap a 2-D grid operator so its first 2 velocity channels are exact divergence-free."""
    net: nn.Module
    Lx: float = 1.0
    Ly: float = 1.0
    vel_start: int = 0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        out = self.net(x)
        vs = self.vel_start
        uv = leray_project_2d(out[..., vs:vs + 2], Lx=self.Lx, Ly=self.Ly)
        if out.shape[-1] == 2 and vs == 0:
            return uv
        return jnp.concatenate([out[..., :vs], uv, out[..., vs + 2:]], axis=-1)


class DivergenceFree3D(nn.Module):
    """Wrap a 3-D grid operator so its first 3 velocity channels are exact divergence-free."""
    net: nn.Module
    Lx: float = 1.0
    Ly: float = 1.0
    Lz: float = 1.0
    vel_start: int = 0

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        out = self.net(x)
        vs = self.vel_start
        uvw = leray_project_3d(out[..., vs:vs + 3], Lx=self.Lx, Ly=self.Ly, Lz=self.Lz)
        if out.shape[-1] == 3 and vs == 0:
            return uvw
        return jnp.concatenate([out[..., :vs], uvw, out[..., vs + 3:]], axis=-1)
