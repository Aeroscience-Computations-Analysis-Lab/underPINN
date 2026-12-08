"""Neural-operator architectures: FNO1D, FNO2D, DeepONet1D, CVit.

Unlike the point networks in :mod:`underPINN.nn.mlp` (which map a single
collocation point to a single output), these map an entire **function** —
sampled on a grid or at sensor locations — to another function.  They are the
building blocks for physics-informed neural operators (PINO): train once
across a distribution of inputs (initial conditions, viscosities, ...) and
then infer the solution for a new input in a single forward pass, instead of
re-solving a PDE from scratch.

* ``FNO1D`` / ``FNO2D`` — Fourier Neural Operator (Li et al., 2020).  Learns a
  convolution kernel in Fourier space, truncated to the lowest ``modes``
  frequencies, plus a pointwise (1×1 conv) skip path per stage.  Ported from
  the ``fourier-neural-operator-flax`` reference implementation.
* ``DeepONet1D`` — classic branch/trunk operator (Lu et al., 2021): a
  ``branch`` network encodes the input function (sampled at fixed sensors),
  a ``trunk`` network encodes the query coordinate, and the output is their
  dot product.  Reuses :class:`underPINN.nn.mlp.MLP` /
  :class:`underPINN.nn.mlp.GatedMLP` for both sub-networks.
* ``CVit`` — Continuous Vision Transformer for Operator Learning (Wang et al.,
  ICLR 2025): a ViT-style encoder (patch embed + latent time-aggregation +
  self-attention) over the input function, with a cross-attention decoder that
  queries the encoded latents at continuous coordinates.  Requires the
  ``einops`` package.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Tuple

import einops
import flax.linen as nn
import jax.numpy as jnp
import numpy as np
from einops import rearrange, repeat
from jax import random
from jax.nn.initializers import normal as _jax_normal, xavier_uniform

from underPINN.nn.mlp import MLP, GatedMLP


def _normal(stddev: float = 1e-2, dtype=jnp.float32) -> Callable:
    """Normal initializer scaled by stddev (used by the FNO spectral kernels)."""
    def init(key, shape, dtype=dtype):
        k, _ = random.split(key)
        return random.normal(k, shape) * stddev
    return init


# =============================================================================
#  FNO1D — 1-D Fourier Neural Operator
# =============================================================================

class SpectralConv1d(nn.Module):
    """Truncated-spectrum convolution: keep the lowest ``modes1`` Fourier
    modes, apply a learned complex kernel, invert."""
    out_channels: int = 32
    modes1: int = 12

    @nn.compact
    def __call__(self, x):
        # x: (batch, length, in_channels)
        in_channels = x.shape[-1]
        length = x.shape[1]
        scale = 1.0 / (in_channels * self.out_channels)

        assert self.modes1 <= length // 2 + 1

        # rfft already drops the conjugate-symmetric half, so (unlike 2-D)
        # there is only one frequency band to learn a kernel for.
        kernel_r = self.param(
            "kernel_r", _normal(scale),
            (in_channels, self.out_channels, self.modes1), jnp.float32)
        kernel_i = self.param(
            "kernel_i", _normal(scale),
            (in_channels, self.out_channels, self.modes1), jnp.float32)

        x_ft = jnp.fft.rfft(x, axis=1)                  # (B, L//2+1, Cin) complex
        low = jnp.einsum(
            "bic,coi->bio",
            x_ft[:, :self.modes1, :],
            kernel_r + 1j * kernel_i,
        )
        out_ft = jnp.zeros(
            (x.shape[0], x_ft.shape[1], self.out_channels), dtype=x_ft.dtype)
        out_ft = out_ft.at[:, :self.modes1, :].set(low)
        return jnp.fft.irfft(out_ft, n=length, axis=1)  # (B, L, Cout)


class FourierStage1d(nn.Module):
    out_channels: int = 32
    modes1: int = 12
    activation: Callable = nn.gelu

    @nn.compact
    def __call__(self, x):
        spectral = SpectralConv1d(self.out_channels, self.modes1)(x)
        local = nn.Conv(self.out_channels, (1,))(x)     # pointwise 1x1 conv
        return self.activation(spectral + local)


class FNO1D(nn.Module):
    """1-D Fourier Neural Operator.

    Parameters
    ----------
    modes1              retained Fourier modes (<= L//2 + 1)
    width               lifted channel width
    depth               number of Fourier stages
    channels_last_proj  hidden width of the final pointwise MLP
    out_channels        number of output channels
    padding             domain padding for non-periodic inputs (0 = periodic).
                        Non-zero for Dirichlet/Neumann domains: the spectral
                        conv assumes periodicity, so the input is zero-padded
                        before the FFT and trimmed after (standard FNO trick).
    """
    modes1: int = 12
    width: int = 32
    depth: int = 4
    channels_last_proj: int = 128
    activation: Callable = nn.gelu
    out_channels: int = 1
    padding: int = 0

    @nn.compact
    def __call__(self, x):
        # Append a normalized coordinate channel (the 1-D grid).
        x = jnp.concatenate([x, self.get_grid(x)], axis=-1)
        x = nn.Dense(self.width)(x)

        if self.padding > 0:
            x = jnp.pad(x, ((0, 0), (0, self.padding), (0, 0)))

        # Last stage runs without an activation, matching the original FNO.
        for stage in range(self.depth):
            act = self.activation if stage < self.depth - 1 else (lambda z: z)
            x = FourierStage1d(self.width, self.modes1, act)(x)

        if self.padding > 0:
            x = x[:, :-self.padding, :]

        x = nn.Dense(self.channels_last_proj)(x)
        x = self.activation(x)
        return nn.Dense(self.out_channels)(x)

    @staticmethod
    def get_grid(x):
        coords = jnp.linspace(0, 1, x.shape[1])         # (L,)
        return jnp.repeat(coords[None, :, None], x.shape[0], axis=0)


# =============================================================================
#  FNO2D — 2-D Fourier Neural Operator
# =============================================================================

def _resolve_tucker_ranks(dims: Sequence[int], rank) -> tuple:
    out = []
    for d in dims:
        if isinstance(rank, float) and rank < 1.0:
            out.append(max(1, int(round(d * rank))))
        else:
            out.append(max(1, min(d, int(rank))))
    return tuple(out)


class _TuckerSpectralWeight(nn.Module):
    """Complex Tucker-factorized spectral weight contraction for 2-D/3-D FNO bands."""
    in_channels: int
    out_channels: int
    mode_dims: Tuple[int, ...]
    rank: float = 0.25
    scale: float = 1e-2

    @nn.compact
    def __call__(self, x_band: jnp.ndarray) -> jnp.ndarray:
        r_in, r_out, *r_modes = _resolve_tucker_ranks(
            (self.in_channels, self.out_channels, *self.mode_dims), self.rank
        )
        core_shape = (r_in, r_out, *r_modes)
        core_r = self.param("core_r", _normal(self.scale), core_shape, jnp.float32)
        core_i = self.param("core_i", _normal(self.scale), core_shape, jnp.float32)
        core = core_r + 1j * core_i

        def _cparam(name, rows, cols):
            std = 1.0 / np.sqrt(max(cols, 1))
            pr = self.param(f"{name}_r", _normal(std), (rows, cols), jnp.float32)
            pi = self.param(f"{name}_i", _normal(std), (rows, cols), jnp.float32)
            return pr + 1j * pi

        u_in = _cparam("u_in", self.in_channels, r_in)
        u_out = _cparam("u_out", self.out_channels, r_out)
        u_modes = [
            _cparam(f"u_m{idx}", m_dim, r_dim)
            for idx, (m_dim, r_dim) in enumerate(zip(self.mode_dims, r_modes))
        ]

        # Project input channels -> compressed rank r_in
        x_r = jnp.einsum("b...c,ca->b...a", x_band, u_in)
        if len(self.mode_dims) == 2:
            w_ab = jnp.einsum("adpq,ip,jq->adij", core, u_modes[0], u_modes[1])
            y_r = jnp.einsum("bija,adij->bijd", x_r, w_ab)
            return jnp.einsum("bijd,od->bijo", y_r, u_out)
        if len(self.mode_dims) == 3:
            w_ab = jnp.einsum(
                "adpqr,ip,jq,kr->adijk", core, u_modes[0], u_modes[1], u_modes[2]
            )
            y_r = jnp.einsum("bijka,adijk->bijkd", x_r, w_ab)
            return jnp.einsum("bijkd,od->bijko", y_r, u_out)
        raise ValueError(f"Unsupported number of spectral mode dims: {len(self.mode_dims)}")


class SpectralConv2d(nn.Module):
    out_channels: int = 32
    modes1: int = 12
    modes2: int = 12
    factorization: Optional[str] = None
    rank: float = 0.25

    @nn.compact
    def __call__(self, x):
        # x: (batch, height, width, in_channels)
        in_channels = x.shape[-1]
        height, width = x.shape[1], x.shape[2]
        scale = 1.0 / (in_channels * self.out_channels)

        assert self.modes1 <= height // 2 + 1
        assert self.modes2 <= width // 2 + 1

        x_ft = jnp.fft.rfftn(x, axes=(1, 2))
        out_ft = jnp.zeros(
            (x.shape[0], x_ft.shape[1], x_ft.shape[2], self.out_channels),
            dtype=x_ft.dtype,
        )
        band1 = x_ft[:, :self.modes1, :self.modes2, :]
        band2 = x_ft[:, -self.modes1:, :self.modes2, :]

        if self.factorization == "tucker":
            s1 = _TuckerSpectralWeight(
                in_channels, self.out_channels, (self.modes1, self.modes2),
                rank=self.rank, scale=scale, name="tucker_1",
            )(band1)
            s2 = _TuckerSpectralWeight(
                in_channels, self.out_channels, (self.modes1, self.modes2),
                rank=self.rank, scale=scale, name="tucker_2",
            )(band2)
        elif self.factorization is None:
            # Real input -> rfftn, so axis 2 is halved by conjugate symmetry, but
            # axis 1 still has its wrapped-around negative modes — hence two
            # kernels: one for the low-frequency corner, one for the negative band.
            kernel_1_r = self.param(
                "kernel_1_r", _normal(scale),
                (in_channels, self.out_channels, self.modes1, self.modes2), jnp.float32)
            kernel_1_i = self.param(
                "kernel_1_i", _normal(scale),
                (in_channels, self.out_channels, self.modes1, self.modes2), jnp.float32)
            kernel_2_r = self.param(
                "kernel_2_r", _normal(scale),
                (in_channels, self.out_channels, self.modes1, self.modes2), jnp.float32)
            kernel_2_i = self.param(
                "kernel_2_i", _normal(scale),
                (in_channels, self.out_channels, self.modes1, self.modes2), jnp.float32)
            s1 = jnp.einsum("bijc,coij->bijo", band1, kernel_1_r + 1j * kernel_1_i)
            s2 = jnp.einsum("bijc,coij->bijo", band2, kernel_2_r + 1j * kernel_2_i)
        else:
            raise ValueError(f"Unknown factorization: {self.factorization!r}")

        out_ft = out_ft.at[:, :self.modes1, :self.modes2, :].set(s1)
        out_ft = out_ft.at[:, -self.modes1:, :self.modes2, :].set(s2)
        return jnp.fft.irfftn(out_ft, s=(height, width), axes=(1, 2))


class FourierStage(nn.Module):
    out_channels: int = 32
    modes1: int = 12
    modes2: int = 12
    activation: Callable = nn.gelu
    factorization: Optional[str] = None
    rank: float = 0.25

    @nn.compact
    def __call__(self, x):
        x_fourier = SpectralConv2d(
            self.out_channels, self.modes1, self.modes2,
            factorization=self.factorization, rank=self.rank,
        )(x)
        x_local = nn.Conv(self.out_channels, (1, 1))(x)   # pointwise skip path
        return self.activation(x_fourier + x_local)


class FNO2D(nn.Module):
    r"""Fourier Neural Operator for 2-D signals.

    modes1, modes2     : Fourier modes kept on each axis
    width              : channels the input is lifted to
    depth              : number of Fourier stages
    channels_last_proj : hidden width of the final 2-layer channel-wise MLP
    out_channels       : >1 for non-scalar (vector) fields
    padding            : only for non-periodic inputs; 0 for periodic domains
    factorization      : ``None`` (dense kernels) or ``"tucker"`` (TFNO)
    rank               : Tucker rank fraction (< 1.0) or explicit rank (>= 1)
    """
    modes1: int = 12
    modes2: int = 12
    width: int = 32
    depth: int = 4
    channels_last_proj: int = 128
    activation: Callable = nn.gelu
    out_channels: int = 1
    padding: int = 0
    factorization: Optional[str] = None
    rank: float = 0.25

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        grid = self.get_grid(x)
        x = jnp.concatenate([x, grid], axis=-1)
        x = nn.Dense(self.width)(x)

        if self.padding > 0:
            x = jnp.pad(x, ((0, 0), (0, self.padding), (0, self.padding), (0, 0)),
                       mode="constant")

        # Last stage is linear: not stated in Li et al. (2020), but matches the
        # authors' public FNO implementation.
        for depthnum in range(self.depth):
            activation = self.activation if depthnum < self.depth - 1 else (lambda z: z)
            x = FourierStage(
                self.width, self.modes1, self.modes2, activation,
                factorization=self.factorization, rank=self.rank,
            )(x)

        if self.padding > 0:
            x = x[:, :-self.padding, :-self.padding, :]

        x = nn.Dense(self.channels_last_proj)(x)
        x = self.activation(x)
        x = nn.Dense(self.out_channels)(x)
        return x

    @staticmethod
    def get_grid(x):
        x1 = jnp.linspace(0, 1, x.shape[1])
        x2 = jnp.linspace(0, 1, x.shape[2])
        x1, x2 = jnp.meshgrid(x1, x2, indexing="ij")
        grid = jnp.expand_dims(jnp.stack([x1, x2], axis=-1), 0)
        return jnp.repeat(grid, x.shape[0], axis=0)


# =============================================================================
#  FNO3D — 3-D Fourier Neural Operator (with optional Tucker factorization)
# =============================================================================

class SpectralConv3d(nn.Module):
    """3-D truncated-spectrum convolution across all four Fourier octant bands."""
    out_channels: int = 32
    modes1: int = 8
    modes2: int = 8
    modes3: int = 8
    factorization: Optional[str] = None
    rank: float = 0.25

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        in_channels = x.shape[-1]
        d1, d2, d3 = x.shape[1], x.shape[2], x.shape[3]
        scale = 1.0 / (in_channels * self.out_channels)

        assert self.modes1 <= d1 // 2 + 1
        assert self.modes2 <= d2 // 2 + 1
        assert self.modes3 <= d3 // 2 + 1

        x_ft = jnp.fft.rfftn(x, axes=(1, 2, 3))
        out_ft = jnp.zeros(
            (x.shape[0], x_ft.shape[1], x_ft.shape[2], x_ft.shape[3], self.out_channels),
            dtype=x_ft.dtype,
        )
        m1, m2, m3 = self.modes1, self.modes2, self.modes3
        bands = [
            x_ft[:, :m1, :m2, :m3, :],
            x_ft[:, -m1:, :m2, :m3, :],
            x_ft[:, :m1, -m2:, :m3, :],
            x_ft[:, -m1:, -m2:, :m3, :],
        ]
        if self.factorization == "tucker":
            outs = [
                _TuckerSpectralWeight(
                    in_channels, self.out_channels, (m1, m2, m3),
                    rank=self.rank, scale=scale, name=f"tucker_{idx}",
                )(band)
                for idx, band in enumerate(bands)
            ]
        elif self.factorization is None:
            outs = []
            for idx, band in enumerate(bands):
                kr = self.param(
                    f"kernel_{idx + 1}_r", _normal(scale),
                    (in_channels, self.out_channels, m1, m2, m3), jnp.float32,
                )
                ki = self.param(
                    f"kernel_{idx + 1}_i", _normal(scale),
                    (in_channels, self.out_channels, m1, m2, m3), jnp.float32,
                )
                outs.append(jnp.einsum("bijkc,coijk->bijko", band, kr + 1j * ki))
        else:
            raise ValueError(f"Unknown factorization: {self.factorization!r}")

        out_ft = out_ft.at[:, :m1, :m2, :m3, :].set(outs[0])
        out_ft = out_ft.at[:, -m1:, :m2, :m3, :].set(outs[1])
        out_ft = out_ft.at[:, :m1, -m2:, :m3, :].set(outs[2])
        out_ft = out_ft.at[:, -m1:, -m2:, :m3, :].set(outs[3])
        return jnp.fft.irfftn(out_ft, s=(d1, d2, d3), axes=(1, 2, 3))


class FourierStage3d(nn.Module):
    out_channels: int = 32
    modes1: int = 8
    modes2: int = 8
    modes3: int = 8
    activation: Callable = nn.gelu
    factorization: Optional[str] = None
    rank: float = 0.25

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x_fourier = SpectralConv3d(
            self.out_channels, self.modes1, self.modes2, self.modes3,
            factorization=self.factorization, rank=self.rank,
        )(x)
        x_local = nn.Conv(self.out_channels, (1, 1, 1))(x)
        return self.activation(x_fourier + x_local)


class FNO3D(nn.Module):
    """3-D Fourier Neural Operator for volumetric or 2-D+time grid mappings."""
    modes1: int = 8
    modes2: int = 8
    modes3: int = 8
    width: int = 24
    depth: int = 4
    channels_last_proj: int = 64
    activation: Callable = nn.gelu
    out_channels: int = 1
    padding: int = 0
    factorization: Optional[str] = None
    rank: float = 0.25

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = jnp.concatenate([x, self.get_grid(x)], axis=-1)
        x = nn.Dense(self.width)(x)

        if self.padding > 0:
            p = self.padding
            x = jnp.pad(x, ((0, 0), (0, p), (0, p), (0, p), (0, 0)), mode="constant")

        for stage in range(self.depth):
            act = self.activation if stage < self.depth - 1 else (lambda z: z)
            x = FourierStage3d(
                self.width, self.modes1, self.modes2, self.modes3, act,
                factorization=self.factorization, rank=self.rank,
            )(x)

        if self.padding > 0:
            p = self.padding
            x = x[:, :-p, :-p, :-p, :]

        x = nn.Dense(self.channels_last_proj)(x)
        x = self.activation(x)
        return nn.Dense(self.out_channels)(x)

    @staticmethod
    def get_grid(x: jnp.ndarray) -> jnp.ndarray:
        x1 = jnp.linspace(0, 1, x.shape[1])
        x2 = jnp.linspace(0, 1, x.shape[2])
        x3 = jnp.linspace(0, 1, x.shape[3])
        g1, g2, g3 = jnp.meshgrid(x1, x2, x3, indexing="ij")
        grid = jnp.expand_dims(jnp.stack([g1, g2, g3], axis=-1), 0)
        return jnp.repeat(grid, x.shape[0], axis=0)


# =============================================================================
#  DeepONet1D — branch/trunk operator
# =============================================================================

class DeepONet1D(nn.Module):
    """Classic DeepONet: ``s(u)(y) = branch(u) . trunk(y)``.

    Parameters
    ----------
    branch_layers : ``[m_in, h, h, ..., p]`` branch widths.  ``m_in`` is the
                    sensor count (the input function sampled at ``m`` fixed
                    locations; append e.g. a viscosity value as one extra
                    entry to condition on a PDE parameter).  ``p`` is the
                    latent (dot-product) dimension.
    trunk_layers  : ``[d_in, h, h, ..., p]`` trunk widths.  ``d_in`` is the
                    query-coordinate dimension (e.g. 2 for a packed ``(t, x)``
                    query).  ``p`` MUST equal the branch's.
    gated         : use :class:`underPINN.nn.mlp.GatedMLP` (the "modified
                    MLP" of Wang et al. — usually the strongest choice) for
                    both sub-networks, or the plain tanh
                    :class:`underPINN.nn.mlp.MLP` when ``False``.
    """

    branch_layers: Sequence[int]
    trunk_layers: Sequence[int]
    gated: bool = True
    out_dim: int = 1
    use_bias: bool = False

    @nn.compact
    def __call__(self, u: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        """u : (m_in,) sensor values;  y : (d_in,) query point.
        Returns a scalar when ``out_dim == 1``, or shape ``(out_dim,)``."""
        assert self.branch_layers[-1] == self.trunk_layers[-1], (
            "branch and trunk must share the same latent dim p "
            f"(got {self.branch_layers[-1]} vs {self.trunk_layers[-1]})")
        assert self.out_dim >= 1 and self.branch_layers[-1] % self.out_dim == 0, (
            f"latent dim {self.branch_layers[-1]} must be divisible by out_dim={self.out_dim}")
        Net = GatedMLP if self.gated else MLP
        B = Net(layers=list(self.branch_layers), name="branch")(u)   # (p,)
        T = Net(layers=list(self.trunk_layers), name="trunk")(y)     # (p,)
        if self.out_dim == 1:
            out = jnp.sum(B * T)                                      # scalar
            if self.use_bias:
                bias = self.param("bias", lambda k, s: jnp.zeros(s), (1,))
                out = out + bias[0]
            return out
        p_each = self.branch_layers[-1] // self.out_dim
        out = jnp.sum(B.reshape(self.out_dim, p_each) * T.reshape(self.out_dim, p_each), axis=-1)
        if self.use_bias:
            bias = self.param("bias", lambda k, s: jnp.zeros(s), (self.out_dim,))
            out = out + bias
        return out


# =============================================================================
#  PODDeepONet — Proper Orthogonal Decomposition DeepONet (Lu et al., CMAME 2022)
# =============================================================================

def compute_pod_basis(
    snapshots: np.ndarray,
    n_modes: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute an orthonormal POD basis via thin SVD of centered snapshots.

    Parameters
    ----------
    snapshots : ``(N_traj, N_pts)`` or ``(N_traj, *spatial)`` snapshot matrix.
    n_modes   : number of leading POD modes ``p`` to retain.

    Returns
    -------
    ``(mean, modes, explained_variance_ratio)`` where ``mean`` has shape
    ``(N_pts,)`` and ``modes`` has orthonormal columns ``(N_pts, p)``.
    """
    X = np.asarray(snapshots, dtype=np.float64)
    X2d = X.reshape(X.shape[0], -1)
    if n_modes < 1 or n_modes > min(X2d.shape):
        raise ValueError(f"n_modes={n_modes} out of range [1, {min(X2d.shape)}]")
    mean = np.mean(X2d, axis=0)
    centered = X2d - mean[None, :]
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    modes = vt[:n_modes].T
    s2 = s ** 2
    evr = s2[:n_modes] / max(float(np.sum(s2)), 1e-30)
    return mean.astype(np.float32), modes.astype(np.float32), evr.astype(np.float64)


class PODDeepONet(nn.Module):
    """POD-DeepONet: ``u(x) = mean(x) + modes(x) @ branch(u_0)``.

    Projects onto an empirical orthonormal spatial basis ``modes`` (works on
    both regular grids and unstructured/STL point clouds), optionally adding a
    learned trunk residual when ``trunk_layers`` is provided.
    """
    modes: Any
    branch_layers: Sequence[int]
    mean: Any = None
    out_dim: int = 1
    gated: bool = True
    use_bias: bool = True
    trunk_layers: Optional[Sequence[int]] = None

    @nn.compact
    def __call__(self, u: jnp.ndarray, coords: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        modes = jnp.asarray(self.modes)                        # (N_pts, p)
        p = modes.shape[1]
        expected_lat = p * self.out_dim
        assert self.branch_layers[-1] == expected_lat, (
            f"PODDeepONet expects branch_layers[-1] == {expected_lat} "
            f"(p={p} * out_dim={self.out_dim}), got {self.branch_layers[-1]}"
        )
        Net = GatedMLP if self.gated else MLP
        single = (u.ndim == 1)
        u_in = u[None, :] if single else u                     # (B, m_in)
        coeffs = Net(layers=list(self.branch_layers), name="branch")(u_in)  # (B, out_dim * p)
        coeffs = coeffs.reshape(u_in.shape[0], self.out_dim, p)
        # (B, N_pts, out_dim)
        out = jnp.einsum("bop,np->bno", coeffs, modes)
        if self.mean is not None:
            m = jnp.asarray(self.mean)
            if m.ndim == 1:
                m = m[:, None]
            out = out + m[None, :, :]
        if self.use_bias:
            b = self.param("bias", lambda k, s: jnp.zeros(s), (self.out_dim,))
            out = out + b[None, None, :]
        if self.trunk_layers is not None and coords is not None:
            t_feat = Net(layers=list(self.trunk_layers), name="trunk")(coords)  # (N_pts, lat)
            t_feat = t_feat.reshape(coords.shape[0], self.out_dim, -1)
            c_res = Net(layers=[u_in.shape[-1], *self.branch_layers[1:-1], t_feat.shape[-1] * self.out_dim],
                        name="res_branch")(u_in)
            c_res = c_res.reshape(u_in.shape[0], self.out_dim, t_feat.shape[-1])
            out = out + jnp.einsum("bok,nok->bno", c_res, t_feat)
        if self.out_dim == 1:
            out = out[..., 0]
        return out[0] if single else out


# =============================================================================
#  CVit — Continuous Vision Transformer for Operator Learning
#  Wang et al., ICLR 2025 (https://arxiv.org/abs/2405.13998)
# =============================================================================

def _get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = jnp.arange(embed_dim // 2, dtype=jnp.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000 ** omega                        # (D/2,)

    pos = pos.reshape(-1)                               # (M,)
    out = jnp.einsum("m,d->md", pos, omega)             # (M, D/2)
    return jnp.concatenate([jnp.sin(out), jnp.cos(out)], axis=1)  # (M, D)


def _get_1d_sincos_pos_embed(embed_dim, length):
    return jnp.expand_dims(
        _get_1d_sincos_pos_embed_from_grid(
            embed_dim, jnp.arange(length, dtype=jnp.float32)),
        0)


def _get_2d_sincos_pos_embed(embed_dim, grid_size):
    def _from_grid(embed_dim, grid):
        assert embed_dim % 2 == 0
        emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
        emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
        return jnp.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)

    grid_h = jnp.arange(grid_size[0], dtype=jnp.float32)
    grid_w = jnp.arange(grid_size[1], dtype=jnp.float32)
    grid = jnp.meshgrid(grid_w, grid_h, indexing="ij")
    grid = jnp.stack(grid, axis=0).reshape([2, 1, grid_size[0], grid_size[1]])
    pos_embed = _from_grid(embed_dim, grid)
    return jnp.expand_dims(pos_embed, 0)


class _PatchEmbed(nn.Module):
    patch_size: tuple = (1, 16, 16)
    emb_dim: int = 768
    use_norm: bool = False
    kernel_init: Callable = xavier_uniform()
    layer_norm_eps: float = 1e-5

    @nn.compact
    def __call__(self, x):
        b, t, h, w, c = x.shape
        x = nn.Conv(
            self.emb_dim,
            (self.patch_size[0], self.patch_size[1], self.patch_size[2]),
            strides=(self.patch_size[0], self.patch_size[1], self.patch_size[2]),
            kernel_init=self.kernel_init, name="proj")(x)
        num_patches = (t // self.patch_size[0],
                      h // self.patch_size[1],
                      w // self.patch_size[2])
        x = jnp.reshape(x, (b, num_patches[0],
                            num_patches[1] * num_patches[2], self.emb_dim))
        if self.use_norm:
            x = nn.LayerNorm(name="norm", epsilon=self.layer_norm_eps)(x)
        return x


class _MlpBlock(nn.Module):
    dim: int = 256
    out_dim: int = 256
    kernel_init: Callable = xavier_uniform()

    @nn.compact
    def __call__(self, inputs):
        x = nn.Dense(self.dim, kernel_init=self.kernel_init)(inputs)
        x = nn.gelu(x)
        return nn.Dense(self.out_dim, kernel_init=self.kernel_init)(x)


class _SelfAttnBlock(nn.Module):
    num_heads: int
    emb_dim: int
    mlp_ratio: int
    layer_norm_eps: float = 1e-5

    @nn.compact
    def __call__(self, inputs):
        x = nn.LayerNorm(epsilon=self.layer_norm_eps)(inputs)
        x = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads, qkv_features=self.emb_dim)(x, x)
        x = x + inputs
        y = nn.LayerNorm(epsilon=self.layer_norm_eps)(x)
        y = _MlpBlock(self.emb_dim * self.mlp_ratio, self.emb_dim)(y)
        return x + y


class _CrossAttnBlock(nn.Module):
    num_heads: int
    emb_dim: int
    mlp_ratio: int
    layer_norm_eps: float = 1e-5

    @nn.compact
    def __call__(self, q_inputs, kv_inputs):
        q = nn.LayerNorm(epsilon=self.layer_norm_eps)(q_inputs)
        kv = nn.LayerNorm(epsilon=self.layer_norm_eps)(kv_inputs)
        x = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads, qkv_features=self.emb_dim)(q, kv)
        x = x + q_inputs
        y = nn.LayerNorm(epsilon=self.layer_norm_eps)(x)
        y = _MlpBlock(self.emb_dim * self.mlp_ratio, self.emb_dim)(y)
        return x + y


class _TimeAggregation(nn.Module):
    emb_dim: int
    depth: int
    num_heads: int = 8
    num_latents: int = 64
    mlp_ratio: int = 1
    layer_norm_eps: float = 1e-5

    @nn.compact
    def __call__(self, x):                          # (B, T, S, D) → (B, T', S, D)
        latents = self.param("latents", _jax_normal(),
                             (self.num_latents, self.emb_dim))
        latents = repeat(latents, "t d -> b s t d", b=x.shape[0], s=x.shape[2])
        x = rearrange(x, "b t s d -> b s t d")
        for _ in range(self.depth):
            latents = _CrossAttnBlock(
                self.num_heads, self.emb_dim, self.mlp_ratio,
                self.layer_norm_eps)(latents, x)
        return rearrange(latents, "b s t d -> b t s d")


class _Mlp(nn.Module):
    num_layers: int
    hidden_dim: int
    out_dim: int
    kernel_init: Callable = xavier_uniform()
    layer_norm_eps: float = 1e-5

    @nn.compact
    def __call__(self, inputs):
        x = inputs
        for _ in range(self.num_layers):
            y = nn.Dense(self.hidden_dim, kernel_init=self.kernel_init)(x)
            y = nn.gelu(y)
            x = x + y
            x = nn.LayerNorm(epsilon=self.layer_norm_eps)(x)
        return nn.Dense(self.out_dim)(x)


class _Encoder(nn.Module):
    patch_size: tuple = (1, 16, 16)
    emb_dim: int = 256
    depth: int = 3
    num_heads: int = 8
    mlp_ratio: int = 1
    layer_norm_eps: float = 1e-5

    @nn.compact
    def __call__(self, x):
        b, t, h, w, c = x.shape
        x = _PatchEmbed(self.patch_size, self.emb_dim)(x)

        t_emb = self.variable("pos_emb", "enc_t_emb", _get_1d_sincos_pos_embed,
                              self.emb_dim, t // self.patch_size[0])
        s_emb = self.variable("pos_emb", "enc_s_emb", _get_2d_sincos_pos_embed,
                              self.emb_dim,
                              (h // self.patch_size[1], w // self.patch_size[2]))
        x = x + t_emb.value[:, :, jnp.newaxis, :] + s_emb.value[:, jnp.newaxis, :, :]

        x = _TimeAggregation(
            num_latents=1, emb_dim=self.emb_dim, depth=2,
            num_heads=self.num_heads, mlp_ratio=self.mlp_ratio,
            layer_norm_eps=self.layer_norm_eps)(x)

        x = nn.LayerNorm(epsilon=self.layer_norm_eps)(x)
        x = rearrange(x, "b t s d -> b (t s) d")

        for _ in range(self.depth):
            x = _SelfAttnBlock(self.num_heads, self.emb_dim, self.mlp_ratio,
                              self.layer_norm_eps)(x)
        return x


class _FourierEmbs(nn.Module):
    embed_scale: float
    embed_dim: int

    @nn.compact
    def __call__(self, x):
        kernel = self.param("kernel", _jax_normal(self.embed_scale),
                            (x.shape[-1], self.embed_dim // 2))
        return jnp.concatenate(
            [jnp.cos(jnp.dot(x, kernel)), jnp.sin(jnp.dot(x, kernel))], axis=-1)


class CVit(nn.Module):
    """Continuous Vision Transformer for Operator Learning.

    Encodes an input function sampled on a ``(T, H, W, C)`` space-time grid
    into latent tokens (patch embed → time-aggregation → self-attention),
    then decodes at arbitrary continuous query coordinates via a
    cross-attention decoder — so, unlike FNO, queries need not lie on a fixed
    grid.

    Parameters
    ----------
    patch_size     : (t, h, w) patch stride for the input grid.
    grid_size      : (n_x, n_y) reference grid used by the "grid" coordinate
                     embedding (a soft lookup into learned per-grid-point
                     latents; ignored for "fourier"/"mlp" embeddings).
    latent_dim     : width of the per-grid-point latents ("grid" embedding only).
    emb_dim        : encoder token width.
    depth          : number of self-attention encoder blocks.
    num_heads      : encoder attention heads.
    dec_emb_dim    : decoder (cross-attention) token width.
    dec_num_heads  : decoder attention heads.
    dec_depth      : number of cross-attention decoder blocks.
    num_mlp_layers : residual MLP layers in the final decode head.
    mlp_ratio      : hidden-width multiplier for the block MLPs.
    out_dim        : number of output channels.
    eps            : softmax temperature (inverse) for the "grid" embedding's
                     Gaussian-kernel lookup.
    embedding_type : "grid" | "fourier" | "mlp" — how the query coordinates
                     are embedded before the cross-attention decoder.
                     "fourier" is unconditionally stable; "grid" requires
                     query coordinates to lie on the reference grid closely
                     enough that the Gaussian lookup doesn't degenerate.
    """
    patch_size: tuple = (1, 16, 16)
    grid_size: tuple = (128, 128)
    latent_dim: int = 256
    emb_dim: int = 256
    depth: int = 3
    num_heads: int = 8
    dec_emb_dim: int = 256
    dec_num_heads: int = 8
    dec_depth: int = 1
    num_mlp_layers: int = 1
    mlp_ratio: int = 1
    out_dim: int = 1
    eps: float = 1e5
    layer_norm_eps: float = 1e-5
    embedding_type: str = "grid"

    def setup(self):
        if self.embedding_type == "grid":
            n_x, n_y = self.grid_size
            x = jnp.linspace(0, 1, n_x)
            y = jnp.linspace(0, 1, n_y)
            xx, yy = jnp.meshgrid(x, y, indexing="ij")
            self.grid = jnp.hstack([xx.flatten()[:, None], yy.flatten()[:, None]])
            self.latents = self.param("latents", _jax_normal(),
                                      (n_x * n_y, self.latent_dim))

    @nn.compact
    def __call__(self, x, coords):
        b, t, h, w, c = x.shape

        # ── coordinate embedding ──────────────────────────────────────────
        if self.embedding_type == "grid":
            d2 = ((coords[:, jnp.newaxis, :] - self.grid[jnp.newaxis, :, :]) ** 2
                 ).sum(axis=2)
            w_ = jnp.exp(-self.eps * d2)
            w_ = w_ / w_.sum(axis=1, keepdims=True)
            coords = jnp.einsum("ic,pi->pc", self.latents, w_)
            coords = nn.Dense(self.dec_emb_dim)(coords)
            coords = nn.LayerNorm(epsilon=self.layer_norm_eps)(coords)
        elif self.embedding_type == "fourier":
            coords = _FourierEmbs(embed_scale=2 * jnp.pi,
                                  embed_dim=self.dec_emb_dim)(coords)
        elif self.embedding_type == "mlp":
            coords = _MlpBlock(self.dec_emb_dim, self.dec_emb_dim)(coords)
            coords = nn.LayerNorm(epsilon=self.layer_norm_eps)(coords)
        else:
            raise ValueError(f"Unknown embedding_type: {self.embedding_type!r}")

        coords = einops.repeat(coords, "n d -> b n d", b=b)

        # ── encoder ─────────────────────────────────────────────────────────
        x = _Encoder(self.patch_size, self.emb_dim, self.depth,
                    self.num_heads, self.mlp_ratio, self.layer_norm_eps)(x)
        x = nn.LayerNorm(epsilon=self.layer_norm_eps)(x)
        x = nn.Dense(self.dec_emb_dim)(x)

        # ── cross-attention decoder ─────────────────────────────────────────
        for _ in range(self.dec_depth):
            coords = _CrossAttnBlock(
                self.dec_num_heads, self.dec_emb_dim, self.mlp_ratio,
                self.layer_norm_eps)(coords, x)

        x = nn.LayerNorm(epsilon=self.layer_norm_eps)(coords)
        return _Mlp(self.num_mlp_layers, self.dec_emb_dim, self.out_dim,
                   layer_norm_eps=self.layer_norm_eps)(x)   # (B, N_query, out_dim)


def cvit_grid_predict(model: CVit, params, x_seq: jnp.ndarray,
                      u_prev: jnp.ndarray, delta_scale: float) -> jnp.ndarray:
    """Query a CVit model on its own input grid and reshape back to a grid.

    CVit decodes at arbitrary continuous coordinates, but a PINO-style grid
    finite-difference residual needs values *on* a grid — so this queries
    every grid point once and reshapes the flat output back to ``(Nx, Ny)``,
    letting the same :class:`underPINN.pde.burgers_grid.BurgersGrid2D` used
    for FNO2D also serve CVit.

    Also applies the scaled-increment trick (``u_pred = u_prev +
    delta_scale * raw``): predicting the *increment* from the last history
    frame rather than the raw field is what makes CViT rollout accurate in
    practice (the difference between a ~1% and a ~99% relative L2 error).

    Parameters
    ----------
    x_seq       : ``(batch, T, Nx, Ny, C)`` input history window.
    u_prev      : ``(batch, Nx, Ny)`` last history frame (the increment base).
    delta_scale : normalizing scale for the predicted increment, typically
                  ``std(u_next - u_prev)`` over the training set.

    Returns
    -------
    ``(batch, Nx, Ny, 1)`` prediction grid.
    """
    b, _t, nx, ny, _c = x_seq.shape
    xs = jnp.linspace(0.0, 1.0, nx)
    ys = jnp.linspace(0.0, 1.0, ny)
    xx, yy = jnp.meshgrid(xs, ys, indexing="ij")
    coords = jnp.stack([xx.ravel(), yy.ravel()], axis=-1)      # (Nx*Ny, 2)
    raw = model.apply(params, x_seq, coords)                    # (b, Nx*Ny, out_dim)
    raw = raw.reshape(b, nx, ny, -1)
    base = u_prev[..., None] if u_prev.ndim == 3 else u_prev
    return base + delta_scale * raw
