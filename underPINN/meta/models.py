"""Equation-specific meta-model architectures (FiLM-modulated neural fields)."""
from __future__ import annotations

from typing import Any, Tuple

import jax
import jax.numpy as jnp
from flax import linen as nn


class ConditionEncoder(nn.Module):
    """MLP encoder mapping a PDE condition vector ``c`` to a latent code ``z``."""
    latent_dim: int = 32
    hidden: int = 128
    depth: int = 2

    @nn.compact
    def __call__(self, c: jnp.ndarray) -> jnp.ndarray:
        h = c
        for _ in range(self.depth):
            h = nn.tanh(nn.Dense(self.hidden)(h))
        return nn.Dense(self.latent_dim)(h)


class FiLMBackbone(nn.Module):
    """Harmonic-embedded MLP modulated by a latent code ``z`` via FiLM layers.

    Because ``z`` is independent of the query coordinate ``xt``, higher-order
    automatic differentiation with respect to ``xt`` stays as fast as a plain MLP.
    FiLM projections are zero-initialized so modulation starts at the identity.
    """
    width: int = 64
    depth: int = 4
    out_dim: int = 1
    num_freq: int = 4

    @nn.compact
    def __call__(self, xt: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
        lead = xt.shape[:-1]
        if self.num_freq > 0:
            freqs = jnp.arange(1, self.num_freq + 1, dtype=xt.dtype)
            angles = 2.0 * jnp.pi * xt[..., None] * freqs
            sin = jnp.sin(angles).reshape(*lead, -1)
            cos = jnp.cos(angles).reshape(*lead, -1)
            h = jnp.concatenate([xt, sin, cos], axis=-1)
        else:
            h = xt

        for _ in range(self.depth):
            h = nn.Dense(self.width)(h)
            gb = nn.Dense(
                2 * self.width,
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
            )(z)
            gamma, beta = jnp.split(gb, 2, axis=-1)
            if gamma.ndim > 1:
                while gamma.ndim < h.ndim:
                    gamma = jnp.expand_dims(gamma, axis=-2)
                    beta = jnp.expand_dims(beta, axis=-2)
            h = nn.tanh((1.0 + gamma) * h + beta)

        return nn.Dense(self.out_dim)(h)


class EquationMetaModel(nn.Module):
    """Joint condition encoder and FiLM-modulated coordinate decoder for one PDE."""
    latent_dim: int = 32
    enc_hidden: int = 128
    enc_depth: int = 2
    width: int = 64
    depth: int = 4
    out_dim: int = 1
    num_freq: int = 4

    def setup(self):
        self.encoder = ConditionEncoder(
            latent_dim=self.latent_dim,
            hidden=self.enc_hidden,
            depth=self.enc_depth,
        )
        self.backbone = FiLMBackbone(
            width=self.width,
            depth=self.depth,
            out_dim=self.out_dim,
            num_freq=self.num_freq,
        )

    def encode(self, c: jnp.ndarray) -> jnp.ndarray:
        """Encode condition vector ``c`` into latent code ``z``."""
        return self.encoder(c)

    def decode(self, xt: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
        """Evaluate solution field at coordinates ``xt`` conditioned on ``z``."""
        return self.backbone(xt, z)

    def __call__(self, xt: jnp.ndarray, c: jnp.ndarray) -> jnp.ndarray:
        """Zero-shot operator forward pass: ``xt, c -> u(xt)``."""
        return self.decode(xt, self.encode(c))


class ResidualCorrectedModel(nn.Module):
    """Stage-3 warm-started PINN: ``u(xt) = f_theta(xt, z*) + delta_psi(xt)``.

    Freezes ``meta_params`` and ``z_star`` via ``stop_gradient`` while keeping
    ``xt`` fully differentiable for PDE residuals. The final layer of ``delta``
    is zero-initialized so ``u(xt) == f_theta(xt, z*)`` exactly at step 0.
    """
    meta_model: EquationMetaModel
    meta_params: Any
    z_star: jnp.ndarray
    delta_layers: Tuple[int, ...] = (64, 64, 1)
    delta_num_freq: int = 0

    @nn.compact
    def __call__(self, xt: jnp.ndarray) -> jnp.ndarray:
        u_base = self.meta_model.apply(
            jax.lax.stop_gradient(self.meta_params),
            xt,
            jax.lax.stop_gradient(self.z_star),
            method=self.meta_model.decode,
        )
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
        )(h)
        return u_base + delta


class MixtureOfChartsBackbone(nn.Module):
    """Characteristic-Tropical Mixture-of-Smooth-Charts FiLM backbone.

    Generalizes scalar Hopf-Lax ``logsumexp`` to vector conservation laws without
    a scalar potential:

        u(xt; z) = sum_{m=1}^{M} softmax_m(-s_m(xt; z) / tau) * u_m(xt; z)

    Each gating potential combines a latent-conditioned affine characteristic
    hyperplane ``w_m(z) · xt + b_m(z)`` with a zero-initialized smooth nonlinear
    correction ``ds_m(xt, z)``. Each chart state combines a constant state
    ``u0_m(z)`` with a smooth intra-chart correction ``du_m(xt, z)``.
    """
    width: int = 64
    depth: int = 3
    out_dim: int = 3
    num_charts: int = 6
    num_freq: int = 2
    tau: float = 0.08

    @nn.compact
    def __call__(
        self,
        xt: jnp.ndarray,
        z: jnp.ndarray,
        return_parts: bool = False,
    ):
        lead = xt.shape[:-1]
        in_dim = xt.shape[-1]

        gate_lin = nn.Dense(
            self.num_charts * (in_dim + 1),
            kernel_init=nn.initializers.normal(0.05),
            bias_init=nn.initializers.zeros,
        )(z).reshape(*z.shape[:-1], self.num_charts, in_dim + 1)
        w_aff = gate_lin[..., :in_dim]
        b_aff = gate_lin[..., in_dim]
        if w_aff.ndim > 2:
            s_aff = jnp.einsum("...d,...md->...m", xt, w_aff) + b_aff
        else:
            s_aff = jnp.einsum("...d,md->...m", xt, w_aff) + b_aff

        u_base = nn.Dense(self.num_charts * self.out_dim)(z).reshape(
            *z.shape[:-1], self.num_charts, self.out_dim
        )
        if u_base.ndim > 2:
            while u_base.ndim < len(lead) + 2:
                u_base = jnp.expand_dims(u_base, axis=-3)

        if self.num_freq > 0:
            freqs = jnp.arange(1, self.num_freq + 1, dtype=xt.dtype)
            angles = 2.0 * jnp.pi * xt[..., None] * freqs
            sin = jnp.sin(angles).reshape(*lead, -1)
            cos = jnp.cos(angles).reshape(*lead, -1)
            h = jnp.concatenate([xt, sin, cos], axis=-1)
        else:
            h = xt

        for _ in range(self.depth):
            h = nn.Dense(self.width)(h)
            gb = nn.Dense(
                2 * self.width,
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
            )(z)
            gamma, beta = jnp.split(gb, 2, axis=-1)
            if gamma.ndim > 1:
                while gamma.ndim < h.ndim:
                    gamma = jnp.expand_dims(gamma, axis=-2)
                    beta = jnp.expand_dims(beta, axis=-2)
            h = nn.tanh((1.0 + gamma) * h + beta)

        ds = nn.Dense(
            self.num_charts,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )(h)
        du = nn.Dense(
            self.num_charts * self.out_dim,
            kernel_init=nn.initializers.normal(0.02),
            bias_init=nn.initializers.zeros,
        )(h).reshape(*lead, self.num_charts, self.out_dim)

        s = s_aff + ds
        vals = u_base + du
        if return_parts:
            return s, vals
        w = jax.nn.softmax(-s / self.tau, axis=-1)
        return jnp.sum(w[..., None] * vals, axis=-2)


class MixtureOfChartsMetaModel(nn.Module):
    """Joint condition encoder and Mixture-of-Smooth-Charts decoder for vector PDEs."""
    latent_dim: int = 16
    enc_hidden: int = 64
    enc_depth: int = 2
    width: int = 64
    depth: int = 3
    out_dim: int = 3
    num_charts: int = 6
    num_freq: int = 2
    tau: float = 0.08

    def setup(self):
        self.encoder = ConditionEncoder(
            latent_dim=self.latent_dim,
            hidden=self.enc_hidden,
            depth=self.enc_depth,
        )
        self.backbone = MixtureOfChartsBackbone(
            width=self.width,
            depth=self.depth,
            out_dim=self.out_dim,
            num_charts=self.num_charts,
            num_freq=self.num_freq,
            tau=self.tau,
        )

    def encode(self, c: jnp.ndarray) -> jnp.ndarray:
        """Encode condition vector ``c`` into latent code ``z``."""
        return self.encoder(c)

    def decode(self, xt: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
        """Evaluate mixed vector field at coordinates ``xt`` conditioned on ``z``."""
        return self.backbone(xt, z)

    def decode_parts(
        self, xt: jnp.ndarray, z: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Return raw gating potentials ``s`` and chart fields ``vals``."""
        return self.backbone(xt, z, return_parts=True)

    def chart_weights(self, xt: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
        """Return softmax chart activation weights ``pi_m(xt; z)``."""
        s, _ = self.backbone(xt, z, return_parts=True)
        return jax.nn.softmax(-s / self.tau, axis=-1)

    def __call__(self, xt: jnp.ndarray, c: jnp.ndarray) -> jnp.ndarray:
        """Zero-shot operator forward pass: ``xt, c -> u(xt)``."""
        return self.decode(xt, self.encode(c))


class MixtureOfChartsResidualModel(nn.Module):
    """Stage-3 warm-started PINN refining gating potentials and chart states.

    Computes ``u(xt) = sum_m softmax_m(-(s0_m + ds_m) / tau) * (v0_m + dv_m)``
    with zero-initialized ``ds`` and ``dv`` so step 0 matches Stage 2 identically
    while allowing wave-front shifts without smearing discontinuities.
    """
    meta_model: MixtureOfChartsMetaModel
    meta_params: Any
    z_star: jnp.ndarray
    width: int = 64
    depth: int = 3
    num_freq: int = 2

    @nn.compact
    def __call__(self, xt: jnp.ndarray) -> jnp.ndarray:
        s0, v0 = self.meta_model.apply(
            jax.lax.stop_gradient(self.meta_params),
            xt,
            jax.lax.stop_gradient(self.z_star),
            method=self.meta_model.decode_parts,
        )
        lead = xt.shape[:-1]
        n_charts, n_out = v0.shape[-2], v0.shape[-1]

        if self.num_freq > 0:
            freqs = jnp.arange(1, self.num_freq + 1, dtype=xt.dtype)
            angles = 2.0 * jnp.pi * xt[..., None] * freqs
            sin = jnp.sin(angles).reshape(*lead, -1)
            cos = jnp.cos(angles).reshape(*lead, -1)
            h_in = jnp.concatenate([xt, sin, cos], axis=-1)
        else:
            h_in = xt

        h = nn.tanh(nn.Dense(self.width)(h_in))
        for _ in range(max(self.depth - 1, 0)):
            h = h + 0.5 * nn.tanh(nn.Dense(self.width)(h))

        ds = nn.Dense(
            n_charts,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )(h)
        dv = nn.Dense(
            n_charts * n_out,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
        )(h).reshape(*lead, n_charts, n_out)

        w = jax.nn.softmax(-(s0 + ds) / self.meta_model.tau, axis=-1)
        return jnp.sum(w[..., None] * (v0 + dv), axis=-2)
