"""Fast, AD-friendly attention and gating blocks for PINN & FBPINN layers."""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import linen as nn

from .embeddings import FourierEmbed


def _resolve_heads(dim: int, hidden: int, num_heads: int) -> int:
    """Return the largest head count in ``1..max(1, num_heads)`` dividing both widths."""
    h = max(1, int(num_heads))
    while h > 1 and (dim % h != 0 or hidden % h != 0):
        h -= 1
    return h


def _mix_heads(U: jnp.ndarray, V: jnp.ndarray, p: jnp.ndarray,
               lead: tuple, num_heads: int, head_dim: int, dim: int) -> jnp.ndarray:
    """Apply per-head affine/convex interpolation ``(1 - p) * U + p * V`` and flatten."""
    U_h = U.reshape(*lead, num_heads, head_dim)
    V_h = V.reshape(*lead, num_heads, head_dim)
    p_h = p[..., None] if p.ndim == U_h.ndim - 1 else p
    return ((1.0 - p_h) * U_h + p_h * V_h).reshape(*lead, dim)


class AdditiveAttention(nn.Module):
    """Multi-head Bahdanau additive attention between dual encoder gates ``(U, V)``.

    Uses the exact 2-key softmax identity ``softmax([s_u, s_v])_1 = sigmoid(s_v - s_u)``
    with a single shared query projection ``W1(x)`` and a smooth bounded convex
    residual by default (avoiding ``LayerNorm`` and per-layer ``FourierEmbed``
    higher-order AD blowup).
    """
    dim: int
    hidden: int = 32
    num_heads: int = 4
    num_freq: int = 3
    use_fourier: bool = False
    use_norm: bool = False

    def setup(self):
        self.eff_heads = _resolve_heads(self.dim, self.dim, self.num_heads)
        self.head_dim = self.dim // self.eff_heads
        if self.use_fourier:
            self.embed = FourierEmbed(self.dim, self.num_freq)
        self.W1 = nn.Dense(self.hidden)
        # W2 and v omit redundant biases: b_W2 merges into b_W1, and b_v cancels in s_v - s_u
        self.W2 = nn.Dense(self.hidden, use_bias=False)
        self.v = nn.Dense(self.eff_heads, use_bias=False)
        if self.use_norm:
            self.norm = nn.LayerNorm()
        else:
            self.alpha_logit = self.param("alpha_logit", nn.initializers.zeros, (self.dim,))

    def __call__(self, x, U, V):
        lead = x.shape[:-1]
        if self.use_fourier:
            x_e, U_e, V_e = self.embed(x), self.embed(U), self.embed(V)
        else:
            x_e, U_e, V_e = x, U, V

        hx = self.W1(x_e)
        s_u = self.v(nn.tanh(hx + self.W2(U_e)))
        s_v = self.v(nn.tanh(hx + self.W2(V_e)))
        p = jax.nn.sigmoid(s_v - s_u)

        out = _mix_heads(U, V, p, lead, self.eff_heads, self.head_dim, self.dim)
        if self.use_norm:
            return self.norm(out + x)
        alpha = jax.nn.sigmoid(self.alpha_logit)
        return (1.0 - alpha) * x + alpha * out


class DotProductAttention(nn.Module):
    """Multi-head scaled dot-product attention over dual encoder gates ``(U, V)``.

    Exploits the 2-key algebraic identity ``softmax([q·k_U, q·k_V])_1 = sigmoid(q·W_k(V-U))``
    (where key biases cancel) and applies the value projection ``v`` after per-head mixing
    (algebraically exact for ``num_heads=1`` and a shared cross-head output projection
    for ``num_heads > 1``), halving key and value projections per point.
    """
    dim: int
    num_heads: int = 4
    use_norm: bool = False

    def setup(self):
        self.eff_heads = _resolve_heads(self.dim, self.dim, self.num_heads)
        self.head_dim = self.dim // self.eff_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Dense(self.dim)
        self.k = nn.Dense(self.dim, use_bias=False)
        self.v = nn.Dense(self.dim)
        if self.use_norm:
            self.norm = nn.LayerNorm()
        else:
            self.alpha_logit = self.param("alpha_logit", nn.initializers.zeros, (self.dim,))

    def __call__(self, x, U, V):
        lead = x.shape[:-1]
        q = self.q(x).reshape(*lead, self.eff_heads, self.head_dim)
        k_delta = self.k(V - U).reshape(*lead, self.eff_heads, self.head_dim)
        p = jax.nn.sigmoid(jnp.sum(q * k_delta, axis=-1) * self.scale)

        mixed = _mix_heads(U, V, p, lead, self.eff_heads, self.head_dim, self.dim)
        out = self.v(mixed)
        if self.use_norm:
            return self.norm(out + x)
        alpha = jax.nn.sigmoid(self.alpha_logit)
        return (1.0 - alpha) * x + alpha * out


class SimpleGate(nn.Module):
    """
    Convex gating:  out = (1 - h) * U + h * V
    where h is the input (assumed to be a Tanh output).
    """
    dim: int  # Unused, kept for API compatibility

    def setup(self):
        pass

    def __call__(self, x, U, V):
        # x is the output of the layer (Tanh activation), so it is in (-1, 1)
        return (1.0 - x) * U + x * V


class HybridAttention(nn.Module):
    """Fused multi-head bilinear + nonlinear hybrid attention with convex residual.

    Projects ``x`` and ``V - U`` once into a compact ``eff_hidden`` key space split
    across ``eff_heads`` heads, combines scaled dot-product logits ``s_dot`` and
    antisymmetric additive logits ``s_add`` via a learned per-head blend ``beta``
    into an attention probability ``p = sigmoid(s_hyb)``, and modulates the full-rank
    modified-MLP gate ``g = x_h + (2p - 1)`` with a smooth ``C^inf`` convex skip
    connection ``(1 - alpha) * x + alpha * m``.
    """
    dim: int
    hidden: int = 32
    num_heads: int = 4
    dynamic_blend: bool = False

    def setup(self):
        self.eff_hidden = min(self.hidden, self.dim)
        self.eff_heads = _resolve_heads(self.dim, self.eff_hidden, self.num_heads)
        self.head_dim = self.dim // self.eff_heads
        self.key_dim = self.eff_hidden // self.eff_heads
        self.scale = self.key_dim ** -0.5

        self.q_proj = nn.Dense(self.eff_hidden)
        self.k_proj = nn.Dense(self.eff_hidden, use_bias=False)
        self.w_add = self.param(
            "w_add",
            nn.initializers.variance_scaling(
                1.0, "fan_in", "truncated_normal", in_axis=-1, out_axis=-2
            ),
            (self.eff_heads, self.key_dim),
        )
        if self.dynamic_blend:
            self.blend_proj = nn.Dense(self.eff_heads)
        else:
            self.blend_logit = self.param(
                "blend_logit", nn.initializers.zeros, (self.eff_heads,)
            )
        self.alpha_logit = self.param("alpha_logit", nn.initializers.zeros, (self.dim,))

    def __call__(self, x, U, V):
        lead = x.shape[:-1]
        H, dh, dk = self.eff_heads, self.head_dim, self.key_dim

        q = self.q_proj(x).reshape(*lead, H, dk)
        k = self.k_proj(V - U).reshape(*lead, H, dk)

        s_dot = jnp.sum(q * k, axis=-1) * self.scale
        s_add = 0.5 * jnp.sum(self.w_add * (jnp.tanh(q + k) - jnp.tanh(q - k)), axis=-1)

        beta = jax.nn.sigmoid(
            self.blend_proj(x) if self.dynamic_blend else self.blend_logit
        )
        p = jax.nn.sigmoid(beta * s_dot + (1.0 - beta) * s_add)

        x_h = x.reshape(*lead, H, dh)
        g = x_h + (2.0 * p[..., None] - 1.0)
        m = _mix_heads(U, V, g, lead, H, dh, self.dim)

        alpha = jax.nn.sigmoid(self.alpha_logit)
        return (1.0 - alpha) * x + alpha * m


_ATTENTION_REGISTRY = {
    "simple_gate": SimpleGate,
    "simplegate": SimpleGate,
    "gate": SimpleGate,
    "hybrid_attention": HybridAttention,
    "hybridattention": HybridAttention,
    "hybrid": HybridAttention,
    "additive_attention": AdditiveAttention,
    "additiveattention": AdditiveAttention,
    "additive": AdditiveAttention,
    "dot_product_attention": DotProductAttention,
    "dotproductattention": DotProductAttention,
    "dot_product": DotProductAttention,
    "dot": DotProductAttention,
}


def get_attention(spec):
    """Resolve an attention class from a string name or return a callable as-is."""
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key not in _ATTENTION_REGISTRY:
            supported = sorted(_ATTENTION_REGISTRY.keys())
            raise ValueError(
                f"Unknown attention '{spec}'; supported names: {supported}"
            )
        return _ATTENTION_REGISTRY[key]
    if callable(spec):
        return spec
    raise TypeError(f"Expected callable or attention name string, got {type(spec).__name__}")
