"""Unit, mathematical-identity, and CPU scalability tests for attention layers."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
import pytest

from underPINN.nn import (
    AdditiveAttention,
    DotProductAttention,
    FBPINN,
    HybridAttention,
    SimpleGate,
    StackedFBPINN,
    SubdomainNetwork,
    get_attention,
)


def test_get_attention_registry_and_errors():
    """Registry resolves string aliases, passes callables, and guards bad widths."""
    assert get_attention("simple_gate") is SimpleGate
    assert get_attention("SimpleGate") is SimpleGate
    assert get_attention("hybrid_attention") is HybridAttention
    assert get_attention("hybrid") is HybridAttention
    assert get_attention("additive_attention") is AdditiveAttention
    assert get_attention("dot_product_attention") is DotProductAttention
    assert get_attention(HybridAttention) is HybridAttention

    with pytest.raises(ValueError, match="Unknown attention"):
        get_attention("unknown_attn_name")

    with pytest.raises(TypeError):
        get_attention(123)

    x = jnp.ones((4, 2))
    net = SubdomainNetwork(layers=[2, 16, 16, 1], attention_cls="hybrid_attention")
    params = net.init(jax.random.PRNGKey(0), x)
    out = net.apply(params, x)
    assert out.shape == (4, 1)

    bad_net = SubdomainNetwork(layers=[2, 16, 32, 1], attention_cls="hybrid_attention")
    with pytest.raises(ValueError, match="uniform hidden layer widths"):
        bad_net.init(jax.random.PRNGKey(0), x)

    # 0-hidden-layer SubdomainNetwork creates no unused encoder/attention params
    zero_hidden = SubdomainNetwork(layers=[2, 1], attention_cls="hybrid_attention")
    p_zero = zero_hidden.init(jax.random.PRNGKey(0), x)
    assert set(p_zero["params"].keys()) == {"linears_0"}
    assert zero_hidden.apply(p_zero, x).shape == (4, 1)


@pytest.mark.parametrize("shape", [(15,), (6, 15), (3, 4, 15)])
def test_arbitrary_batch_dims_and_nondivisible_widths(shape):
    """All attention modules handle 1D/2D/3D shapes and non-divisible/small widths."""
    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    dim = shape[-1]
    x = jax.nn.tanh(jax.random.normal(k1, shape))
    U = jax.nn.tanh(jax.random.normal(k2, shape))
    V = jax.nn.tanh(jax.random.normal(k3, shape))

    modules = [
        SimpleGate(dim),
        AdditiveAttention(dim, use_fourier=False),
        AdditiveAttention(dim, use_fourier=True),
        DotProductAttention(dim),
        HybridAttention(dim, dynamic_blend=False),
        HybridAttention(dim, dynamic_blend=True),
        # Narrow dim < default hidden=32 also works cleanly
        HybridAttention(dim=8, hidden=32, num_heads=4),
    ]
    for mod in modules:
        d = mod.dim
        xd = x[..., :d]
        Ud = U[..., :d]
        Vd = V[..., :d]
        params = mod.init(k4, xd, Ud, Vd)
        y = mod.apply(params, xd, Ud, Vd)
        assert y.shape == xd.shape
        assert jnp.all(jnp.isfinite(y))


def test_dot_product_2key_algebraic_identity_and_swap_equivariance():
    """Verify exact 2-key softmax reduction and U <-> V swap invariance."""
    key = jax.random.PRNGKey(7)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    dim = 16
    x = jax.random.normal(k1, (10, dim))
    U = jax.random.normal(k2, (10, dim))
    V = jax.random.normal(k3, (10, dim))

    # 1. Exact algebraic equivalence for single-head DotProductAttention
    dot1 = DotProductAttention(dim=dim, num_heads=1, use_norm=False)
    p1 = dot1.init(k4, x, U, V)
    y_fast = dot1.apply(p1, x, U, V)

    pr = p1["params"]
    q = x @ pr["q"]["kernel"] + pr["q"]["bias"]
    k_u = U @ pr["k"]["kernel"]
    k_v = V @ pr["k"]["kernel"]
    scale = dim ** -0.5
    scores = jnp.stack([jnp.sum(q * k_u, axis=-1), jnp.sum(q * k_v, axis=-1)], axis=-1) * scale
    w = jax.nn.softmax(scores, axis=-1)
    v_u = U @ pr["v"]["kernel"] + pr["v"]["bias"]
    v_v = V @ pr["v"]["kernel"] + pr["v"]["bias"]
    out_ref = w[:, :1] * v_u + w[:, 1:] * v_v
    alpha = jax.nn.sigmoid(pr["alpha_logit"])
    y_ref = (1.0 - alpha) * x + alpha * out_ref

    assert float(jnp.max(jnp.abs(y_fast - y_ref))) < 1e-6

    # 2. Exact U <-> V swap equivariance: swapping U and V leaves output invariant
    for mod in [
        DotProductAttention(dim=dim, num_heads=4, use_norm=False),
        DotProductAttention(dim=dim, num_heads=4, use_norm=True),
        AdditiveAttention(dim=dim, num_heads=4, use_norm=False),
        AdditiveAttention(dim=dim, num_heads=4, use_norm=True),
    ]:
        pm = mod.init(k4, x, U, V)
        y_uv = mod.apply(pm, x, U, V)
        y_vu = mod.apply(pm, x, V, U)
        assert float(jnp.max(jnp.abs(y_uv - y_vu))) < 1e-5


def test_hybrid_attention_deep_2nd_order_ad_and_stacked_fbpinn():
    """Verify deep 6x64 2nd-order AD gradients and FBPINN == StackedFBPINN."""
    key = jax.random.PRNGKey(11)
    x = jax.random.uniform(key, (64, 2))

    deep_net = SubdomainNetwork(
        layers=[2, 64, 64, 64, 64, 64, 64, 1],
        attention_cls=HybridAttention,
    )
    params = deep_net.init(key, x)

    def loss_fn(p):
        def u_scalar(pt):
            return deep_net.apply(p, pt[None, :])[0, 0]

        def helmholtz2(pt):
            h = jax.hessian(u_scalar)(pt)
            return (jnp.trace(h) - u_scalar(pt)) ** 2

        return jnp.mean(jax.vmap(helmholtz2)(x))

    loss_val, grads = jax.jit(jax.value_and_grad(loss_fn))(params)
    assert jnp.isfinite(loss_val)
    for leaf in jax.tree_util.tree_leaves(grads):
        assert jnp.all(jnp.isfinite(leaf))
        assert float(jnp.linalg.norm(leaf)) > 0.0

    # 4-subdomain FBPINN vs StackedFBPINN equivalence
    shifts = jnp.array([[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]])
    xs_min = shifts - 0.3
    xs_max = shifts + 0.3
    sigmas = jnp.full_like(shifts, 0.1)
    fb = FBPINN(
        layers=[2, 32, 32, 32, 1],
        shifts=shifts,
        xs_min=xs_min,
        xs_max=xs_max,
        smins=sigmas,
        smaxs=sigmas,
        attention_cls=HybridAttention,
    )
    st = StackedFBPINN.from_fbpinn(fb, multiple=2)
    p_fb = fb.init(key, x)
    p_st = st.init(key, x)
    diff = float(jnp.max(jnp.abs(fb.apply(p_fb, x) - st.apply(p_st, x))))
    assert diff < 1e-6


def test_hybrid_attention_helmholtz_2d_convergence():
    """HybridAttention SubdomainNetwork converges accurately on 2D Helmholtz."""
    k0 = 2.0

    def u_exact(pts):
        return jnp.sin(jnp.pi * pts[:, 0]) * jnp.sin(2.0 * jnp.pi * pts[:, 1])

    def rhs_f(pts):
        return (5.0 * jnp.pi ** 2 - k0 ** 2) * u_exact(pts)

    rng = jax.random.PRNGKey(0)
    x_int = jax.random.uniform(rng, (128, 2))
    t = jnp.linspace(0.0, 1.0, 24)
    x_bc = jnp.concatenate([
        jnp.stack([t, jnp.zeros_like(t)], axis=1),
        jnp.stack([t, jnp.ones_like(t)], axis=1),
        jnp.stack([jnp.zeros_like(t), t], axis=1),
        jnp.stack([jnp.ones_like(t), t], axis=1),
    ], axis=0)
    gx, gy = jnp.meshgrid(jnp.linspace(0.0, 1.0, 25), jnp.linspace(0.0, 1.0, 25), indexing="ij")
    x_eval = jnp.stack([gx.ravel(), gy.ravel()], axis=1)
    u_ref = u_exact(x_eval)
    f_int = rhs_f(x_int)

    model = SubdomainNetwork(layers=[2, 32, 32, 32, 1], attention_cls=HybridAttention)
    params = model.init(jax.random.PRNGKey(3), x_int)

    def loss_fn(p):
        def u_s(pt):
            return model.apply(p, pt[None, :])[0, 0]

        def res_pt(pt, fi):
            h = jax.hessian(u_s)(pt)
            lap = h[0, 0] + h[1, 1]
            return (-lap - (k0 ** 2) * u_s(pt) - fi) ** 2

        return jnp.mean(jax.vmap(res_pt)(x_int, f_int)) + 100.0 * jnp.mean(
            model.apply(p, x_bc)[:, 0] ** 2
        )

    opt = optax.adam(3e-3)
    opt_state = opt.init(params)

    @jax.jit
    def step(p, s):
        loss_val, g = jax.value_and_grad(loss_fn)(p)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, loss_val

    params, opt_state, loss0 = step(params, opt_state)
    loss_final = loss0
    for _ in range(249):
        params, opt_state, loss_final = step(params, opt_state)

    u_pred = model.apply(params, x_eval)[:, 0]
    rel_l2 = float(jnp.linalg.norm(u_pred - u_ref) / jnp.linalg.norm(u_ref))
    assert float(loss_final) < float(loss0) / 20.0
    assert rel_l2 < 0.15


def test_nonsingular_gradients_and_hybrid_bounded_antisymmetry():
    """Verify no dead bias params and exact HybridAttention bounds & antisymmetry."""
    key = jax.random.PRNGKey(19)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    dim = 16
    x = jax.nn.tanh(jax.random.normal(k1, (12, dim)))
    U = jax.nn.tanh(jax.random.normal(k2, (12, dim)))
    V = jax.nn.tanh(jax.random.normal(k3, (12, dim)))

    # 1. Every parameter leaf receives a non-zero finite gradient (no dead/collinear biases)
    for mod in [
        AdditiveAttention(dim=dim, use_fourier=False, use_norm=False),
        DotProductAttention(dim=dim, use_norm=False),
        HybridAttention(dim=dim, dynamic_blend=False),
        HybridAttention(dim=dim, dynamic_blend=True),
    ]:
        pm = mod.init(k4, x, U, V)
        grads = jax.grad(lambda p: jnp.mean(mod.apply(p, x, U, V) ** 2))(pm)
        for path, leaf in jax.tree_util.tree_leaves_with_path(grads):
            assert jnp.all(jnp.isfinite(leaf))
            assert float(jnp.linalg.norm(leaf)) > 0.0, f"dead param at {path} in {type(mod).__name__}"

    # 2. Boundedness under 10x weight scaling, U == V collapse, and antisymmetry
    hyb = HybridAttention(dim=dim, dynamic_blend=False)
    pm = hyb.init(k4, x, U, V)
    pm_big = jax.tree_util.tree_map(lambda a: a * 10.0, pm)
    y_big = hyb.apply(pm_big, x, U, V)
    assert float(jnp.max(jnp.abs(y_big))) <= 3.0 + 1e-5

    # U == V -> p = 0.5 -> g = x -> m = U -> exact convex mix with U
    alpha = jax.nn.sigmoid(pm["params"]["alpha_logit"])
    y_same = hyb.apply(pm, x, U, U)
    assert float(jnp.max(jnp.abs(y_same - ((1.0 - alpha) * x + alpha * U)))) < 1e-6

    # Attention correction over SimpleGate is invariant under U <-> V for arbitrary x
    base_uv = (1.0 - alpha) * x + alpha * ((1.0 - x) * U + x * V)
    base_vu = (1.0 - alpha) * x + alpha * ((1.0 - x) * V + x * U)
    corr_uv = hyb.apply(pm, x, U, V) - base_uv
    corr_vu = hyb.apply(pm, x, V, U) - base_vu
    assert float(jnp.max(jnp.abs(corr_uv - corr_vu))) < 1e-5

    # Full output is U <-> V symmetric at midpoint x = 0.5
    x_half = jnp.full_like(x, 0.5)
    assert float(jnp.max(jnp.abs(hyb.apply(pm, x_half, U, V) - hyb.apply(pm, x_half, V, U)))) < 1e-5
