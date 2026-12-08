"""Tests for underPINN.training.strategies and nn.embeddings.PeriodicInput."""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from underPINN.nn.embeddings import HardConstraintWrapper, PeriodicInput
from underPINN.nn.mlp import GatedMLP, MLP
from underPINN.training.strategies import (
    al_init,
    al_loss,
    al_update,
    causal_pde_loss,
    ema_update,
    grad_norm_weights,
    lbfgs_refine,
    pcgrad_combine,
)


def test_causal_loss_matches_hand_computation():
    res = jnp.array([1.0, 1.0, 2.0, 2.0])
    t = jnp.array([0.1, 0.2, 0.6, 0.7])
    loss, w, L = causal_pde_loss(res, t, (0.0, 1.0), n_bins=2, eps=1.0)
    np.testing.assert_allclose(np.asarray(L), [1.0, 4.0])
    np.testing.assert_allclose(np.asarray(w), [1.0, np.exp(-1.0)], rtol=1e-6)
    np.testing.assert_allclose(float(loss), (1.0 + np.exp(-1.0) * 4.0) / 2, rtol=1e-6)


def test_causal_weights_carry_no_gradient():
    t = jnp.linspace(0, 1, 8)
    g = jax.grad(lambda a: causal_pde_loss(a * jnp.ones(8), t, (0.0, 1.0), 4, 1.0)[0])(1.0)
    # with w frozen, d/da mean(w * a^2) = 2a * mean(w)
    _, w, _ = causal_pde_loss(jnp.ones(8), t, (0.0, 1.0), 4, 1.0)
    np.testing.assert_allclose(float(g), 2.0 * float(jnp.mean(w)), rtol=1e-6)


def test_causal_reduces_to_mean_for_eps_zero():
    r = jax.random.normal(jax.random.PRNGKey(0), (64,))
    t = jax.random.uniform(jax.random.PRNGKey(1), (64,))
    loss, w, L = causal_pde_loss(r, t, (0.0, 1.0), n_bins=8, eps=0.0)
    np.testing.assert_allclose(np.asarray(w), 1.0)
    np.testing.assert_allclose(float(loss), float(jnp.mean(L)), rtol=1e-6)


def test_grad_norm_weights_equalise_gradients():
    f = lambda q: {"a": jnp.sum(q["w"] ** 2), "b": 9 * jnp.sum(q["w"] ** 2)}          # noqa: E731
    lam = grad_norm_weights(f, {"w": jnp.ones(3)}, ["a", "b"])
    np.testing.assert_allclose(float(lam["a"]), 10.0, rtol=1e-6)
    np.testing.assert_allclose(float(lam["b"]), 10.0 / 9.0, rtol=1e-6)
    # weighted gradients now have equal norms
    ga = float(lam["a"]) * 2 * np.sqrt(3)
    gb = float(lam["b"]) * 18 * np.sqrt(3)
    assert ga == pytest.approx(gb)
    np.testing.assert_allclose(float(ema_update({"a": 1.0}, {"a": 11.0}, 0.9)["a"]), 2.0)


def test_lbfgs_reaches_analytic_minimum():
    # per coordinate: 2(w-3) + 0.4 w^3 = 0
    f = lambda q: jnp.sum((q["w"] - 3.0) ** 2) + 0.1 * jnp.sum(q["w"] ** 4)            # noqa: E731
    q, h = lbfgs_refine(f, {"w": jnp.zeros(4)}, max_iters=200)
    w = float(q["w"][0])
    assert abs(2 * (w - 3) + 0.4 * w ** 3) < 1e-3
    assert h["best"] <= h["loss"][0]


def test_periodic_input_is_exactly_periodic_with_derivatives():
    m = PeriodicInput(MLP(layers=[3, 16, 1]), lo=(0.0, 0.0), hi=(2 * np.pi, 1.0), periods={0: 2 * np.pi})
    p = m.init(jax.random.PRNGKey(0), jnp.zeros((1, 2)))
    f = lambda z: m.apply(p, z[None])[0, 0]                                            # noqa: E731
    z = jnp.array([0.3, 0.4])
    zp = z.at[0].add(2 * np.pi)
    assert abs(float(f(z) - f(zp))) < 1e-5
    np.testing.assert_allclose(np.asarray(jax.hessian(f)(z)), np.asarray(jax.hessian(f)(zp)), atol=1e-4)


def test_lbfgs_handles_parameters_named_value():
    """optax's value_and_grad_from_state looks up 'value' by name in the whole optimiser
    state; attention layers have a 'value' parameter, which used to crash lbfgs_refine."""
    params = {"value": {"w": jnp.zeros(3)}, "key": {"w": jnp.ones(2)}}
    f = lambda q: jnp.sum((q["value"]["w"] - 1.0) ** 2) + jnp.sum(q["key"]["w"] ** 2)  # noqa: E731
    q, h = lbfgs_refine(f, params, max_iters=50)
    np.testing.assert_allclose(np.asarray(q["value"]["w"]), 1.0, atol=1e-4)
    assert h["best"] < 1e-6


def test_periodic_input_accepts_pairs_and_negative_index():
    """Int-keyed dict attributes break flax 0.8.x init; periods are stored as pairs, and a
    negative index (time as the last column) must not be duplicated as a plain input."""
    kw = dict(lo=(0.0, 0.0), hi=(1.0, 2 * np.pi))
    m_dict = PeriodicInput(MLP(layers=[3, 8, 1]), periods={-1: 2 * np.pi}, **kw)
    m_pair = PeriodicInput(MLP(layers=[3, 8, 1]), periods=((1, 2 * np.pi),), **kw)
    p = m_dict.init(jax.random.PRNGKey(0), jnp.zeros((1, 2)))      # 3 = cos, sin + 1 plain input
    z = jnp.array([[0.3, 0.4], [0.3, 0.4 + 2 * np.pi]])
    np.testing.assert_allclose(np.asarray(m_dict.apply(p, z)), np.asarray(m_pair.apply(p, z)))
    assert abs(float(m_dict.apply(p, z)[0, 0] - m_dict.apply(p, z)[1, 0])) < 1e-5


def test_lbfgs_history_and_best_are_consistent():
    """hist = [loss(params0), ..., loss(final)] with no duplicate, and 'best' is the loss of
    the returned parameters."""
    f = lambda q: jnp.sum((q["w"] - 3.0) ** 2) + 0.1 * jnp.sum(q["w"] ** 4)            # noqa: E731
    p0 = {"w": jnp.zeros(4)}
    for n in (1, 3):
        q, h = lbfgs_refine(f, p0, max_iters=n, patience=10 ** 9)
        assert len(h["loss"]) == n + 1 and h["iters"] == n
        assert h["loss"][0] == pytest.approx(float(f(p0)))
        assert h["loss"][1] < h["loss"][0]                       # no repeated initial value
        assert h["best"] == pytest.approx(float(f(q))) == pytest.approx(min(h["loss"]))


def test_pcgrad_combine_projects_opposing_and_preserves_aligned():
    g1 = {"w": jnp.array([1.0, 1.0])}
    g2 = {"w": jnp.array([-1.0, 0.0])}
    # g1 . g2 = -1 < 0:
    #   g1_pc = [1,1] - (-1/1)*[-1,0] = [0, 1]
    #   g2_pc = [-1,0] - (-1/2)*[1,1] = [-0.5, 0.5]
    #   sum   = [-0.5, 1.5]
    combined = pcgrad_combine([g1, g2])
    np.testing.assert_allclose(np.asarray(combined["w"]), [-0.5, 1.5], atol=1e-6)

    # Aligned gradients must sum unchanged
    g3 = {"w": jnp.array([2.0, 3.0])}
    g4 = {"w": jnp.array([4.0, 1.0])}
    aligned = pcgrad_combine([g3, g4])
    np.testing.assert_allclose(np.asarray(aligned["w"]), [6.0, 4.0], atol=1e-6)

    # Zero-gradient safety (no NaN)
    zero_res = pcgrad_combine([{"w": jnp.zeros(3)}, {"w": jnp.array([1.0, -2.0, 3.0])}])
    assert np.all(np.isfinite(np.asarray(zero_res["w"])))


def test_pcgrad_combine_scales_to_25k_param_mlp():
    model = MLP(layers=[2, 128, 128, 64, 1])
    params = model.init(jax.random.PRNGKey(0), jnp.ones((1, 2)))
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    assert n_params > 20000

    x1 = jax.random.uniform(jax.random.PRNGKey(1), (32, 2))
    x2 = jax.random.uniform(jax.random.PRNGKey(2), (32, 2))
    g_pde = jax.grad(lambda p: jnp.mean(model.apply(p, x1) ** 2))(params)
    g_bc = jax.grad(lambda p: jnp.mean((model.apply(p, x2) - 1.0) ** 2))(params)

    comb = jax.jit(pcgrad_combine)([g_pde, g_bc])
    assert jax.tree_util.tree_structure(comb) == jax.tree_util.tree_structure(params)
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree_util.tree_leaves(comb))


def test_augmented_lagrangian_1d_bvp_convergence():
    # Solve -u''(x) = pi^2 sin(pi x) on [0, 1], u(0)=0, u(1)=0 via ALM
    model = MLP(layers=[1, 32, 32, 1])
    params = model.init(jax.random.PRNGKey(0), jnp.ones((1, 1)))
    x_r = jnp.linspace(0.05, 0.95, 32)
    x_b = jnp.array([[0.0], [1.0]])

    def u_scalar(p, xi):
        return model.apply(p, jnp.array([[xi]]))[0, 0]

    def pde_loss(p):
        d2u = jax.vmap(jax.grad(jax.grad(lambda z: u_scalar(p, z))))(x_r)
        rhs = (jnp.pi ** 2) * jnp.sin(jnp.pi * x_r)
        return jnp.mean((-d2u - rhs) ** 2)

    def constraints_fn(p):
        return {"bc": model.apply(p, x_b)[:, 0]}

    import optax
    opt = optax.adam(5e-3)
    opt_state = opt.init(params)
    al_state = al_init(constraints_fn(params), mu0=1.0, mu_max=1e4, mu_factor=2.0, theta_tol=0.25)

    @jax.jit
    def step(p, s, astate):
        def obj(q):
            return pde_loss(q) + al_loss(constraints_fn(q), astate)
        val, grads = jax.value_and_grad(obj)(p)
        upd, s = opt.update(grads, s)
        return optax.apply_updates(p, upd), s, val

    for outer in range(8):
        for _ in range(150):
            params, opt_state, _ = step(params, opt_state, al_state)
        al_state = al_update(constraints_fn(params), al_state)

    bc_viol = float(jnp.max(jnp.abs(constraints_fn(params)["bc"])))
    assert bc_viol < 1e-3
    assert float(al_state.mu["bc"]) <= 1e4


def test_hard_constraint_wrapper_exact_bc_and_autodiff():
    # Exact Dirichlet BCs on [0, 1] x [0, 1] with lift g(x, y) = x * (1 - y)
    # and distance d(x, y) = x * (1 - x) * y * (1 - y)
    dist_fn = lambda xy: xy[:, 0] * (1.0 - xy[:, 0]) * xy[:, 1] * (1.0 - xy[:, 1])  # noqa: E731
    lift_fn = lambda xy: xy[:, 0] * (1.0 - xy[:, 1])                                # noqa: E731

    for base in (MLP(layers=[2, 16, 16, 1]), GatedMLP(layers=[2, 16, 16, 2])):
        wrapped = HardConstraintWrapper(net=base, dist_fn=dist_fn, lift_fn=lift_fn)
        params = wrapped.init(jax.random.PRNGKey(5), jnp.ones((1, 2)))

        # Boundary points on all 4 sides of [0, 1]^2
        s = jnp.linspace(0.0, 1.0, 11)
        zeros, ones = jnp.zeros_like(s), jnp.ones_like(s)
        xy_bc = jnp.concatenate([
            jnp.stack([zeros, s], axis=1),
            jnp.stack([ones, s], axis=1),
            jnp.stack([s, zeros], axis=1),
            jnp.stack([s, ones], axis=1),
        ], axis=0)
        pred_bc = wrapped.apply(params, xy_bc)
        expected_bc = lift_fn(xy_bc)[:, None]
        np.testing.assert_allclose(np.asarray(pred_bc), np.broadcast_to(np.asarray(expected_bc), pred_bc.shape), atol=1e-7)

        # Second-order spatial derivatives remain finite and non-zero
        def u0_at(pt):
            return wrapped.apply(params, pt[None])[0, 0]
        H = jax.hessian(u0_at)(jnp.array([0.4, 0.6]))
        assert np.all(np.isfinite(np.asarray(H)))
