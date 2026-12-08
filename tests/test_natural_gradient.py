"""Tests for underPINN/training/natural_gradient.py (Gauss-Newton / LM
natural-gradient training).

Covers:
* Exact linear least-squares converges in a single accepted step (Gauss-Newton
  is exact -- not an approximation -- for a linear residual).
* Loss is monotonically non-increasing by construction (accept/reject logic).
* Damping grows on a rejected step and shrinks on an accepted one.
* Converges a small nonlinear (MLP) PINN-style residual to a low loss.
* ``final_params`` round-trips through the same pytree structure as ``params0``.
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as fnn

from underPINN.training.natural_gradient import (
    gauss_newton_cg_step,
    gauss_newton_step,
    train_gauss_newton,
    train_gauss_newton_cg,
)


# ---------------------------------------------------------------------------
# Exact linear least squares: Gauss-Newton should solve it in one step.
# ---------------------------------------------------------------------------

class TestLinearLeastSquares:
    def _problem(self, seed=0):
        rng = np.random.default_rng(seed)
        A = jnp.array(rng.normal(size=(20, 5)).astype(np.float32))
        theta_true = jnp.array(rng.normal(size=(5,)).astype(np.float32))
        b = A @ theta_true

        def residual_fn(theta):
            return A @ theta - b
        return residual_fn, theta_true

    def test_single_step_reaches_near_zero_loss(self):
        residual_fn, theta_true = self._problem()
        theta0 = jnp.zeros_like(theta_true)
        final, loss_hist, _ = train_gauss_newton(
            residual_fn, theta0, epochs=1, damping0=0.0)
        assert loss_hist[-1] < 1e-8
        np.testing.assert_allclose(np.array(final), np.array(theta_true),
                                   atol=1e-3)

    def test_zero_damping_matches_normal_equations(self):
        residual_fn, theta_true = self._problem(seed=1)
        theta0 = jnp.zeros_like(theta_true)
        trial = gauss_newton_step(residual_fn, theta0, damping=0.0)
        np.testing.assert_allclose(np.array(trial), np.array(theta_true),
                                   atol=1e-3)


# ---------------------------------------------------------------------------
# Loss monotonicity + damping adaptation invariants
# ---------------------------------------------------------------------------

class TestAcceptRejectInvariants:
    def _rosenbrock_like_residual(self, theta):
        # A mildly nonlinear 2-D residual (banana-shaped valley) -- a classic
        # stress test for Gauss-Newton/LM damping control.
        x, y = theta[0], theta[1]
        return jnp.array([10.0 * (y - x ** 2), 1.0 - x])

    def test_loss_is_monotonically_non_increasing(self):
        theta0 = jnp.array([-1.5, 2.0])
        _, loss_hist, _ = train_gauss_newton(
            self._rosenbrock_like_residual, theta0, epochs=30, damping0=1.0,
            log_every=0)
        diffs = np.diff(loss_hist)
        assert np.all(diffs <= 1e-9), "loss increased on some accepted step"

    def test_damping_grows_after_a_forced_rejection(self):
        # Start damping absurdly small on a nonlinear residual so the first
        # (near-undamped Gauss-Newton) step overshoots and is rejected.
        theta0 = jnp.array([-1.5, 2.0])
        _, _, damping_hist = train_gauss_newton(
            self._rosenbrock_like_residual, theta0, epochs=1, damping0=1e-12)
        assert damping_hist[-1] > damping_hist[0]

    def test_damping_shrinks_after_a_good_step(self):
        # Large initial damping ~ gradient descent with a tiny step -> the
        # very first step should be accepted (loss can only improve at worst
        # marginally, never overshoot), shrinking damping.
        theta0 = jnp.array([-1.5, 2.0])
        _, loss_hist, damping_hist = train_gauss_newton(
            self._rosenbrock_like_residual, theta0, epochs=1, damping0=1e6)
        assert loss_hist[-1] <= loss_hist[0]
        assert damping_hist[-1] < damping_hist[0]

    def test_final_loss_lower_than_initial(self):
        theta0 = jnp.array([-1.5, 2.0])
        _, loss_hist, _ = train_gauss_newton(
            self._rosenbrock_like_residual, theta0, epochs=50, damping0=1.0)
        assert loss_hist[-1] < loss_hist[0]


# ---------------------------------------------------------------------------
# Small nonlinear PINN-style problem (MLP fitting a smooth target function)
# ---------------------------------------------------------------------------

class TestSmallMLPProblem:
    def test_converges_and_preserves_pytree_structure(self):
        class TinyMLP(fnn.Module):
            @fnn.compact
            def __call__(self, x):
                h = jnp.tanh(fnn.Dense(8)(x))
                return fnn.Dense(1)(h)

        model = TinyMLP()
        params0 = model.init(jax.random.PRNGKey(0), jnp.ones((1, 1)))

        x = jnp.linspace(-1.0, 1.0, 30)[:, None]
        y_target = jnp.sin(2.0 * jnp.pi * x[:, 0])

        def residual_fn(params):
            pred = model.apply(params, x)[:, 0]
            return pred - y_target

        final_params, loss_hist, _ = train_gauss_newton(
            residual_fn, params0, epochs=40, damping0=1e-2)

        # Same pytree structure (Flax FrozenDict / dict of arrays) preserved.
        assert jax.tree_util.tree_structure(final_params) == \
            jax.tree_util.tree_structure(params0)
        # Meaningfully fit the target -- well below the untrained loss.
        assert loss_hist[-1] < 0.05 * loss_hist[0]


# ---------------------------------------------------------------------------
# Matrix-free Preconditioned CG Gauss-Newton (O(P) memory)
# ---------------------------------------------------------------------------

class TestMatrixFreeGaussNewtonCG:
    def test_step_matches_dense_gauss_newton(self):
        rng = np.random.default_rng(7)
        A = jnp.array(rng.normal(size=(30, 8)).astype(np.float32))
        theta_true = jnp.array(rng.normal(size=(8,)).astype(np.float32))
        b = A @ theta_true

        def residual_fn(theta):
            return A @ theta - b

        theta0 = jnp.zeros_like(theta_true)
        dense_trial = gauss_newton_step(residual_fn, theta0, damping=1e-2)
        cg_trial = gauss_newton_cg_step(
            residual_fn,
            theta0,
            damping=1e-2,
            precond="none",
            damping_scale="identity",
            cg_maxiter=40,
            cg_tol=1e-7,
        )
        np.testing.assert_allclose(
            np.array(cg_trial), np.array(dense_trial), atol=1e-4, rtol=1e-4
        )

    def test_rosenbrock_monotonic_and_damping_adaptation(self):
        def rosenbrock_res(theta):
            x, y = theta[0], theta[1]
            return jnp.array([10.0 * (y - x ** 2), 1.0 - x])

        theta0 = jnp.array([-1.5, 2.0])
        _, loss_hist, damping_hist, info = train_gauss_newton_cg(
            rosenbrock_res,
            theta0,
            epochs=50,
            damping0=1e-2,
            precond="diag",
            damping_scale="diag",
            return_info=True,
        )
        assert np.all(np.diff(loss_hist) <= 1e-9)
        assert loss_hist[-1] < 1e-4 * loss_hist[0]
        assert info["accepted"] > 0

        # Tiny initial damping on curved Rosenbrock triggers rejection -> grows damping
        _, _, damp_rej = train_gauss_newton_cg(
            rosenbrock_res,
            theta0,
            epochs=1,
            damping0=1e-12,
            damping_scale="identity",
            precond="none",
            cg_tol=1e-7,
        )
        assert damp_rej[-1] > damp_rej[0]

    @pytest.mark.parametrize("precond", ["diag", "none"])
    def test_nonlinear_pinn_ode_convergence(self, precond):
        # Solve u' + 2 u = 0 on [0, 1], u(0) = 1 -> exact u(t) = exp(-2t)
        class SmallMLP(fnn.Module):
            @fnn.compact
            def __call__(self, x):
                h = jnp.tanh(fnn.Dense(16)(x))
                h = jnp.tanh(fnn.Dense(16)(h))
                return fnn.Dense(1)(h)

        model = SmallMLP()
        params0 = model.init(jax.random.PRNGKey(42), jnp.ones((1, 1)))
        t = jnp.linspace(0.0, 1.0, 64)

        def residual_fn(params):
            def u_scalar(ti):
                return model.apply(params, jnp.array([[ti]]))[0, 0]

            u_vals = jax.vmap(u_scalar)(t)
            du_dt = jax.vmap(jax.grad(u_scalar))(t)
            r_ode = (du_dt + 2.0 * u_vals) / jnp.sqrt(t.shape[0])
            r_ic = jnp.array([3.0 * (u_scalar(0.0) - 1.0)])
            return jnp.concatenate([r_ode, r_ic])

        final_params, loss_hist, _ = train_gauss_newton_cg(
            residual_fn, params0, epochs=25, damping0=1e-2, precond=precond, cg_maxiter=40
        )
        assert jax.tree_util.tree_structure(final_params) == jax.tree_util.tree_structure(params0)
        assert loss_hist[-1] < 1e-3 * loss_hist[0]

    def test_large_network_scalability_25k_params(self):
        # Dense Gauss-Newton on P ~ 25,000 would need > 2.5 GB for P x P alone;
        # matrix-free CG-GN runs in O(P + M) memory on CPU.
        from underPINN.nn.mlp import MLP

        model = MLP(layers=[2, 128, 128, 64, 1])
        params0 = model.init(jax.random.PRNGKey(0), jnp.ones((1, 2)))
        n_params = sum(x.size for x in jax.tree_util.tree_leaves(params0))
        assert n_params > 20000

        rng = np.random.default_rng(3)
        xy = jnp.asarray(rng.uniform(-1.0, 1.0, size=(128, 2)), dtype=jnp.float32)
        target = jnp.sin(jnp.pi * xy[:, 0]) * jnp.cos(jnp.pi * xy[:, 1])

        def residual_fn(params):
            pred = model.apply(params, xy)[:, 0]
            return (pred - target) / jnp.sqrt(xy.shape[0])

        final_params, loss_hist, _ = train_gauss_newton_cg(
            residual_fn,
            params0,
            epochs=6,
            damping0=1e-1,
            cg_maxiter=20,
            precond="diag",
            n_precond_probes=4,
        )
        assert np.all(np.diff(loss_hist) <= 1e-9)
        assert loss_hist[-1] < 0.25 * loss_hist[0]
        assert jax.tree_util.tree_structure(final_params) == jax.tree_util.tree_structure(params0)
