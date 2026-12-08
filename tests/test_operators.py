"""Unit and mathematical-stencil tests for neural operators, grid PDEs, and operator solvers."""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from underPINN.core.config import TrainingConfig
from underPINN.losses.operator_loss import (
    DeepONetLoss,
    OperatorLoss,
    rel_l2_loss,
    rollout_loss,
    sobolev_h1_loss,
)
from underPINN.nn.factory import build_model
from underPINN.nn.operators import (
    CVit,
    DeepONet1D,
    FNO1D,
    FNO2D,
    FNO3D,
    PODDeepONet,
    SpectralConv2d,
    compute_pod_basis,
    cvit_grid_predict,
)
from underPINN.nn.spectral_ops import (
    DivergenceFree2D,
    DivergenceFree3D,
    dealias_23,
    leray_project_2d,
    leray_project_3d,
    spectral_derivative_1d,
    spectral_grad_2d,
    spectral_laplacian_2d,
)
from underPINN.pde.burgers_deeponet import DeepONetBurgersPDE
from underPINN.pde.burgers_grid import BurgersGrid1D, BurgersGrid2D
from underPINN.pde.navier_stokes_2d_grid import CylinderNSGrid
from underPINN.solver.operator import DeepONetSolver, OperatorSolver


class TestOperatorArchitectures:
    def test_fno1d_odd_and_even_lengths(self):
        for L in (16, 21):
            model = FNO1D(modes1=6, width=8, depth=2, channels_last_proj=16, out_channels=2, padding=2)
            x = jnp.ones((3, L, 2))
            params = model.init(jax.random.PRNGKey(0), x)
            y = model.apply(params, x)
            assert y.shape == (3, L, 2)

    def test_spectral_conv2d_out_channels_differs_and_odd_grid(self):
        conv = SpectralConv2d(out_channels=11, modes1=4, modes2=5)
        x = jnp.ones((2, 15, 17, 6))
        params = conv.init(jax.random.PRNGKey(1), x)
        y = conv.apply(params, x)
        assert y.shape == (2, 15, 17, 11)

        fno = FNO2D(modes1=4, modes2=4, width=8, depth=2, channels_last_proj=16, out_channels=3, padding=1)
        xg = jnp.ones((2, 15, 17, 2))
        p_fno = fno.init(jax.random.PRNGKey(2), xg)
        yg = fno.apply(p_fno, xg)
        assert yg.shape == (2, 15, 17, 3)

    def test_deeponet_scalar_and_multioutput_with_bias(self):
        # Backward-compatible scalar mode
        m_scalar = DeepONet1D(branch_layers=[12, 16, 8], trunk_layers=[2, 16, 8], gated=True)
        p_s = m_scalar.init(jax.random.PRNGKey(0), jnp.ones((12,)), jnp.ones((2,)))
        y_s = m_scalar.apply(p_s, jnp.ones((12,)), jnp.ones((2,)))
        assert y_s.shape == ()

        # Multi-output vector field with bias via build_model
        m_vec = build_model({
            "type": "deeponet",
            "branch_layers": [12, 16, 18],
            "trunk_layers": [2, 16, 18],
            "gated": False,
            "out_dim": 3,
            "use_bias": True,
        })
        p_v = m_vec.init(jax.random.PRNGKey(1), jnp.ones((12,)), jnp.ones((2,)))
        y_v = m_vec.apply(p_v, jnp.ones((12,)), jnp.ones((2,)))
        assert y_v.shape == (3,)

    def test_cvit_grid_predict_multichannel(self):
        model = CVit(
            patch_size=(1, 4, 4),
            grid_size=(8, 8),
            latent_dim=16,
            emb_dim=16,
            depth=1,
            num_heads=2,
            dec_emb_dim=16,
            dec_num_heads=2,
            dec_depth=1,
            out_dim=2,
            embedding_type="fourier",
        )
        x_seq = jnp.ones((2, 2, 8, 8, 2))
        coords = jnp.zeros((64, 2))
        params = model.init(jax.random.PRNGKey(0), x_seq, coords)
        u_prev = jnp.ones((2, 8, 8, 2))
        pred = cvit_grid_predict(model, params, x_seq, u_prev, delta_scale=0.1)
        assert pred.shape == (2, 8, 8, 2)


class TestGridPDEStencils:
    def test_burgers_grid_1d_conservative_and_cn_second_order(self):
        # Smooth exact periodic wave u(x, t) = sin(2*pi*x) * exp(-nu*(2*pi)^2*t)
        # Check that Crank-Nicolson temporal discretization gives O(dt^2) truncation error
        # for the linear diffusion limit (small amplitude A -> 0).
        nu = 0.05
        Nx = 64
        dx = 1.0 / Nx
        x = np.arange(Nx) * dx
        amp = 1e-4

        errors_cn = []
        errors_eu = []
        for dt in (0.4, 0.2):
            u0 = amp * np.sin(2.0 * np.pi * x)
            u1 = amp * np.sin(2.0 * np.pi * x) * np.exp(-nu * (2.0 * np.pi) ** 2 * dt)
            x_in = jnp.asarray(np.stack([u0, np.full_like(u0, nu)], axis=-1)[None, :, :], dtype=jnp.float32)
            u_pred = jnp.asarray(u1[None, :, None], dtype=jnp.float32)

            pde_cn = BurgersGrid1D(model=None, dt=dt, dx=dx, periodic=True, time_scheme="cn", conservative=True)
            pde_eu = BurgersGrid1D(model=None, dt=dt, dx=dx, periodic=True, time_scheme="euler", conservative=True)
            errors_cn.append(float(jnp.sqrt(jnp.mean(pde_cn.residual_from_pred(x_in, u_pred) ** 2))))
            errors_eu.append(float(jnp.sqrt(jnp.mean(pde_eu.residual_from_pred(x_in, u_pred) ** 2))))

        # CN truncation error should be strictly smaller than 1st-order Euler
        assert errors_cn[0] < 0.25 * errors_eu[0]
        assert errors_cn[1] < errors_cn[0]

    def test_burgers_grid_2d_conservative_and_cn(self):
        Nx = Ny = 32
        dx = dy = 1.0 / Nx
        x = np.arange(Nx) * dx
        y = np.arange(Ny) * dy
        XX, YY = np.meshgrid(x, y, indexing="ij")
        u0 = np.sin(2.0 * np.pi * XX) * np.cos(2.0 * np.pi * YY)
        x_in = jnp.asarray(np.stack([u0, np.full_like(u0, 0.02)], axis=-1)[None], dtype=jnp.float32)
        u_pred = jnp.asarray(u0[None, ..., None], dtype=jnp.float32)

        for scheme in ("central", "upwind"):
            pde = BurgersGrid2D(model=None, dt=0.01, dx=dx, dy=dy, scheme=scheme, time_scheme="cn", conservative=True)
            res = pde.residual_from_pred(x_in, u_pred)
            assert res.shape == (1, Nx, Ny)
            assert np.all(np.isfinite(np.asarray(res)))

    def test_cylinder_ns_grid_taylor_green_and_boundary_isolation(self):
        # 2-D periodic Taylor-Green vortex:
        # u = -cos(x)*sin(y)*exp(-2t/Re), v = sin(x)*cos(y)*exp(-2t/Re),
        # p = -0.25*(cos(2x)+cos(2y))*exp(-4t/Re)
        Re = 10.0
        N = 48
        L = 2.0 * np.pi
        dx = dy = L / N
        dt = 0.002
        coords = np.arange(N) * dx
        X, Y = np.meshgrid(coords, coords, indexing="ij")

        def tg(t):
            decay = np.exp(-2.0 * t / Re)
            u = -np.cos(X) * np.sin(Y) * decay
            v = np.sin(X) * np.cos(Y) * decay
            p = -0.25 * (np.cos(2.0 * X) + np.cos(2.0 * Y)) * (decay ** 2)
            return u, v, p

        u0, v0, _ = tg(0.0)
        u1, v1, p1 = tg(dt)
        x_in = jnp.asarray(
            np.stack([u0, v0, np.full_like(u0, Re), np.ones_like(u0)], axis=-1)[None],
            dtype=jnp.float32,
        )
        out1 = jnp.asarray(np.stack([u1, v1, p1], axis=-1)[None], dtype=jnp.float32)

        # Periodic mode should satisfy Navier-Stokes with small discretization residual
        pde_per = CylinderNSGrid(model=None, dt=dt, dx=dx, dy=dy, periodic=True)
        res_per = pde_per.residual_from_pred(x_in, out1)
        assert float(jnp.sqrt(jnp.mean(res_per ** 2))) < 2e-2

        # Non-periodic mode must zero out the 1-cell boundary ring so non-periodic
        # jumps at inlet/outlet/walls do not corrupt the residual via jnp.roll
        u_nonper = u1.copy()
        u_nonper[0, :] = 5.0
        u_nonper[-1, :] = -5.0
        out_np = jnp.asarray(np.stack([u_nonper, v1, p1], axis=-1)[None], dtype=jnp.float32)
        pde_np = CylinderNSGrid(model=None, dt=dt, dx=dx, dy=dy, periodic=False)
        res_np = pde_np.residual_from_pred(x_in, out_np)
        np.testing.assert_allclose(np.asarray(res_np[:, 0, :, :]), 0.0, atol=1e-7)
        np.testing.assert_allclose(np.asarray(res_np[:, -1, :, :]), 0.0, atol=1e-7)
        np.testing.assert_allclose(np.asarray(res_np[:, :, 0, :]), 0.0, atol=1e-7)
        np.testing.assert_allclose(np.asarray(res_np[:, :, -1, :]), 0.0, atol=1e-7)


class TestOperatorSolvers:
    def test_operator_solver_val_data_and_rollout_loss(self):
        model = FNO1D(modes1=4, width=8, depth=2, channels_last_proj=16, out_channels=1)
        Nx = 16
        dx = 1.0 / Nx
        x = np.linspace(0, 1, Nx, endpoint=False)
        u0 = np.sin(2.0 * np.pi * x)
        x_in = jnp.asarray(np.stack([u0, np.full_like(u0, 0.05)], axis=-1)[None], dtype=jnp.float32)
        x_in = jnp.repeat(x_in, 4, axis=0)
        u_tgt = jnp.repeat(jnp.asarray(u0[None, :, None], dtype=jnp.float32), 4, axis=0)

        pde = BurgersGrid1D(model, dt=0.01, dx=dx, periodic=True)
        loss_fn = OperatorLoss(model.apply, pde)
        solver = OperatorSolver(model, loss_fn, lr=1e-3, pde_weight=0.1)
        solver.init(jax.random.PRNGKey(0), x_in[:1])

        tc = TrainingConfig(epochs=6, batch_r=2, log_every=3)
        solver.train(x_in, u_tgt, config=tc, val_data=(x_in[:2], u_tgt[:2]))
        assert len(solver.loss_hist) == 6
        assert len(solver.val_rel_l2_hist) >= 2
        assert np.isfinite(solver.val_rel_l2_hist[-1])

        # Verify rollout_loss differentiates cleanly across multiple unrolled steps
        u_traj = jnp.repeat(u_tgt[:, None, ...], 3, axis=1)

        def step_fn(x_state, u_pred):
            return jnp.concatenate([u_pred, x_state[..., -1:]], axis=-1)

        rl_val, rl_grad = jax.value_and_grad(
            lambda p: rollout_loss(model.apply, p, x_in[:2], u_traj[:2], step_fn, weights=[1.0, 0.5, 0.25])
        )(solver.params)
        assert np.isfinite(float(rl_val))
        assert any(float(jnp.linalg.norm(g)) > 0 for g in jax.tree_util.tree_leaves(rl_grad))

    def test_deeponet_solver_uses_n_r_and_restart(self, tmp_path):
        m = 16
        model = DeepONet1D(branch_layers=[m, 16, 16], trunk_layers=[2, 16, 16], gated=False)
        pde = DeepONetBurgersPDE(model, nu=0.05)
        loss_fn = DeepONetLoss(model, pde, ics_weight=5.0, bcs_weight=1.0)
        solver = DeepONetSolver(model, loss_fn, lr=1e-3)
        solver.init(jax.random.PRNGKey(0), jnp.ones((m,)), jnp.ones((2,)))

        x_sensors = jnp.linspace(-1.0, 1.0, m)
        u_pool = jnp.sin(jnp.pi * x_sensors)[None, :]
        u_pool = jnp.repeat(u_pool, 8, axis=0)
        xt_lo = jnp.stack([jnp.full((4,), -1.0), jnp.linspace(0, 1, 4)], axis=1)
        xt_hi = jnp.stack([jnp.full((4,), 1.0), jnp.linspace(0, 1, 4)], axis=1)

        # Ensure n_r != batch_size (batch_i=4, n_r=12) runs without shape mismatch
        out_dir = str(tmp_path / "don_restart")
        tc = TrainingConfig(epochs=4, batch_i=4, out_dir=out_dir, save_restart_every=2)
        solver.train(u_pool, x_sensors, xt_lo, xt_hi, n_r=12, config=tc)
        assert len(solver.loss_hist) == 4
        assert os.path.exists(os.path.join(out_dir, "restart", "meta.json"))


class TestMathematicalOperatorDevelopments:
    def test_spectral_derivatives_and_spectral_burgers_accuracy(self):
        Nx = 32
        Lx = 2.0 * np.pi
        x = np.linspace(0.0, Lx, Nx, endpoint=False)
        u = jnp.asarray((np.sin(2.0 * x) + 0.5 * np.cos(3.0 * x))[None, :], dtype=jnp.float32)
        du_exact = 2.0 * np.cos(2.0 * x) - 1.5 * np.sin(3.0 * x)
        d2u_exact = -4.0 * np.sin(2.0 * x) - 4.5 * np.cos(3.0 * x)

        du = spectral_derivative_1d(u, L=Lx, order=1, axis=1)[0]
        d2u = spectral_derivative_1d(u, L=Lx, order=2, axis=1)[0]
        np.testing.assert_allclose(np.asarray(du), du_exact, atol=1e-5)
        np.testing.assert_allclose(np.asarray(d2u), d2u_exact, atol=2e-5)

        # 2-D gradient and Laplacian
        Ny = 24
        Ly = 2.0 * np.pi
        y = np.linspace(0.0, Ly, Ny, endpoint=False)
        XX, YY = np.meshgrid(x, y, indexing="ij")
        f2 = jnp.asarray((np.sin(2.0 * XX) * np.cos(3.0 * YY))[None, ...], dtype=jnp.float32)
        fx, fy = spectral_grad_2d(f2, Lx=Lx, Ly=Ly, axes=(1, 2))
        lap = spectral_laplacian_2d(f2, Lx=Lx, Ly=Ly, axes=(1, 2))
        np.testing.assert_allclose(np.asarray(fx[0]), 2.0 * np.cos(2.0 * XX) * np.cos(3.0 * YY), atol=2e-5)
        np.testing.assert_allclose(np.asarray(fy[0]), -3.0 * np.sin(2.0 * XX) * np.sin(3.0 * YY), atol=2e-5)
        np.testing.assert_allclose(np.asarray(lap[0]), -13.0 * np.sin(2.0 * XX) * np.cos(3.0 * YY), atol=5e-5)

        # Dealiasing removes high-k quadratic aliasing modes
        hi = jnp.asarray(np.sin(14.0 * x)[None, :], dtype=jnp.float32)
        assert float(jnp.linalg.norm(dealias_23(hi, axes=(1,)))) < 1e-6

        # Spectral BurgersGrid1D resolves high-wavenumber smooth periodic waves
        # orders of magnitude more accurately than 2nd-order FD
        nu = 0.05
        dt = 0.002
        amp = 1e-5
        k_wave = 6.0 * 2.0 * np.pi
        u0 = amp * np.sin(k_wave * np.arange(Nx) / Nx)
        u1 = amp * np.sin(k_wave * np.arange(Nx) / Nx) * np.exp(-nu * (k_wave ** 2) * dt)
        xin = jnp.asarray(np.stack([u0, np.full_like(u0, nu)], axis=-1)[None], dtype=jnp.float32)
        up = jnp.asarray(u1[None, :, None], dtype=jnp.float32)
        pde_sp = BurgersGrid1D(None, dt=dt, dx=1.0 / Nx, periodic=True, time_scheme="cn", conservative=True, diff_method="spectral")
        pde_fd = BurgersGrid1D(None, dt=dt, dx=1.0 / Nx, periodic=True, time_scheme="cn", conservative=True, diff_method="fd")
        assert float(jnp.linalg.norm(pde_sp.residual_from_pred(xin, up))) < 0.05 * float(jnp.linalg.norm(pde_fd.residual_from_pred(xin, up)))

    def test_leray_projection_invariants_2d_3d_and_divfree_wrapper(self):
        rng = np.random.default_rng(11)
        uv = jnp.asarray(rng.normal(size=(2, 16, 18, 2)), dtype=jnp.float32)
        uv_p = leray_project_2d(uv, Lx=2.0, Ly=3.0)

        # 1. Exact spectral divergence-free
        du_dx, _ = spectral_grad_2d(uv_p[..., 0], Lx=2.0, Ly=3.0, axes=(1, 2))
        _, dv_dy = spectral_grad_2d(uv_p[..., 1], Lx=2.0, Ly=3.0, axes=(1, 2))
        assert float(jnp.max(jnp.abs(du_dx + dv_dy))) < 1e-5

        # 2. Idempotency P(P(u)) == P(u)
        np.testing.assert_allclose(np.asarray(leray_project_2d(uv_p, Lx=2.0, Ly=3.0)), np.asarray(uv_p), atol=1e-6)

        # 3. L2 orthogonality <P(u), u - P(u)> == 0
        rem = uv - uv_p
        dot = jnp.sum(uv_p * rem, axis=(1, 2, 3))
        np.testing.assert_allclose(np.asarray(dot), 0.0, atol=1e-4)

        # 4. Mean flow preserved
        np.testing.assert_allclose(np.asarray(jnp.mean(uv_p, axis=(1, 2))), np.asarray(jnp.mean(uv, axis=(1, 2))), atol=1e-6)

        # 3-D Leray idempotency and orthogonality (even + odd dims)
        uvw = jnp.asarray(rng.normal(size=(1, 8, 9, 10, 3)), dtype=jnp.float32)
        uvw_p = leray_project_3d(uvw, Lx=1.5, Ly=2.0, Lz=2.5)
        np.testing.assert_allclose(np.asarray(leray_project_3d(uvw_p, Lx=1.5, Ly=2.0, Lz=2.5)), np.asarray(uvw_p), atol=1e-6)
        assert abs(float(jnp.sum(uvw_p * (uvw - uvw_p)))) < 1e-4

        # DivergenceFree2D wrapping FNO2D (2 vel + 1 pressure channels) differentiates cleanly
        net = DivergenceFree2D(
            net=FNO2D(modes1=4, modes2=4, width=8, depth=2, channels_last_proj=16, out_channels=3),
            Lx=1.0, Ly=1.0,
        )
        xg = jnp.asarray(rng.normal(size=(2, 16, 16, 2)), dtype=jnp.float32)
        p = net.init(jax.random.PRNGKey(0), xg)
        val, grads = jax.value_and_grad(lambda q: jnp.mean(net.apply(q, xg) ** 2))(p)
        assert np.isfinite(float(val))
        assert any(float(jnp.linalg.norm(g)) > 0 for g in jax.tree_util.tree_leaves(grads))
        out = net.apply(p, xg)
        ox, _ = spectral_grad_2d(out[..., 0], Lx=1.0, Ly=1.0, axes=(1, 2))
        _, oy = spectral_grad_2d(out[..., 1], Lx=1.0, Ly=1.0, axes=(1, 2))
        assert float(jnp.max(jnp.abs(ox + oy))) < 1e-5

        # Smoke test DivergenceFree3D wrapping FNO3D
        net3 = DivergenceFree3D(
            net=FNO3D(modes1=3, modes2=3, modes3=3, width=8, depth=1, channels_last_proj=16, out_channels=3),
        )
        x3 = jnp.ones((1, 8, 8, 8, 1))
        p3 = net3.init(jax.random.PRNGKey(0), x3)
        assert net3.apply(p3, x3).shape == (1, 8, 8, 8, 3)

    def test_sobolev_h1_parseval_rel_l2_and_pushforward_rollout(self):
        Nx = 64
        L = 2.0 * np.pi
        x = np.linspace(0.0, L, Nx, endpoint=False)
        k_mode = 4.0
        err = jnp.asarray(np.sin(k_mode * x)[None, :, None], dtype=jnp.float32)
        tgt = jnp.zeros_like(err)
        alpha = 0.25
        # Mean of sin^2 = 0.5, mean of (k cos)^2 = 0.5 * k^2 -> H1 = 0.5 * (1 + alpha * k^2)
        expected_h1 = 0.5 * (1.0 + alpha * (k_mode ** 2))
        got_h1 = float(sobolev_h1_loss(err, tgt, alpha=alpha, L=L, periodic=True, relative=False))
        np.testing.assert_allclose(got_h1, expected_h1, rtol=1e-5)

        # Scale invariance of rel_l2_loss
        r1 = float(rel_l2_loss(1.5 * jnp.ones((2, 8, 1)), jnp.ones((2, 8, 1))))
        r2 = float(rel_l2_loss(150.0 * jnp.ones((2, 8, 1)), 100.0 * jnp.ones((2, 8, 1))))
        np.testing.assert_allclose(r1, r2, rtol=1e-5)

        # OperatorLoss with rel_h1 + pushforward rollout_loss
        model = FNO1D(modes1=4, width=8, depth=2, channels_last_proj=16, out_channels=1)
        xin = jnp.ones((2, 16, 2))
        params = model.init(jax.random.PRNGKey(0), xin)
        loss_fn = OperatorLoss(model.apply, BurgersGrid1D(model, 0.01, 1.0 / 16), loss_type="rel_h1", h1_alpha=0.1)
        tot, _ = jax.value_and_grad(lambda p: loss_fn(p, xin, jnp.ones((2, 16, 1)))[0])(params)
        assert np.isfinite(float(tot))

        u_traj = jnp.ones((2, 4, 16, 1))
        rl_pf = jax.grad(
            lambda p: rollout_loss(
                model.apply, p, xin, u_traj,
                lambda xs, up: jnp.concatenate([up, xs[..., -1:]], axis=-1),
                pushforward=True,
            )
        )(params)
        assert all(np.all(np.isfinite(np.asarray(g))) for g in jax.tree_util.tree_leaves(rl_pf))

    def test_tucker_fno2d_fno3d_compression_and_zero_shot_superresolution(self):
        # Compare parameter counts between dense FNO and Tucker-factorized TFNO
        dense_2d = FNO2D(modes1=8, modes2=8, width=32, depth=2, channels_last_proj=32, factorization=None)
        tucker_2d = FNO2D(modes1=8, modes2=8, width=32, depth=2, channels_last_proj=32, factorization="tucker", rank=0.25)
        x2_c = jnp.ones((1, 16, 16, 2))
        p_d2 = dense_2d.init(jax.random.PRNGKey(0), x2_c)
        p_t2 = tucker_2d.init(jax.random.PRNGKey(0), x2_c)
        n_d2 = sum(a.size for a in jax.tree_util.tree_leaves(p_d2))
        n_t2 = sum(a.size for a in jax.tree_util.tree_leaves(p_t2))
        assert n_t2 < n_d2 / 3.0

        # Zero-shot super-resolution on FNO1D, FNO2D, FNO3D (train/init coarse -> eval fine)
        x2_f = jnp.ones((1, 29, 31, 2))  # also tests odd spatial grid at finer resolution
        assert tucker_2d.apply(p_t2, x2_f).shape == (1, 29, 31, 1)

        dense_3d = FNO3D(modes1=4, modes2=4, modes3=4, width=16, depth=2, channels_last_proj=16, out_channels=2)
        tfno_3d = build_model({
            "type": "fno3d", "modes1": 4, "modes2": 4, "modes3": 4,
            "width": 16, "depth": 2, "channels_last_proj": 16,
            "out_channels": 2, "factorization": "tucker", "rank": 0.25,
        })
        x3_c = jnp.ones((1, 8, 8, 8, 2))
        p_d3 = dense_3d.init(jax.random.PRNGKey(1), x3_c)
        p_t3 = tfno_3d.init(jax.random.PRNGKey(1), x3_c)
        n_d3 = sum(a.size for a in jax.tree_util.tree_leaves(p_d3))
        n_t3 = sum(a.size for a in jax.tree_util.tree_leaves(p_t3))
        assert n_t3 < n_d3 / 5.0

        x3_f = jnp.ones((1, 11, 12, 13, 2))
        out3 = tfno_3d.apply(p_t3, x3_f)
        assert out3.shape == (1, 11, 12, 13, 2)
        assert np.all(np.isfinite(np.asarray(out3)))

    def test_pod_deeponet_basis_and_rank3_field_recovery(self):
        # Synthetic parametric PDE family spanned by 3 spatial modes
        x = np.linspace(0.0, 1.0, 48)
        rng = np.random.default_rng(9)
        coeffs = rng.normal(size=(40, 3))
        basis_true = np.stack([np.sin(np.pi * x), np.sin(2 * np.pi * x), np.sin(3 * np.pi * x)], axis=0)
        snapshots = (coeffs @ basis_true + 0.5 * np.cos(np.pi * x)[None, :]).astype(np.float32)

        mean, modes, evr = compute_pod_basis(snapshots, n_modes=3)
        assert modes.shape == (48, 3)
        np.testing.assert_allclose(modes.T @ modes, np.eye(3), atol=1e-5)
        assert float(np.sum(evr)) > 0.9999

        # Sensors at 12 points -> predict full 48-point field via PODDeepONet
        sensor_idx = np.linspace(0, 47, 12, dtype=int)
        u_sens = jnp.asarray(snapshots[:, sensor_idx], dtype=jnp.float32)
        y_tgt = jnp.asarray(snapshots, dtype=jnp.float32)

        model = PODDeepONet(modes=modes, mean=mean, branch_layers=[12, 32, 32, 3], gated=True)
        params = model.init(jax.random.PRNGKey(0), u_sens[0])

        import optax
        opt = optax.adam(5e-3)
        opt_state = opt.init(params)

        @jax.jit
        def step(p, s):
            def loss_fn(q):
                pred = model.apply(q, u_sens)
                return jnp.mean((pred - y_tgt) ** 2)
            v, g = jax.value_and_grad(loss_fn)(p)
            upd, s = opt.update(g, s)
            return optax.apply_updates(p, upd), s, v

        for _ in range(400):
            params, opt_state, _ = step(params, opt_state)

        rel_err = float(rel_l2_loss(model.apply(params, u_sens), y_tgt))
        assert rel_err < 1e-2
