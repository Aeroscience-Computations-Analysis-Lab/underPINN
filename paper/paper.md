---
title: 'underPINN: A modular JAX framework for physics-informed neural networks, neural operators, and training diagnostics'
tags:
  - Python
  - JAX
  - physics-informed neural networks
  - neural operators
  - partial differential equations
  - computational fluid dynamics
  - scientific machine learning
authors:
  - name: Prashant Kumar
    orcid: 0000-0000-0000-0000 # TODO: replace with your ORCID
    corresponding: true
    affiliation: 1
  - name: Lohith Senthilkumar
    orcid: 0000-0000-0000-0000 # TODO: replace with co-author ORCID (or remove orcid line if unavailable)
    affiliation: 1
  - name: Rajesh Ranjan
    orcid: 0000-0000-0000-0000 # TODO: replace with co-author ORCID
    affiliation: 1
affiliations:
  - name: "TODO: Department, Institution, Country" # e.g. Department of Aerospace Engineering, Indian Institute of Technology Kanpur, India
    index: 1
    # ror: TODO # optional Research Organization Registry ID
date: 07 December 2026
bibliography: paper.bib
---

# Summary

`underPINN` is an open-source, GPU- and TPU-accelerated Python framework built on JAX [@Bradbury2018], Flax, and Optax for solving forward and inverse partial differential equations (PDEs) and training neural operators. It unifies classical collocation-based Physics-Informed Neural Networks (PINNs) [@Raissi2019; @Karniadakis2021; @Cuomo2022], overlapping Finite Basis domain decomposition (FBPINNs) [@Moseley2023], recent spectral, gated, Kolmogorov–Arnold, and sequence architectures, operator-learning models, and a solver-agnostic training diagnostics suite behind a declarative YAML configuration system and modular Python APIs.

Through a single experiment runner (`python -m underPINN` or `underpinn`), researchers can configure geometries, PDE residuals, network architectures, adaptive collocation samplers, loss-balancing rules, multi-device parallelism, and fault-tolerant checkpointing across CPU, GPU, and TPU backends without rewriting optimization loops. `underPINN` targets graduate students, computational scientists, and scientific machine learning (SciML) practitioners working across fluid dynamics, compressible aerodynamics, haemodynamics, heat transfer, and inverse parameter identification.

# Statement of need

Training a PINN evaluates high-order automatic-differentiation residuals over collocation batches for tens of thousands of iterations. Two practical bottlenecks recur in research workflows. First, dispatching each step through Python control flow can dominate wall-clock runtime on smaller or fragmented collocation batches, yet tightly coupling PDE definitions with compiled loops makes it difficult to swap architectures, resampling rules, or domain decompositions without breaking just-in-time (JIT) compilation. Second, standard training workflows report little beyond aggregate loss trajectories. When a model stalls on stiff boundary layers, high-frequency targets, or shock waves, a scalar loss curve rarely identifies which residual or boundary term limits accuracy, whether the loss landscape is poorly conditioned, or whether the input representation suits the physics.

`underPINN` addresses both gaps in one extensible package:

- **Decoupled compiled execution:** PDE formulations, geometries, networks, and loss functions adhere to stateless functional contracts inside a compiled JAX training step (`jax.jit`, with optional `jax.lax.scan` loop fusion), allowing components to be swapped via configuration without altering solver code.
- **Broad physics and geometry coverage:** The library includes analytical, polygon (Shapely), NACA airfoil, compression-ramp, axisymmetric aneurysm, and watertight 3-D STL volume geometries, paired with PDEs ranging from 1-D ODEs and elliptic/parabolic equations to 3-D incompressible and non-Newtonian Carreau Navier–Stokes, Reynolds-averaged Navier–Stokes ($k$–$\varepsilon$), and compressible Euler/Navier–Stokes shock flows.
- **Research-grade reliability:** Automatic configuration fingerprinting via `RestartManager` resumes interrupted runs with exact optimizer state, while entry points automatically disable XLA VRAM pre-allocation (`XLA_PYTHON_CLIENT_PREALLOCATE=false`) so concurrent experiments can share GPUs and enforce `float32` matrix multiplications on TPUs to prevent `bfloat16` corruption of second-order derivatives.
- **Explanatory diagnostics:** `underPINN.diagnostics` inspects loss-term balance, Hessian spectra, residual neural tangent kernels (NTKs), hidden-layer representations, and spatial/causal error localization to diagnose *why* a run succeeded or stalled.

# State of the field

Several mature open-source libraries support physics-informed learning. **DeepXDE** [@Lu2019] provides broad PDE and geometry coverage across TensorFlow, PyTorch, and JAX backends, while **NVIDIA PhysicsNeMo** [@PhysicsNeMo2024] targets large-scale multi-GPU workflows in PyTorch and **NeuralPDE.jl** [@Zubov2021] serves the Julia SciML ecosystem. Within JAX specifically, **jinns** [@Gangloff2024] offers Equinox-based PINN solvers, **JAX-PI** [@Wang2023] provides reference implementations of causal, Fourier, and modified-MLP recipes, and **PINNs-JAX** [@AkbarianBafghi2024] benchmarks XLA execution across frameworks, while **NeuralOperator** [@Kossaifi2024] focuses on PyTorch operator learning.

Rather than wrapping an existing library as a thin helper, `underPINN` was designed as a unified JAX-native framework because existing tools target different trade-offs. DeepXDE's JAX backend does not support collocation minibatching in its standard PDE training loop and leaves several operator-based boundary conditions unsupported; `jinns` focuses on core ODE/PDE formulations and lacks built-in FBPINN domain decomposition, Kolmogorov–Arnold or sequence PINN blocks, neural operators, and diagnostic tooling; `JAX-PI` is structured primarily as benchmark scripts rather than a pip-installable library with arbitrary 3-D STL geometries and restart management; and `PINNs-JAX` expects mesh-backed reference arrays for boundary/initial targets rather than purely data-free closed-form boundary conditions. `underPINN` complements this ecosystem by packaging compiled PINNs, FBPINNs, neural operators, complex CFD geometries, multi-GPU sharding, and post-hoc diagnostics under a single tested, pip-installable interface.

# Software design

`underPINN` separates every experiment into five loosely coupled layers coupled to a cross-cutting diagnostics engine (@fig:architecture).

![Architecture of underPINN showing the five decoupled software layers and the solver-agnostic diagnostics feedback loop.](architecture.png){#fig:architecture}

1. **Configuration and resource management:** Experiments are driven either programmatically via the validated `TrainingConfig` dataclass or declaratively via YAML files parsed by `underpinn` (`run`, `sweep`, `resume`, `status`, `bench`, `list`, `show`, `version`). `RestartManager` records an MD5 fingerprint of the resolved YAML configuration alongside `params.msgpack`, `opt_state.msgpack`, and loss histories, resuming interrupted runs transparently while starting fresh if hyperparameters change.
2. **Domain formulation and physical models:** `Geometry` objects supply uniform, stratified, SDF-weighted, boundary-face, Shapely polygon, and watertight 3-D STL samplers. Governing equations inherit from `BasePDE` and implement a single stateless `residual(params, *args)` method differentiated with JAX forward- and reverse-mode autodiff (`jax.vjp`/`jax.jvp`), covering forward equations, log-parameterized inverse discovery, and fixed or learnable artificial viscosity ($\epsilon = \mathrm{softplus}(\eta)$) for shock capturing.
3. **Model factory:** A central registry (`underPINN.nn.factory.build_model`) constructs Flax modules from a plain `network` configuration dictionary so checkpoints round-trip cleanly via `ModelPredictor.from_meta`. Point-wise architectures include standard `MLP`, `GatedMLP` [@Wang2021a], `FourierMLP` [@Wang2021b], `PeriodicInput` and `HardConstraintWrapper` boundary-enforcing wrappers, `FBPINN` partition-of-unity domain decomposition [@Moseley2023] with `HybridAttention`/`SimpleGate` blocks, Chebyshev and B-spline Physics-Informed Kolmogorov–Arnold Networks (`ChebyKAN`, `BSplineKAN`) [@Liu2024], `PirateNet` [@Wang2024], `PINNsFormer` [@Zhao2024], and `PINNMamba` [@Xu2025]. Function-to-function operators include `FNO1D`/`FNO2D`/`FNO3D` [@Li2020] (with optional Tucker spectral factorization), `DeepONet1D` [@Lu2021] (scalar and multi-output) and `PODDeepONet`, `CViT` [@Wang2025], and exact Leray divergence-free wrappers (`DivergenceFree2D`/`DivergenceFree3D`).
4. **Compiled solvers, collocation, and scaling:** Losses implement `BaseLoss` with optional Residual-Based Attention (RBA) [@Anagnostopoulos2024], temporal causal weighting [@Wang2024causality], gradient-norm balancing [@Wang2021a], conflict-free PCGrad updates (`pcgrad_combine`), Augmented Lagrangian constraint multipliers, Parseval Sobolev $H^1$ and relative-$L^2$ operator losses, and multi-step pushforward `rollout_loss`. Solvers (`FBPINNSolver`, `ODESolver`, `SteadySolver`, `LDCSolver`, `RANSSolver`, `OperatorSolver`, `DeepONetSolver`) trace the forward pass, loss, `jax.value_and_grad`, and Optax update once with `jax.jit`. Per-epoch `jax.jit` is the default over `jax.lax.scan` multi-epoch fusion because `lax.scan` incurs higher one-time compilation cost and cannot span host-side NumPy/SciPy adaptive resampling calls (`RAD`/`RAR-D` [@Wu2023] and `QR-DEIM-R`, combining column-pivoted QR anchors [@Drmac2016] with leverage-score sampling [@Drineas2006]). Training supports cosine decay, L-BFGS refinement, both dense (`train_gauss_newton`) and $O(P+M)$-memory matrix-free preconditioned Conjugate Gradient (`train_gauss_newton_cg`) Levenberg–Marquardt Gauss–Newton optimizers, exact-gradient and masked multi-GPU data parallelism (`shard_with_mask`/`masked_mean`) via `jax.sharding`, and FBPINN subdomain model parallelism.
5. **Outputs, transfer learning, and diagnostics:** Trained runs export `params.msgpack`, `params_meta.json`, VTK/VTU fields, and PGF/TeX plots, and support parameter transfer as well as checkpointed windowed time-marching for long-horizon 3-D unsteady flows. Independently of the solver or network, `underPINN.diagnostics` wraps any PINN, steady, or neural-operator model via `Problem` adapters (`problem_from_pinnloss`, `problem_from_steady_loss`, `problem_from_operator_loss`, `TrainingMonitor`, `DiagnosticsCallback`, `run_checkpoint`) to evaluate gradient conflicts, on-device Lanczos/SLQ Hessian curvature, residual NTK spectra and effective rank, hidden-layer CKA/SVD representations, output-layer least-squares refitting, and rule-based `Finding` recommendations.

# Research impact statement

`underPINN` underpins ongoing and published computational fluid dynamics and scientific machine learning research. Early evaluations of physics-informed fluid-flow solvers were presented in @Kumar2025, followed by data-free shock-capturing compressible flow formulations in @Kumar2026a and multiscale PINN architectures for complex flows with long-range dependencies in @Kumar2026b. The public repository ships 27 worked examples (21 PINN cases and 6 neural-operator cases) alongside an automated continuous-integration test suite covering core numerics, diagnostics, and 8-device virtual CPU sharding.

# AI usage disclosure

<!-- TODO: Review this disclosure carefully before submission to confirm exact tool versions and scope match your project history. -->
Generative AI coding assistants were used during parts of the development, benchmarking, and documentation of `underPINN`. Specifically, Claude (Anthropic, via Claude Code) was used during iterative prose editing, implementation and debugging of multi-seed benchmark/ablation harnesses (including identifying and fixing a seeding bug in `ODEHarmonicEvaluator`), and documentation updates; and Antigravity (Google DeepMind) assisted in preparing this JOSS manuscript, generating the schematic diagram, tidying repository packaging metadata, and implementing/documenting the matrix-free CG Gauss–Newton, PCGrad/ALM, operator, diagnostics, and masked-sharding extensions. Generative AI was not used to invent core physics formulations or numerical results—all reported benchmarks and tests execute deterministically through the repository code. All AI-assisted code, documentation, and manuscript text were reviewed, edited, and verified against automated tests by the human authors, who take full responsibility for all submitted artifacts.

# References
