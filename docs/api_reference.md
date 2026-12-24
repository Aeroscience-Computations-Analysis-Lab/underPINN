# API Reference

Three abstract base classes form the backbone of underPINN. Every PDE, loss, and solver
conforms via inheritance — no rewrites required when adding a new physics case.

## Core abstractions

```{code-block} python
:caption: underPINN/core/base.py

class BasePDE(ABC):
    # Every PDE implements residual()
    @abstractmethod
    def residual(self, params, *args): ...

class BaseLoss(ABC):
    # Returns (total_loss, aux_tuple)
    @abstractmethod
    def __call__(self, params, *args): ...

class BaseSolver(ABC):
    @abstractmethod
    def init(self, key): ...
    @abstractmethod
    def train(self, *args, **kwargs): ...

    # Concrete helpers, available on every solver:
    def save_checkpoint(self, out_dir, stem="params", metadata=None): ...
    def restore_checkpoint(self, path): ...
    def load_params(self, params): ...  # transfer-learning warm-start
```

## PDE + Geometry convention

```{code-block} python
:caption: Every PDE

class BurgersPDE(BasePDE):
    def residual(self, params, x, t):
        # returns |u_t + u*u_x - nu*u_xx|
        ...
```

```{code-block} python
:caption: Every geometry

class Pipe:
    def sample_interior(self, n, key): ...
    def sample_wall(self, n, key): ...
    def sample_inlet(self, n, key): ...
    def sample_outlet(self, n, key): ...
```

## Package layout

```{list-table}
:header-rows: 1
:widths: 20 80

* - Package
  - Contents
* - `core/`
  - `BasePDE`, `BaseLoss`, `BaseSolver`, `TrainingConfig`
* - `nn/`
  - `MLP`, `GatedMLP`, `FourierMLP`, `FBPINN`, `StackedFBPINN` (FBPINN laid out for
    model parallelism), `HybridAttention` (fused multi-head bilinear + nonlinear
    with smooth convex residual), `AdditiveAttention`, `DotProductAttention`,
    `SimpleGate`, `get_attention`; `ChebyKAN`, `BSplineKAN`
    (PIKANs), `PirateNet`, `PINNsFormer`, `PINNMamba`, `PeriodicInput`,
    `HardConstraintWrapper`; `FNO1D`, `FNO2D`, `FNO3D`, `DeepONet1D`, `PODDeepONet`,
    `CViT`, `DivergenceFree2D`, `DivergenceFree3D`, `spectral_ops.py`, `factory.py`
    (single model-building path)
* - `pde/`
  - Burgers, Wave, Helmholtz, Heat, N-S 2-D/3-D (steady + unsteady), Carreau N-S,
    k-ε, Euler (2-D ramp + 1-D Sod/Toro3), ODE, operator-grid residuals; convection,
    reaction and Allen–Cahn failure-mode benchmarks
* - `solver/`
  - `FBPINNSolver`, `SteadySolver`, `ODESolver`, `LDCSolver`, `RANSSolver`,
    `OperatorSolver`, `DeepONetSolver`
* - `losses/`
  - `PINNLoss` (RBA, periodic BC, initial velocity), `ODELoss`, `SteadyLoss`,
    `OperatorLoss` (`rollout_loss`), `DeepONetLoss`
* - `callbacks/`
  - `ConsoleLogger`, `EarlyStopping`, `ModelCheckpoint`, `DiagnosticsCallback`
* - `meta/`
  - Equation-specific continual meta-models: `EquationMetaModel`, `FiLMBackbone`,
    `ConditionEncoder`, `ResidualCorrectedModel`, `MixtureOfChartsBackbone`,
    `MixtureOfChartsMetaModel`, `MixtureOfChartsResidualModel`, `MetaReplayStore`,
    `FlowSnapshot`, `ContinualMetaCallback`, 1-D diffusion helpers (`adapt_latent`,
    `solve_with_meta`, `update_meta_model`, `geodesic_physics_check`,
    `infer_diffusivity`), nonlinear 1-D Burgers helpers (`burgers_1d_reference`,
    `compute_burgers_flow_features`, `burgers_heat_lift`, `LiftedResidualBurgersModel`,
    `adapt_burgers_latent`, `update_burgers_meta_model`, `geodesic_burgers_check`,
    `infer_viscosity`, `solve_burgers_with_meta`, `diagnose_burgers_meta`,
    `ContinualBurgersMetaCallback`, `sample_spacetime_boxes`,
    `burgers_spacetime_fv_residual`, `burgers_potential_fv_residual`,
    `select_next_burgers_flow`, and shock-regime Hamilton–Jacobi potential helpers
    (`PotentialResidualBurgersModel`, `TropicalPotentialResidualModel`,
    `burgers_tropical_logsumexp`, `update_burgers_potential_meta_model`,
    `adapt_burgers_potential_latent`, `solve_burgers_potential_with_meta`)), and
    1-D Compressible Euler helpers (`Euler1DCondition`, `compute_euler_flow_features`,
    `make_euler_condition`, `euler_1d_reference`, `euler_1d_reference_fn`,
    `euler_spacetime_fv_residual`, `euler_strong_residual`, `update_euler_meta_model`,
    `adapt_euler_latent`, `solve_euler_with_meta`, `diagnose_euler_meta`)
* - `geometry/`
  - `Interval`, `Rectangle`, `NACAAirfoil`, `Cylinder2D`, `Pipe`, `BulgeGeometry`,
    `Ramp`, `Composite`, `ShapelyGeom`
* - `training/`
  - `rar_d_resample`, `rar_d_resample_split` (RAR-D adaptive collocation);
    `train_gauss_newton`, `train_gauss_newton_cg` (dense and matrix-free CG
    L-M-damped Gauss-Newton / natural-gradient training);
    `make_data_parallel`, `data_parallel_from_cfg`, `pad_to_multiple_with_mask`,
    `masked_mean` (data parallelism); `make_model_parallel`, `model_parallel_from_cfg`
    (FBPINN model parallelism); `causal_pde_loss`, `grad_norm_weights`, `ema_update`,
    `lbfgs_refine`, `pcgrad_combine`, `al_init` / `al_loss` / `al_update` (training
    strategies)
* - `diagnostics/`
  - `Problem` adapter, `TrainingMonitor`, `run_checkpoint` + `Config`; curvature (sharpness,
    effective dimension, κ₁₀, Gauss–Newton fidelity, on-device Lanczos), residual NTK,
    loss slices, representation (erank, probes, CKA), output-layer refit and refit-pruning,
    error spectra, modal analysis; loss blocks (`problem_from_blocks`,
    `problem_from_pinnloss`, `problem_from_steady_loss`, `problem_from_operator_loss`),
    loss balance, causality and localisation profiles, N-D spectral error, rule-based
    findings (`interpret`) — see {doc}`diagnostics`
* - `config/`
  - `load_config`, `generate_sweep_configs`, `cfg_get`
* - `runner/`
  - `dispatch.py` path-registry + `importlib` loader; CLI dispatch only
* - `utils/`
  - `save_predictions`, `checkpoint`, `restart`, `ModelPredictor`, `timing`, `metrics`,
    `plotting`, `operator_datagen`
* - `postprocess/`
  - `plotting` (shared matplotlib style), `PulsatilePredictor`, operator plotting
    helpers
* - `benchmark_utils/`
  - `BenchmarkRunner`, evaluators, report generation
```

## Full repository tree

```text
underPINN/
├── core/
│   ├── base.py            # BasePDE, BaseLoss, BaseSolver (+ save/restore_checkpoint)
│   └── config.py          # TrainingConfig dataclass with validation
│
├── nn/
│   ├── mlp.py             # MLP, FourierMLP
│   ├── fbpinn.py          # FBPINN (domain-decomposed network), StackedFBPINN
│   ├── attention.py       # HybridAttention, AdditiveAttention, DotProductAttention, SimpleGate, get_attention
│   ├── embeddings.py      # Fourier / positional embeddings, PeriodicInput, HardConstraintWrapper
│   ├── kan.py             # ChebyKAN, BSplineKAN (PIKANs), refine_bspline_kan
│   ├── pirate.py          # PirateNet, pirate_output_init
│   ├── sequence.py        # PINNsFormer, PINNMamba (pseudo-time sequence models)
│   ├── subdomain.py       # SubdomainNetwork
│   ├── operators.py       # FNO1D/2D/3D (Tucker TFNO), DeepONet1D, PODDeepONet, CVit
│   ├── spectral_ops.py    # Fourier derivatives, 2/3 dealiasing, Leray projection, DivergenceFree2D/3D
│   └── factory.py         # build_model / network_config — single model-building path
│
├── meta/
│   ├── models.py          # ConditionEncoder, FiLM, EquationMetaModel, MixtureOfCharts*
│   ├── store.py           # FlowSnapshot, MetaReplayStore (quality-gated, resampled, diversity pruning)
│   ├── diffusion.py       # 1-D heat flywheel (LM-GN adapt, solve_with_meta, priors, inverse recovery)
│   ├── burgers.py         # Nonlinear 1-D Burgers (CN/TVD, lifted, HJ/Tropical, FV & active flywheel)
│   └── euler.py           # 1-D Compressible Euler (MUSCL-HLLC, local FV+entropy, Mixture-of-Charts)
│
├── pde/
│   ├── burgers.py             # 1-D Burgers equation
│   ├── burgers_grid.py        # BurgersGrid1D/2D — FD residual for FNO1D/FNO2D/CViT
│   ├── burgers_deeponet.py    # DeepONetBurgersPDE — autodiff residual for DeepONet
│   ├── navier_stokes_2d_grid.py # CylinderNSGrid — FD residual for the cylinder FNO2D
│   ├── diffusion.py           # 1-D unsteady diffusion / heat inverse
│   ├── heat.py                # 2-D steady heat (Poisson)
│   ├── heat2d_unsteady.py     # 2-D unsteady heat  (x, y, t) → u
│   ├── helmholtz.py           # 2-D Helmholtz  Δu + k²u = f
│   ├── wave.py                # 1-D wave equation  u_tt = c²u_xx
│   ├── navier_stokes.py       # 2-D steady incompressible N-S
│   ├── navier_stokes_3d.py    # 3-D steady + UNSTEADY incompressible N-S
│   ├── carreau_ns_3d.py       # 3-D Carreau (shear-thinning) N-S + 1-D exact profile
│   ├── compressible_euler.py  # 2-D steady Euler — conservative form + artificial viscosity
│   ├── euler_1d_unsteady.py   # 1-D unsteady Euler (Sod) — learnable artificial viscosity
│   ├── pipe_flow_unsteady.py  # Unsteady pipe cross-section  (y, z, t) → u
│   ├── k_epsilon.py           # RANS k-ε turbulence model
│   ├── failure_modes.py       # Convection, reaction, Allen–Cahn benchmarks
│   └── ode.py                 # Exponential decay, Harmonic oscillator
│
├── geometry/
│   ├── interval.py         # 1-D interval sampler
│   ├── rectangle.py        # 2-D rectangle sampler
│   ├── airfoil.py          # NACA 4-digit (sym/cambered) + AoA rotation + SDF sampling
│   ├── cylinder.py         # 2-D circular cylinder (cross-flow exterior)
│   ├── pipe.py             # Cylindrical pipe (interior, wall, inlet, outlet)
│   ├── aaa.py               # BulgeGeometry — axisymmetric AAA bulge R(x)
│   ├── ramp.py               # Trapezoidal ramp domain above a wedge (compressible Euler)
│   ├── composite.py          # Boolean combination of geometries
│   └── shapely_geom.py       # Shapely-backed arbitrary polygon sampler
│
├── solver/
│   ├── fbpinn.py           # FBPINNSolver  (space-time PDE, lax.scan, RAR-D)
│   ├── ode_solver.py       # ODESolver
│   ├── steady_solver.py    # SteadySolver  (no time dimension)
│   ├── ldc_solver.py       # LDCSolver     (lid-driven cavity / FBPINN)
│   ├── rans_solver.py      # RANSSolver    (k-ε turbulence)
│   └── operator.py         # OperatorSolver (FNO/CViT), DeepONetSolver
│
├── losses/
│   ├── loss.py              # PINNLoss  (optional RBA, periodic BC, initial velocity)
│   ├── ode_loss.py          # ODELoss
│   ├── steady_loss.py       # SteadyLoss
│   └── operator_loss.py     # OperatorLoss (L2/L1/rel_L2/H1), DeepONetLoss, rollout_loss
│
├── callbacks/
│   ├── base.py               # Callback ABC
│   ├── logging.py            # ConsoleLogger
│   ├── early_stopping.py     # EarlyStopping
│   ├── checkpoint.py         # ModelCheckpoint  (save best model during training)
│   └── diagnostics.py        # DiagnosticsCallback  (wire TrainingMonitor + run_checkpoint)
│
├── runner/                   # CLI dispatch only — runner logic lives in examples/
│   ├── dispatch.py           # _REGISTRY: problem → (script path, fn name)
│   ├── pipe_flow.py          # pipe_flow runner helper
│   ├── wave.py               # wave runner helper
│   └── heat_forward.py       # heat_forward runner helper
│
├── training/
│   ├── resample.py           # rar_d_resample, rar_d_resample_split  (RAR-D adaptive collocation)
│   ├── natural_gradient.py   # train_gauss_newton, train_gauss_newton_cg (dense & matrix-free CG LM-GN)
│   ├── parallel.py           # DataParallel, shard_with_mask, masked_mean
│   ├── strategies.py         # causal_pde_loss, grad_norm_weights, lbfgs_refine, pcgrad_combine, ALM
│   └── model_parallel.py     # ModelParallel  (split FBPINN subdomains across devices)
│
├── diagnostics/              # method-agnostic training & network diagnostics
│   ├── core.py               # Problem adapter, param_groups, flax_hidden_fn, generic_hidden_fn
│   ├── blocks.py             # LossBlock, problem_from_{blocks,pinnloss,steady_loss,operator_loss}
│   ├── balance.py            # gradient_conflict, term_ntk, block_jacobian
│   ├── profile.py            # residual / error profiles, causal weights, concentration
│   ├── monitor.py            # TrainingMonitor, best_so_far, iterations_to
│   ├── curvature.py          # sharpness, n_eps, kappa_10, Jacobi scaling, Gauss-Newton fidelity
│   ├── kernel.py             # residual NTK, drift
│   ├── landscape.py          # filter-normalised 1-D / 2-D slices, extrema count
│   ├── representation.py     # feature_gram, erank, saturation, linear_probe, linear_cka, ablation
│   ├── design.py             # output_layer_refit, refit_pruning, offgrid_residual_ratio
│   ├── spectral.py           # amplitude / radial spectra, energy_fraction_below, spectral_error
│   ├── modal.py              # sine coefficients, modal error, modal tangent kernel
│   ├── advice.py             # interpret, Finding, to_markdown (rules -> findings)
│   └── report.py             # run_checkpoint + Config (all checkpoint diagnostics -> json/npz/md)
│
├── config/
│   └── loader.py             # load_config, generate_sweep_configs, cfg_get
│
├── benchmark_utils/
│   ├── evaluators.py         # per-problem evaluators with exact solutions
│   ├── benchmark_suite.py    # BenchmarkResult, BenchmarkRunner
│   └── report.py             # plots, CSV, Markdown report generation
│
├── utils/
│   ├── io.py                 # save_predictions (NPZ archives)
│   ├── sampling.py           # safe_choice (replace-safe mini-batching)
│   ├── seed.py                # set_seed (Python + NumPy + JAX)
│   ├── checkpoint.py          # save_checkpoint, load_checkpoint, ModelPredictor
│   ├── restart.py             # RestartManager (snapshot + resume + done marker)
│   ├── timing.py              # fmt_train_time (JIT-aware training time reporting)
│   ├── metrics.py             # rel_l2, mse helpers
│   ├── plotting.py            # plot_losses, plot_ode_result
│   └── operator_datagen.py    # FD reference solvers + random ICs for operator examples
│
├── postprocess/
│   ├── plotting.py            # field / cbar / save_fig (shared matplotlib style)
│   ├── pulsatile.py           # PulsatilePredictor
│   └── operators.py           # plot_operator_loss, plot_prediction_1d/2d
│
└── __main__.py                # CLI entry point (python -m underPINN)
                                # sets XLA_PYTHON_CLIENT_PREALLOCATE=false before import jax
```

```{seealso}
{doc}`cli` documents the three-step recipe for registering a new problem in
`dispatch.py`.
```
