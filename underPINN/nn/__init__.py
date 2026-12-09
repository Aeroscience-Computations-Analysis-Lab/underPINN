"""underPINN.nn — neural-network architectures and the model factory.

``build_model`` / ``network_config`` are the single model-building path used by
the examples: new architectures (including neural operators) register once in
:mod:`underPINN.nn.factory` and become selectable from any case's YAML via
``network.type``.
"""
from underPINN.nn.factory import build_model, network_config
from underPINN.nn.embeddings import FourierEmbed, HardConstraintWrapper, PeriodicInput
from underPINN.nn.mlp import (
    MLP,
    GatedMLP,
    FourierMLP,
    TemporalFourierMLP,
    SIREN,
)
from underPINN.nn.kan import ChebyKAN, BSplineKAN, refine_bspline_kan
from underPINN.nn.pirate import PirateNet, pirate_output_init
from underPINN.nn.sequence import PINNsFormer, PINNMamba
from underPINN.nn.attention import (
    AdditiveAttention,
    DotProductAttention,
    HybridAttention,
    SimpleGate,
    get_attention,
)
from underPINN.nn.subdomain import SubdomainNetwork
from underPINN.nn.fbpinn import (
    FBPINN,
    StackedFBPINN,
    stack_fbpinn_params,
    unstack_fbpinn_params,
)
from underPINN.nn.operators import (
    FNO1D,
    FNO2D,
    FNO3D,
    DeepONet1D,
    PODDeepONet,
    SpectralConv3d,
    CVit,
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

__all__ = [
    "build_model",
    "network_config",
    "FourierEmbed",
    "HardConstraintWrapper",
    "PeriodicInput",
    "MLP",
    "GatedMLP",
    "FourierMLP",
    "TemporalFourierMLP",
    "SIREN",
    "ChebyKAN",
    "BSplineKAN",
    "refine_bspline_kan",
    "PirateNet",
    "pirate_output_init",
    "PINNsFormer",
    "PINNMamba",
    "AdditiveAttention",
    "DotProductAttention",
    "HybridAttention",
    "SimpleGate",
    "get_attention",
    "SubdomainNetwork",
    "FBPINN",
    "StackedFBPINN",
    "stack_fbpinn_params",
    "unstack_fbpinn_params",
    "FNO1D",
    "FNO2D",
    "FNO3D",
    "SpectralConv3d",
    "DeepONet1D",
    "PODDeepONet",
    "compute_pod_basis",
    "CVit",
    "cvit_grid_predict",
    "DivergenceFree2D",
    "DivergenceFree3D",
    "dealias_23",
    "leray_project_2d",
    "leray_project_3d",
    "spectral_derivative_1d",
    "spectral_grad_2d",
    "spectral_laplacian_2d",
]
