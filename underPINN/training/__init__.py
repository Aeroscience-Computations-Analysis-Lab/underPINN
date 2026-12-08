"""underPINN.training — collocation-point management and training algorithms.

Four distinct concerns live here:

* **Adaptive collocation** (``resample.py``) — RAR-D resampling that moves
  collocation points toward high-residual regions during training.
* **Second-order training** (``natural_gradient.py``) — Levenberg-Marquardt-damped
  Gauss-Newton / natural-gradient optimization, an alternative to the Adam-based
  solvers for small, ill-conditioned problems.
* **Data parallelism** (``parallel.py``) — splitting each mini-batch across
  devices with replicated parameters; enabled per run via
  ``TrainingConfig(data_parallel=True)``.
* **Model parallelism** (``model_parallel.py``) — splitting an FBPINN's
  subdomain networks across devices; enabled per run via
  ``TrainingConfig(model_parallel=True)``.
"""

from underPINN.training.model_parallel import (
    ModelParallel,
    make_model_parallel,
    model_parallel_from_cfg,
    model_parallel_kwargs,
)
from underPINN.training.natural_gradient import (
    gauss_newton_cg_step,
    gauss_newton_step,
    train_gauss_newton,
    train_gauss_newton_cg,
)
from underPINN.training.parallel import (
    DataParallel,
    data_parallel_from_cfg,
    data_parallel_kwargs,
    make_data_parallel,
    masked_mean,
    pad_to_multiple,
    pad_to_multiple_with_mask,
)
from underPINN.training.resample import rar_d_resample, rar_d_resample_split

__all__ = [
    "DataParallel",
    "data_parallel_from_cfg",
    "data_parallel_kwargs",
    "gauss_newton_cg_step",
    "gauss_newton_step",
    "make_data_parallel",
    "make_model_parallel",
    "masked_mean",
    "ModelParallel",
    "model_parallel_from_cfg",
    "model_parallel_kwargs",
    "pad_to_multiple",
    "pad_to_multiple_with_mask",
    "rar_d_resample",
    "rar_d_resample_split",
    "train_gauss_newton",
    "train_gauss_newton_cg",
]
