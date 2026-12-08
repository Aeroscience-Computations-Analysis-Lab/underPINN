"""DiagnosticsCallback — wire TrainingMonitor and run_checkpoint into any solver."""
from __future__ import annotations

from typing import Optional

from underPINN.callbacks.base import Callback
from underPINN.diagnostics.monitor import TrainingMonitor
from underPINN.diagnostics.report import Config, run_checkpoint


class DiagnosticsCallback(Callback):
    """Attach :class:`~underPINN.diagnostics.monitor.TrainingMonitor` and optional
    end-of-run :func:`~underPINN.diagnostics.report.run_checkpoint` to any
    :class:`~underPINN.core.base.BaseSolver`.

    Solvers that call ``_attach_checkpoint_callbacks`` populate ``solver_ref``
    automatically from ``TrainingConfig(callbacks=[...])``.
    """

    def __init__(
        self,
        problem,
        *,
        every: int = 200,
        out_dir: Optional[str] = None,
        grad_terms: bool = True,
        run_final_checkpoint: bool = True,
        checkpoint_cfg: Optional[Config] = None,
        solver_ref=None,
        verbose: bool = True,
    ):
        self.problem = problem
        self.every = max(1, int(every))
        self.out_dir = out_dir
        self.grad_terms = grad_terms
        self.run_final_checkpoint = run_final_checkpoint
        self.checkpoint_cfg = checkpoint_cfg
        self.solver_ref = solver_ref
        self.verbose = verbose

        self.monitor: Optional[TrainingMonitor] = None
        self.params0 = None
        self.ntk0 = None
        self.final_report: Optional[dict] = None
        self._last_epoch: int = 0

    def _ensure_monitor(self, params) -> None:
        if self.monitor is not None:
            return
        self.params0 = params
        self.monitor = TrainingMonitor(
            self.problem, params, every=self.every, grad_terms=self.grad_terms
        )
        if self.run_final_checkpoint and self.problem.residual_fn is not None:
            try:
                from underPINN.diagnostics.kernel import ntk
                cfg = self.checkpoint_cfg or Config()
                self.ntk0, _ = ntk(
                    self.problem, params, cfg.n_ntk, cfg.residual_weights
                )
            except Exception:  # noqa: BLE001
                self.ntk0 = None

    def on_epoch_end(self, epoch: int, logs: dict) -> None:
        if self.solver_ref is None:
            return
        params = self.solver_ref.params
        self._ensure_monitor(params)
        self._last_epoch = epoch
        self.monitor.update(epoch, params, train_loss=logs.get("loss"))

    def on_train_end(self, logs: dict) -> None:
        if self.solver_ref is None:
            return
        params = self.solver_ref.params
        self._ensure_monitor(params)
        self.monitor.update(self._last_epoch, params, train_loss=logs.get("loss"), force=True)
        if self.out_dir:
            import os
            os.makedirs(self.out_dir, exist_ok=True)
            self.monitor.save(os.path.join(self.out_dir, "monitor.npz"))
        if self.run_final_checkpoint:
            self.final_report = run_checkpoint(
                self.problem,
                params,
                params0=self.params0,
                ntk0=self.ntk0,
                cfg=self.checkpoint_cfg,
                out_dir=self.out_dir,
                step=self._last_epoch,
            )
            if self.verbose and "findings_md" in self.final_report:
                print(self.final_report["findings_md"])
