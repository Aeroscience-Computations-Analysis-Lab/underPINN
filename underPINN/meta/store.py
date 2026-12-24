"""Persistent quality-gated replay store for equation meta-models."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from flax import serialization


@dataclass
class FlowSnapshot:
    """Nondimensional snapshot of one converged PINN solve."""
    condition: np.ndarray
    coords: np.ndarray
    fields: np.ndarray
    ic_vals: np.ndarray
    bc_left: np.ndarray
    bc_right: np.ndarray
    log_fo: float
    phys_features: np.ndarray
    pde_residual: float
    tag: str = ""

    def __post_init__(self):
        self.condition = np.asarray(self.condition, dtype=np.float32)
        self.coords = np.asarray(self.coords, dtype=np.float32)
        self.fields = np.asarray(self.fields, dtype=np.float32)
        if self.fields.ndim == 1:
            self.fields = self.fields[:, None]
        self.ic_vals = np.asarray(self.ic_vals, dtype=np.float32)
        self.bc_left = np.asarray(self.bc_left, dtype=np.float32)
        self.bc_right = np.asarray(self.bc_right, dtype=np.float32)
        self.log_fo = float(self.log_fo)
        self.phys_features = np.asarray(self.phys_features, dtype=np.float32)
        self.pde_residual = float(self.pde_residual)


def _farthest_point_keep(conds: np.ndarray, k: int) -> List[int]:
    """Select *k* indices maximizing condition-space spread, always keeping the newest."""
    n = conds.shape[0]
    if n <= k:
        return list(range(n))
    mean = conds.mean(axis=0, keepdims=True)
    std = conds.std(axis=0, keepdims=True) + 1e-8
    c_norm = (conds - mean) / std

    selected = [n - 1]
    min_dist = np.linalg.norm(c_norm - c_norm[selected[0]], axis=1)
    min_dist[selected[0]] = -1.0

    for _ in range(k - 1):
        nxt = int(np.argmax(min_dist))
        selected.append(nxt)
        d = np.linalg.norm(c_norm - c_norm[nxt], axis=1)
        min_dist = np.minimum(min_dist, d)
        min_dist[nxt] = -1.0

    return sorted(selected)


def _resample_snapshot(snapshot: FlowSnapshot, n_points: int, seed: int) -> FlowSnapshot:
    """Deterministically resample ``(coords, fields)`` to exactly *n_points* rows."""
    n = snapshot.coords.shape[0]
    if n == n_points:
        return snapshot
    if n > n_points:
        idx = np.linspace(0, n - 1, n_points, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=n_points)
    return FlowSnapshot(
        condition=snapshot.condition,
        coords=snapshot.coords[idx],
        fields=snapshot.fields[idx],
        ic_vals=snapshot.ic_vals,
        bc_left=snapshot.bc_left,
        bc_right=snapshot.bc_right,
        log_fo=snapshot.log_fo,
        phys_features=snapshot.phys_features,
        pde_residual=snapshot.pde_residual,
        tag=snapshot.tag,
    )


class MetaReplayStore:
    """Disk-backed replay buffer with residual quality gating and diversity pruning."""

    def __init__(
        self,
        store_dir: str,
        max_entries: int = 128,
        max_residual: float = 1e-2,
        n_points: Optional[int] = None,
    ):
        self.store_dir = store_dir
        self.max_entries = max(1, int(max_entries))
        self.max_residual = float(max_residual)
        self.n_points: Optional[int] = None if n_points is None else max(1, int(n_points))
        self.snapshots: List[FlowSnapshot] = []

    def __len__(self) -> int:
        return len(self.snapshots)

    def ingest(
        self,
        snapshot: FlowSnapshot,
        max_residual: Optional[float] = None,
    ) -> bool:
        """Accept *snapshot* only if its PDE residual is finite and below threshold.

        When the store exceeds ``max_entries``, prune using greedy farthest-point
        selection in standardized condition space while always keeping the newest entry.
        """
        thresh = self.max_residual if max_residual is None else float(max_residual)
        if not np.isfinite(snapshot.pde_residual) or snapshot.pde_residual > thresh:
            return False

        if self.n_points is None:
            self.n_points = int(snapshot.coords.shape[0])
        elif snapshot.coords.shape[0] != self.n_points:
            snapshot = _resample_snapshot(
                snapshot, self.n_points, seed=len(self.snapshots)
            )

        self.snapshots.append(snapshot)
        if len(self.snapshots) > self.max_entries:
            conds = np.stack([s.condition for s in self.snapshots], axis=0)
            keep = _farthest_point_keep(conds, self.max_entries)
            self.snapshots = [self.snapshots[i] for i in keep]
        return True

    def save(self) -> Tuple[str, str]:
        """Persist replay snapshots to ``replay_buffer.npz`` and ``meta_info.json``."""
        os.makedirs(self.store_dir, exist_ok=True)
        npz_path = os.path.join(self.store_dir, "replay_buffer.npz")
        info_path = os.path.join(self.store_dir, "meta_info.json")

        if self.snapshots:
            np.savez(
                npz_path,
                condition=np.stack([s.condition for s in self.snapshots]),
                coords=np.stack([s.coords for s in self.snapshots]),
                fields=np.stack([s.fields for s in self.snapshots]),
                ic_vals=np.stack([s.ic_vals for s in self.snapshots]),
                bc_left=np.stack([s.bc_left for s in self.snapshots]),
                bc_right=np.stack([s.bc_right for s in self.snapshots]),
                log_fo=np.asarray([s.log_fo for s in self.snapshots], dtype=np.float32),
                phys_features=np.stack([s.phys_features for s in self.snapshots]),
                pde_residual=np.asarray(
                    [s.pde_residual for s in self.snapshots], dtype=np.float32
                ),
            )
        else:
            np.savez(npz_path, empty=np.array([1], dtype=np.int32))

        info = {
            "max_entries": self.max_entries,
            "max_residual": self.max_residual,
            "n_points": self.n_points,
            "n_snapshots": len(self.snapshots),
            "tags": [s.tag for s in self.snapshots],
        }
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)
        return npz_path, info_path

    def load(self) -> int:
        """Load replay snapshots from ``store_dir`` if present; return count loaded."""
        npz_path = os.path.join(self.store_dir, "replay_buffer.npz")
        info_path = os.path.join(self.store_dir, "meta_info.json")
        if not os.path.exists(npz_path):
            self.snapshots = []
            return 0

        tags: List[str] = []
        if os.path.exists(info_path):
            with open(info_path) as f:
                info = json.load(f)
            tags = list(info.get("tags", []))
            if info.get("n_points") is not None:
                self.n_points = int(info["n_points"])

        data = np.load(npz_path)
        if "empty" in data.files:
            self.snapshots = []
            return 0

        n = data["condition"].shape[0]
        if self.n_points is None and n > 0:
            self.n_points = int(data["coords"].shape[1])
        self.snapshots = [
            FlowSnapshot(
                condition=data["condition"][i],
                coords=data["coords"][i],
                fields=data["fields"][i],
                ic_vals=data["ic_vals"][i],
                bc_left=data["bc_left"][i],
                bc_right=data["bc_right"][i],
                log_fo=float(data["log_fo"][i]),
                phys_features=data["phys_features"][i],
                pde_residual=float(data["pde_residual"][i]),
                tag=tags[i] if i < len(tags) else "",
            )
            for i in range(n)
        ]
        return len(self.snapshots)

    def save_params(self, params, opt_state=None) -> str:
        """Save meta-model parameters (and optional optimizer state) as msgpack."""
        os.makedirs(self.store_dir, exist_ok=True)
        params_path = os.path.join(self.store_dir, "meta_params.msgpack")
        with open(params_path, "wb") as f:
            f.write(serialization.to_bytes(params))
        if opt_state is not None:
            opt_path = os.path.join(self.store_dir, "meta_opt.msgpack")
            with open(opt_path, "wb") as f:
                f.write(serialization.to_bytes(opt_state))
        return params_path

    def load_params(self, template_params, template_opt_state=None):
        """Restore meta-model parameters (and optional optimizer state) from msgpack."""
        params_path = os.path.join(self.store_dir, "meta_params.msgpack")
        with open(params_path, "rb") as f:
            params = serialization.from_bytes(template_params, f.read())
        if template_opt_state is None:
            return params
        opt_path = os.path.join(self.store_dir, "meta_opt.msgpack")
        with open(opt_path, "rb") as f:
            opt_state = serialization.from_bytes(template_opt_state, f.read())
        return params, opt_state
