"""Runtime run-context.

Deliberately lighter than XJTU-ODPlatform's RunContext: it carries stage,
creation timestamp and an optional output root, and does NOT create
auto-incremented experiment subdirectories (the M3 output-directory contract
is fixed at ``<output_root>/{shards,train,evaluation,audit}``).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from typing import Any


class RunContext:
    def __init__(self, stage: str, output_root: Path | None = None) -> None:
        if not stage:
            raise ValueError("stage 不能为空")
        self.stage = stage
        self.output_root = Path(output_root) if output_root is not None else None
        self.started_at = datetime.now()
        self.provenance: dict[str, Any] = {}

    @classmethod
    def capture(cls, config: Any, dataset_manifest: Any, output_root: Path) -> "RunContext":
        """Capture immutable run provenance without requiring network access."""
        ctx = cls("pipeline", output_root)
        try:
            resolved = config.model_dump(mode="json")
        except AttributeError:
            resolved = dict(config)
        train = resolved.get("train") or {}
        dist = resolved.get("distributed") or {}
        world_size = int(os.environ.get("WORLD_SIZE") or dist.get("expected_world_size") or 1)
        try:
            git_revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=str(Path.cwd()), stderr=subprocess.DEVNULL, text=True
            ).strip() or "unknown"
        except Exception:
            git_revision = "unknown"
        try:
            import importlib.metadata as metadata
            pytorch_version = metadata.version("torch")
        except Exception:
            pytorch_version = "unknown"
        cuda_version = "unknown"
        cuda_available = False
        try:
            import torch
            pytorch_version = getattr(torch, "__version__", pytorch_version)
            cuda_version = getattr(getattr(torch, "version", None), "cuda", None) or "unknown"
            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            pass
        manifest_hash = dataset_manifest.manifest_hash() if hasattr(dataset_manifest, "manifest_hash") else None
        dataset_content_hash = getattr(dataset_manifest, "dataset_content_hash", None)
        if dataset_content_hash is None and isinstance(dataset_manifest, dict):
            dataset_content_hash = dataset_manifest.get("dataset_content_hash")
        ctx.provenance = {
            "created_at": ctx.created_at,
            "stage": ctx.stage,
            "config": resolved,
            "resolved_config": resolved,
            "config_hash": hashlib.sha256(json.dumps(resolved, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
            "git_revision": git_revision,
            "python_version": platform.python_version(),
            "pytorch_version": pytorch_version,
            "cuda_version": cuda_version,
            "cuda_available": cuda_available,
            "world_size": world_size,
            "rank": int(os.environ.get("RANK", "0")),
            "seed": train.get("seed"),
            "event_mode": getattr(dataset_manifest, "event_mode", None) if not isinstance(dataset_manifest, dict) else dataset_manifest.get("event_mode"),
            "manifest_hash": manifest_hash,
            "dataset_content_hash": dataset_content_hash,
        }
        return ctx

    def write(self, output_root: Path | None = None) -> Path:
        """Atomically persist ``run_context.json`` and return its path."""
        root = Path(output_root) if output_root is not None else self.output_root
        if root is None:
            raise ValueError("RunContext 未设置 output_root")
        root.mkdir(parents=True, exist_ok=True)
        target = root / "run_context.json"
        if self.provenance:
            self.provenance["run_context_path"] = str(target)
        payload = self.provenance or {"created_at": self.created_at, "stage": self.stage}
        fd, tmp_name = tempfile.mkstemp(prefix=".run_context.", suffix=".tmp", dir=str(root))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        finally:
            try:
                Path(tmp_name).unlink(missing_ok=True)
            except Exception:
                pass
        return target

    @property
    def created_at(self) -> str:
        return self.started_at.isoformat(timespec="seconds")

    def artifact_path(self, *parts: str) -> Path:
        if self.output_root is None:
            raise ValueError("RunContext 未设置 output_root")
        path = self.output_root.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def __enter__(self) -> "RunContext":
        if self.output_root is not None:
            self.output_root.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        return False
