"""Config-driven pipeline driver (migrated from ``repro/run_all.py``).

Stage order and guards are replicated exactly: prepare -> tokenize (only when
both tokenize and train are requested) -> train -> evaluate (skipped when
``evaluation.json`` exists unless forced) -> audit (errors when the manifest is
missing) -> report.  Each stage builds the same argv the legacy driver built and
calls the service's own argparse as the single authoritative parser.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Optional

from m3_platform.common.logging_utils import get_logger
from m3_platform.common.paths import resolve
from m3_platform.common.paths import DATA_DIR
from m3_platform.common.dataset_selection import discover_days_and_codes, resolve_dataset_root
from m3_platform.data_pipeline.convert.wind_csv import main as prepare_main
from m3_platform.data_pipeline.convert.parquet import ParquetConverter
from m3_platform.data_pipeline.convert.errors import PreparationError
from m3_platform.data_pipeline.split.strategies import by_days
from m3_platform.data_pipeline.tokenize import main as tokenize_main
from m3_platform.data_validation.service import run_audit as run_audit_service
from m3_platform.model_eval.report import write_report
from m3_platform.model_eval.service import main as evaluate_main
from m3_platform.model_train.service import main as train_main
from m3_platform.runtime_config.pipeline_config import M3Config
from m3_platform.runtime_config.preflight import PreflightReport
from m3_platform.runtime_config.data_config import expand_env_path
from m3_platform.common.run_context import RunContext
from m3_platform.data_pipeline.contract import DatasetManifest

logger = get_logger(logger_name="m3_platform.pipeline")

DEFAULT_STAGES = ["prepare", "train", "evaluate", "audit", "report"]

_NEW_TRAIN_FLAGS = [
    ("grad_accum_steps", "grad-accum-steps"),
    ("warmup_steps", "warmup-steps"),
    ("lr_schedule", "lr-schedule"),
    ("mixed_precision", "mixed-precision"),
    ("save_every", "save-every"),
    ("eval_every", "eval-every"),
    ("shuffle_seed", "shuffle-seed"),
    ("weight_decay", "weight-decay"),
    ("num_gpus", "num-gpus"),
    ("resume_path", "resume-path"),
]


def shard_paths(shard_root: Path, days: list[str]) -> list[str]:
    # Legacy NPZ layout: <day>/<code>/events.npz. Canonical Parquet layout:
    # events/day=<YYYYMMDD>/code=<CODE>/*.parquet.
    try:
        return by_days(shard_root, days)
    except FileNotFoundError:
        events_root = shard_root / "events"
        if not events_root.exists():
            raise
        result: list[str] = []
        for day in days:
            day_dir = events_root / f"day={day}"
            if not day_dir.exists():
                raise FileNotFoundError(f"{day_dir} missing; run the prepare stage first")
            result.extend(sorted(str(p) for p in day_dir.rglob("*.parquet")))
        if not result:
            raise FileNotFoundError(f"no parquet shards found for days={days}")
        return result


class M3Pipeline:
    def __init__(self, config: M3Config, output_root: Optional[Path] = None,
                 *, dataset_name: str | None = None, data_root: Optional[Path] = None,
                 days: Optional[list[str]] = None, codes: Optional[list[str]] = None,
                 source_format: str | None = None) -> None:
        self.dataset_name = dataset_name
        self.dataset_root: Optional[Path] = None
        if dataset_name:
            selected_data_root = data_root or (DATA_DIR / "raw")
            self.dataset_root = resolve_dataset_root(dataset_name, data_root=selected_data_root)
            discovered_days, discovered_codes = discover_days_and_codes(self.dataset_root, dataset_name=dataset_name)
            configured_days = list(config.prepare.days) if config.prepare is not None else []
            if not discovered_days and not days and not configured_days and config.data is None:
                raise ValueError(f"could not discover trading days in dataset: {self.dataset_root}")
            if config.prepare is not None:
                prep_updates = {"source_root": str(self.dataset_root), "dataset_root": str(self.dataset_root)}
                if source_format is not None:
                    prep_updates["source_format"] = source_format
                if days is not None:
                    prep_updates["days"] = days
                elif not config.prepare.days:
                    prep_updates["days"] = discovered_days
                if codes is not None:
                    prep_updates["codes"] = codes
                elif config.prepare.codes is None:
                    prep_updates["codes"] = discovered_codes or None
                config = config.model_copy(update={"prepare": config.prepare.model_copy(update=prep_updates)})
            if config.data is not None:
                data_updates = {"dataset_root": str(self.dataset_root), "manifest": str(self.dataset_root / "manifest.json")}
                if source_format is not None:
                    data_updates["source_format"] = source_format
                config = config.model_copy(update={"data": config.data.model_copy(update=data_updates)})
            if config.data is None:
                selected_days = days or discovered_days
                split_updates = {"train": selected_days, "val": selected_days, "test": selected_days}
                config = config.model_copy(update={"splits": config.splits.model_copy(update=split_updates)})
        self.config = config
        selected_root = output_root if output_root is not None else config.output_root
        self.output_root = resolve(expand_env_path(str(selected_root)))
        self.provenance = None

    @staticmethod
    def _display_path(path: Path) -> str:
        """Keep legacy artifacts portable when output_root was relative."""
        try:
            return str(path.relative_to(Path.cwd()))
        except ValueError:
            return str(path)

    def _capture_provenance(self) -> None:
        manifest_path = self.output_root / "shards" / "manifest.json"
        if not manifest_path.exists():
            return
        try:
            manifest = DatasetManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
            self.provenance = RunContext.capture(self.config, manifest, self.output_root)
            self.provenance.write(self.output_root)
        except Exception as exc:
            logger.warning("[provenance] capture failed: %s", exc)

    def run_preflight(self) -> PreflightReport:
        report = PreflightReport.validate(self.config, self.output_root)
        if report.warnings:
            logger.warning("[preflight] %s", "; ".join(report.warnings))
        report.raise_for_errors()
        logger.info("[preflight] passed")
        return report

    # -- prepare ------------------------------------------------------------
    def run_prepare(self, force: bool) -> Path:
        prep = self.config.prepare
        if prep is None:
            raise ValueError("prepare stage requested but config has no prepare section")
        shard_root = self.output_root / "shards"
        source_format = getattr(prep, "source_format", None)
        if source_format is None:
            raise ValueError("data format is required: pass --format/--source-format")
        source_root = self.dataset_root or resolve(getattr(prep, "dataset_root", None) or prep.source_root)
        logger.info("[prepare] started")
        if self.dataset_name:
            logger.info("[prepare] dataset: %s", self.dataset_name)
        logger.info("[prepare] format: %s", source_format)
        for day in prep.days:
            for code in prep.codes or []:
                logger.info("[prepare] processing %s/%s", day, code)
        if source_format == "parquet":
            try:
                result = self._run_parquet_prepare(source_root, shard_root, prep, force)
            except PreparationError:
                raise
            except Exception as exc:
                raise PreparationError(str(exc)) from exc
            logger.info("[prepare] completed")
            logger.info("[prepare] output: %s", self._display_path(result))
            return result
        if source_format in {"csv", "excel", "jsonl"}:
            from m3_platform.data_pipeline.convert.service import prepare_dataset
            try:
                prepare_dataset(source_format, source_root, shard_root, days=prep.days, codes=prep.codes, mapping=prep.mapping, force=force)
            except Exception as exc:
                if isinstance(exc, PreparationError):
                    raise
                raise PreparationError(str(exc)) from exc
            logger.info("[prepare] completed")
            logger.info("[prepare] output: %s", self._display_path(shard_root))
            return shard_root
        argv = [
            "--source-root", str(source_root),
            "--days", *prep.days,
            "--output", str(shard_root),
            "--sessions", prep.sessions,
            "--gap-policy", prep.gap_policy,
            "--price-scale", str(prep.price_scale),
        ]
        if prep.codes:
            argv += ["--codes", *prep.codes]
        if prep.constituents:
            argv += ["--constituents", str(resolve(prep.constituents))]
        if prep.max_events_per_shard:
            argv += ["--max-events", str(prep.max_events_per_shard)]
        if force:
            argv.append("--overwrite")
        argv.append("--strict-fail")
        try:
            prepare_main(argv)
        except PreparationError:
            raise
        except Exception as exc:
            raise PreparationError(str(exc)) from exc
        logger.info("[prepare] completed")
        logger.info("[prepare] output: %s", self._display_path(shard_root))
        return shard_root

    def _run_parquet_prepare(self, source_root: Path, shard_root: Path, prep, force: bool) -> Path:
        ParquetConverter().convert(source_root, shard_root, days=prep.days, codes=prep.codes, overwrite=force)
        return shard_root

    # -- tokenize -----------------------------------------------------------
    def run_tokenize(self, force: bool) -> Optional[Path]:
        """Offline-tokenize prepared shards into window files for streaming training."""
        cfg = self.config.tokenize
        if not cfg:
            return None
        tokenizer = resolve(cfg.tokenizer_checkpoint)
        if not tokenizer.exists():
            raise FileNotFoundError(f"tokenizer checkpoint not found: {tokenizer}")
        tokenized_root = self.output_root / "tokenized"
        for split_name in ("train", "val"):
            days = getattr(self.config.splits, split_name)
            if not days:
                continue
            out = tokenized_root / split_name
            argv = [
                "--tokenizer", str(tokenizer),
                "--shards", *shard_paths(self.output_root / "shards", days),
                "--output", str(out),
                "--window-size", str(cfg.window_size),
                "--stride", str(cfg.stride),
                "--batch-size", str(cfg.batch_size),
                "--device", str(cfg.device),
                "--dataset-manifest", str(self.output_root / "shards" / "manifest.json"),
            ]
            if force:
                argv.append("--overwrite")
            tokenize_main(argv)
        return tokenized_root

    # -- train --------------------------------------------------------------
    def _append_new_flags(self, argv: list[str], cfg) -> None:
        for key, flag in _NEW_TRAIN_FLAGS:
            value = getattr(cfg, key, None)
            if value is not None:
                argv += [f"--{flag}", str(value)]
        if cfg.gradient_checkpointing:
            argv.append("--gradient-checkpointing")

    def run_train(self) -> None:
        self.run_preflight()
        self._capture_provenance()
        cfg = self.config.train
        if cfg is None:
            raise ValueError("train stage requested but config has no train section")
        splits = self.config.splits
        shard_root = self.output_root / "shards"
        train_dir = self.output_root / "train"

        if cfg.tokenized_root:
            train_dir.mkdir(parents=True, exist_ok=True)
            train_root = resolve(cfg.tokenized_root)
            if not train_root.exists():
                raise FileNotFoundError(f"tokenized root not found: {train_root}; run the tokenize stage first")
            argv = [
                "--tokenized-root", str(train_root),
                "--output-dir", str(train_dir),
                "--model-size", cfg.model_size,
                "--window-size", str(cfg.window_size),
                "--batch-size", str(cfg.batch_size),
                "--ar-steps", str(cfg.ar_steps),
                "--ar-epochs", str(cfg.ar_epochs),
                "--lr", str(cfg.lr),
                "--seed", str(cfg.seed),
            ]
            if cfg.val_tokenized_root:
                val_root = resolve(cfg.val_tokenized_root)
                if val_root.exists():
                    argv += ["--val-tokenized-root", str(val_root)]
            self._append_new_flags(argv, cfg)
            logger.info(f"[train] streaming from {train_root} ({cfg.model_size})")
            train_main(argv)
            return
        if cfg.released_ar_checkpoint:
            train_dir.mkdir(parents=True, exist_ok=True)
            tokenizer_ref = resolve(cfg.tokenizer_checkpoint) if cfg.tokenizer_checkpoint else None
            if tokenizer_ref and tokenizer_ref.exists():
                import torch
                tok_payload = torch.load(tokenizer_ref, map_location="cpu", weights_only=False)
                clip = tok_payload.get("feature_clip")
                if isinstance(clip, dict):
                    import numpy as np
                    order = list(clip.get("feature_order", []))
                    wanted = ["relative_open_price", "log_volume", "delta_time_seconds"]
                    indices = [order.index(name) for name in wanted]
                    np.savez(train_dir / "feature_clip.npz", lower=np.asarray(clip["lower"], dtype=np.float32)[indices], upper=np.asarray(clip["upper"], dtype=np.float32)[indices])
            released_ar = resolve(cfg.released_ar_checkpoint)
            if not released_ar.exists():
                raise FileNotFoundError(f"released AR checkpoint not found: {released_ar}")
            shutil.copy2(released_ar, train_dir / "ar_best.pt")
            shutil.copy2(released_ar, train_dir / "ar_latest.pt")
            (train_dir / "metadata.json").write_text(json.dumps({
                "mode": "released_baseline",
                "tokenizer_checkpoint": str(tokenizer_ref) if tokenizer_ref else None,
                "ar_checkpoint": str(released_ar),
                "train_shards": [self._display_path(Path(p)) for p in shard_paths(self.output_root / "shards", splits.train)],
                "val_shards": [self._display_path(Path(p)) for p in shard_paths(self.output_root / "shards", splits.val)],
                "tokenizer_steps": 0,
                "ar_steps": 0,
                "model_size": "base",
                "window_size": cfg.window_size,
                "stride": cfg.stride,
                "seed": cfg.seed,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            (train_dir / "history.json").write_text(json.dumps({"tokenizer": [], "ar": []}, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info(f"[train] reusing released AR checkpoint {released_ar}")
            return
        argv = [
            "--train-shards", *shard_paths(shard_root, splits.train),
            "--output-dir", str(train_dir),
            "--model-size", cfg.model_size,
            "--window-size", str(cfg.window_size),
            "--stride", str(cfg.stride),
            "--batch-size", str(cfg.batch_size),
            "--tokenizer-steps", str(cfg.tokenizer_steps),
            "--tokenizer-batch-size", str(cfg.tokenizer_batch_size),
            "--tokenizer-epochs", str(cfg.tokenizer_epochs),
            "--ar-steps", str(cfg.ar_steps),
            "--ar-epochs", str(cfg.ar_epochs),
            "--lr", str(cfg.lr),
            "--seed", str(cfg.seed),
        ]
        if splits.val:
            argv += ["--val-shards", *shard_paths(shard_root, splits.val)]
        if cfg.tokenizer_checkpoint:
            argv += ["--tokenizer-checkpoint", str(resolve(cfg.tokenizer_checkpoint))]
        self._append_new_flags(argv, cfg)
        train_main(argv)

    # -- evaluate -----------------------------------------------------------
    def run_evaluate(self) -> Path:
        self.run_preflight()
        cfg = self.config.evaluate
        if cfg is None:
            raise ValueError("evaluate stage requested but config has no evaluate section")
        splits = self.config.splits
        shard_root = self.output_root / "shards"
        eval_dir = self.output_root / "evaluation"
        test_days = splits.test or splits.val
        train = self.config.train
        tokenizer_path = resolve(train.tokenizer_checkpoint) if train is not None and train.tokenizer_checkpoint else self.output_root / "train" / "tokenizer.pt"
        argv = [
            "--shards", *shard_paths(shard_root, test_days),
            "--tokenizer", str(tokenizer_path),
            "--ar-checkpoint", str(self.output_root / "train" / "ar_best.pt"),
            "--output-dir", str(eval_dir),
            "--num-windows", str(cfg.num_windows),
            "--prompt-tokens", str(cfg.prompt_tokens),
            "--gen-tokens", str(cfg.gen_tokens),
            "--temperature", str(cfg.temperature),
            "--seed", str(cfg.seed),
        ]
        evaluate_main(argv)
        return eval_dir

    # -- audit --------------------------------------------------------------
    def run_audit(self) -> Path:
        manifest_path = self.output_root / "shards" / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"{manifest_path} missing; run the prepare stage first")
        audit_dir = self.output_root / "audit"
        if self.provenance is None:
            self._capture_provenance()
        manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        audit_provenance = None if manifest_payload.get("legacy_npz") else self.provenance
        audit_manifest_path = manifest_path
        try:
            audit_manifest_path = manifest_path.relative_to(Path.cwd())
        except ValueError:
            pass
        feature_clip_path = self.output_root / "train" / "feature_clip.npz"
        try:
            feature_clip_path = feature_clip_path.relative_to(Path.cwd())
        except ValueError:
            pass
        run_audit_service(
            audit_manifest_path,
            feature_clip=feature_clip_path,
            audit_dir=audit_dir,
            provenance=audit_provenance,
        )
        logger.info(f"[audit] {audit_dir / 'audit.json'}")
        return audit_dir / "audit.json"

    # -- report -------------------------------------------------------------
    def write_report(self, elapsed_seconds: float) -> Path:
        if self.provenance is None:
            self._capture_provenance()
        report_path = write_report(self.config.model_dump(), self.output_root, self.output_root / "evaluation", elapsed_seconds, provenance=self.provenance)
        logger.info(f"[report] {report_path}")
        return report_path

    # -- run ----------------------------------------------------------------
    def run(self, stages: Optional[list[str]] = None, *, force: bool = False) -> None:
        started = time.time()
        stage_set = set(stages if stages is not None else DEFAULT_STAGES)

        if "preflight" in stage_set or (self.config.data is not None and ("prepare" in stage_set or "train" in stage_set or "evaluate" in stage_set)):
            self.run_preflight()
        if "prepare" in stage_set:
            self.run_prepare(force=force)
        if "tokenize" in stage_set and "train" in stage_set:
            self.run_tokenize(force=force)
        if "train" in stage_set:
            self.run_train()
        if "evaluate" in stage_set:
            eval_dir = self.output_root / "evaluation"
            if not (eval_dir / "evaluation.json").exists() or force:
                self.run_evaluate()
            else:
                logger.info(f"[evaluate] {eval_dir / 'evaluation.json'} exists; skipping (use --force)")
        if "audit" in stage_set:
            self.run_audit()
        if "report" in stage_set:
            self.write_report(time.time() - started)
