"""Markdown pipeline report builder (verbatim from the legacy driver ``write_report``).

``config`` is the resolved pipeline config as a plain dict (the orchestrator
passes ``M3Config.model_dump()``); the report markup is unchanged, including the
historical "repro/wind_io.py" pointer, so ``report.md`` stays byte-identical.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


def write_report(config: dict, output_root: Path, eval_dir: Path, elapsed_seconds: float, *, provenance=None) -> Path:
    manifest = json.loads((output_root / "shards" / "manifest.json").read_text(encoding="utf-8"))
    metadata = json.loads((output_root / "train" / "metadata.json").read_text(encoding="utf-8"))
    evaluation = json.loads((eval_dir / "evaluation.json").read_text(encoding="utf-8"))
    summary = evaluation["summary"]

    lines: list[str] = []
    lines.append("# M3 小规模复现报告（small-scale reproduction）\n")
    lines.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}，总耗时 {elapsed_seconds:.0f}s\n")
    lines.append("\n## 数据与划分\n")
    lines.append(f"- 原始数据根：`{manifest['source_root']}`；事件编码：{manifest['paper_encoding']['format']} "
                 f"（action 1=add/0=cancel，side 1=bid/0=ask，价格锚=日开盘价，价格单位=元，量=股）")
    lines.append(f"- 时段过滤：{manifest['sessions']}；会话间隔策略：{manifest['gap_policy']}（reset=每个时段首笔 Δτ=0）")
    lines.append(f"- train 天：{config['splits'].get('train')}；val 天：{config['splits'].get('val')}；test 天：{config['splits'].get('test') or config['splits'].get('val')}\n")
    if provenance is not None:
        data = getattr(provenance, "provenance", provenance)
        mode = data.get("event_mode", manifest.get("event_mode", "unknown"))
        lines.append("\n## 可复现性指纹\n")
        lines.append(f"- event_mode：`{mode}`；manifest_hash：`{data.get('manifest_hash', manifest.get('manifest_hash', 'unknown'))}`；dataset_content_hash：`{data.get('dataset_content_hash', manifest.get('dataset_content_hash', 'unknown'))}`")
        lines.append(f"- git revision：`{data.get('git_revision', 'unknown')}`；Python：`{data.get('python_version', 'unknown')}`；PyTorch：`{data.get('pytorch_version', 'unknown')}`；CUDA：`{data.get('cuda_version', 'unknown')}`；world-size：`{data.get('world_size', 'unknown')}`；seed：`{data.get('seed', 'unknown')}`\n")
        if data.get("run_context_path"):
            lines.append(f"- 运行上下文：`{data['run_context_path']}`\n")
    lines.append("\n## 分片审计\n")
    lines.append("| 分片 | 事件数 | 开盘价 | 加单占比 | 加单中买占比 | Δτ p95 (s) | Δτ max (s) | 撤单匹配失败 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for shard in manifest["shards"]:
        if shard.get("status") != "ok":
            lines.append(f"| {shard['day']}/{shard['code']} | {shard.get('status')} | - | - | - | - | - | - |")
            continue
        audit = shard["audit"]
        lines.append(
            f"| {shard['day']}/{shard['code']} | {shard['events']} | {shard['open_price']:.2f} "
            f"| {audit['add_fraction']:.3f} | {audit['buy_fraction_among_adds']:.3f} "
            f"| {audit['delta_time_seconds']['p95']:.3f} | {audit['delta_time_seconds']['max']:.1f} "
            f"| {audit['cancels_unmatched']} |"
        )
    lines.append("\n## 训练\n")
    lines.append(f"- tokenizer：{metadata['tokenizer_steps']} steps；AR：model_size={metadata['model_size']}，"
                 f"window={metadata['window_size']}，stride={metadata['stride']}，steps={metadata['ar_steps']}，seed={metadata['seed']}")
    recipe_parts = [f"{k}={metadata[k]}" for k in ("grad_accum_steps", "warmup_steps", "lr_schedule", "mixed_precision") if k in metadata]
    if metadata.get("num_gpus"):
        recipe_parts.append(f"gpus={metadata['num_gpus']}")
    if recipe_parts:
        lines.append(f"- 训练配方：{'，'.join(recipe_parts)}")
    if metadata.get("train_shards"):
        lines.append(f"- train shards：{', '.join('/'.join(Path(p).parts[-3:]) for p in metadata['train_shards'])}")
    elif metadata.get("tokenized_root"):
        lines.append(f"- 数据：流式窗口 `{metadata['tokenized_root']}`（shuffle_seed={metadata.get('shuffle_seed')}）")
    if metadata.get("mode") == "released_baseline":
        lines.append("- 本次为 released baseline：tokenizer 与 AR 均直接复用作者 checkpoint，未执行本地训练。")
    elif metadata.get("val_shards"):
        lines.append("- ar_best.pt 由验证损失选择（val=独立交易日）")
    lines.append("\n## 评估（生成 vs 真实，同一初始盘口重放）\n")
    lines.append(f"- 窗口有效性：总计 {summary.get('windows_total', summary.get('windows', 0))}，"
                 f"有效 {summary.get('windows_valid', summary.get('windows', 0))}，"
                 f"退化 {summary.get('degenerate_windows', 0)}；以下汇总仅使用有效窗口。\n")
    lines.append("| 指标 | real | generated |")
    lines.append("| --- | ---: | ---: |")
    lines.append(f"| KS(收益率, h=1) | - | {summary['ks_horizon1']:.4f} |")
    lines.append(f"| Wasserstein(收益率, h=1) | - | {summary['wasserstein_horizon1']:.4f} |")
    lines.append(f"| |收益|自相关 | {summary['real_abs_return_autocorr']:.4f} | {summary['generated_abs_return_autocorr']:.4f} |")
    lines.append(f"| 峰度 | {summary['real_kurtosis']:.2f} | {summary['generated_kurtosis']:.2f} |")
    lines.append(f"| 加单占比 | {summary['add_fraction_real']:.3f} | {summary['add_fraction_generated']:.3f} |")
    lines.append(f"| KS(相对开盘价, 加单) | - | {summary['ks_rel_price_adds']:.4f} |")
    lines.append(f"| KS(log 量, 加单) | - | {summary['ks_log_volume_adds']:.4f} |")
    lines.append(f"| KS(Δτ) | - | {summary['ks_delta_time']:.4f} |")
    lines.append("\n### 逐窗口曲线\n")
    for plot in evaluation.get("plots", []):
        rel = Path(plot).relative_to(output_root) if Path(plot).is_absolute() else Path(plot)
        lines.append(f"![{rel}](<{rel.as_posix()}>)")
    lines.append("\n## 标注与局限（重要）\n")
    if provenance is not None and getattr(provenance, "provenance", provenance).get("event_mode") == "strict_events":
        lines.append("- 本次数据标记为 `strict_events`；是否达到论文规模仍取决于数据覆盖范围与训练配置。")
    else:
        lines.append("- 本报告是**小规模 pipeline 复现**（单/双日、少数股票、tiny 模型），不是论文规模的 strict reproduction。")
    lines.append("- 事件流为严格加单+撤单组合（撤单来自逐笔成交成交代码'C'，经交易所委托号回链，证据见 repro/wind_io.py）；"
                 "委托类型'0'按限价加单、'1'按市价加单处理，'U'等罕见类型跳过并计数。")
    lines.append("- 20240102/20240103 位于论文训练窗口（2024-01 起）内：若改用 released tokenizer/checkpoint 评估本数据，存在训练集污染，需另行标注。")
    lines.append("- 生成温度=1.0、窗口/prompt 长度、评估窗口数见 evaluation.json 的 config 段。")
    audit_path = output_root / "audit" / "audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        lines.append(f"- 只读审计：{audit['summary']['ok']}/{audit['summary']['shards']} 个分片通过有限性/结构检查；"
                     f"{audit['summary']['degraded']} 个分片存在恒定 mid 退化。详见 `audit/audit.md`。")
    report_path = output_root / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
