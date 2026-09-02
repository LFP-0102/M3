# Golden 基线冻结（Frozen baseline）

本目录冻结了 **迁移前** `repro/outputs/small_repro` 的确定性产物，作为迁移等值验证的
对照基准。所有文件由旧 pipeline（`repro/run_all.py` + `configs/small_repro.json`，现
已退役）生成，迁移后的 `m3_platform` 必须复现这些文件（允许输出根路径前缀不同）。

## 内容

| 路径 | 生成阶段 | 说明 |
| --- | --- | --- |
| `shards/manifest.json` + `shards/<day>/<code>/events.npz` | prepare | 冻结日期 20240102/20240103 的分片（原始 Wind CSV 已移除，不可再生成） |
| `train/metadata.json` `train/history.json` `train/feature_clip.npz` | train(released_baseline) | 复用作者 checkpoint 的 baseline 模式产物 |
| `audit/audit.json` `audit/audit.md` | audit | 只读审计 |
| `evaluation/evaluation.json` | evaluate(GPU) | GPU 侧等值验证参考（路径前缀需归一化） |
| `report.md` | report | 报告参考 |

`ar_best.pt`/`ar_latest.pt`（= `model/base/best.pt` 副本）与 `tokenizer.pt`
（= `model/tokenizer/base/best.pt` 副本）未纳入——它们直接来自 `model/` 下已跟踪的
checkpoint。

## 路径前缀

冻结产物内嵌的输出根为 **相对路径** `repro\outputs\small_repro`（旧 pipeline 以相对
`--output-root` 运行）。等值比较时把新产物的输出根前缀归一化到该字符串即可。

## 使用

`repro/` 已退役（逻辑迁入 `src/m3_platform/`），等值对照基于冻结产物即可完成：

- CPU 确定性等值（train(released) + audit）：`python -m pytest tests/test_golden_cpu.py`
- GPU 等值（服务器，含 evaluate rollout）：`python qa/test_evaluate_golden.py --output-root <新产物根>`
  （对比 `evaluation/evaluation.json`，路径按后缀比较，数值用 rtol=1e-3 容差）
