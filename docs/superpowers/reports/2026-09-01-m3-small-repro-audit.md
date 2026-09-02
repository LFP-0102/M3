# M3 小规模复现续跑与审计报告

## 结论

现有两日、三只深市股票的小规模 pipeline 已具备可运行产物：6 个分片、每片 20,000 条事件，tiny tokenizer/AR checkpoint、生成评估和报告均存在。此次续作补上了只读审计入口，并将分片明确标注为 `proxy_events`。这可以证明“工程管线跑通”，不能证明论文级 strict reproduction。

## 数据审计结果

- 6/6 分片通过事件、LOB、initial_state 的有限性和结构检查。
- 每片事件数均为 20,000（当前配置仍设置 `max_events_per_shard=20000`，不是全日全量）。
- LOB 两侧最佳价和 10 档结构完整；最佳买卖价正值覆盖率为 100%。
- 时间戳单调，最大相邻事件间隔约 1.33–2.22 秒；没有观察到午休级异常间隔，当前 `gap_policy=reset` 仍需在跨时段全量数据上重新核验。
- 撤单回链：5 个分片全部匹配；`20240102/000333.SZ` 为 3,475 条撤单中 1 条未匹配（约 0.029%），不能静默当作零误差。
- 训练 clip 越界率约 0.18%–0.68%，审计只报告不改值。
- 两个 `000333.SZ` 分片出现相对开盘价约 -0.98 的极端值，建议在扩展到全量数据前核对供应商价格字段/特殊订单语义。

## 评估结果与解释边界

已有评估包含 6 个窗口；h=1 收益 KS 均值约 0.0228，Wasserstein 约 4.20e-05。真实/生成绝对收益自相关分别约 0.048/0.079，峰度约 89/317。

但生成事件加单占比为 1.0，而真实约 0.871；生成峰度更高，且已有窗口日志报告过恒定 mid/NaN spread 等退化现象。原因更可能是样本极小、事件上限、tiny 模型和生成分布退化，而不是模型已复现论文结论。因此这些指标只能作为 smoke diagnostics，不能作为论文结果或经济含义结论。

## 审计方案需要修正的地方

1. 必须把 `proxy_events` 与 `strict_events` 分开写入 manifest、报告和论文表格；当前深市撤单证据链已核验，但换交易所/供应商后不能直接复用。
2. 撤单质量要同时报告总数、匹配数、未匹配数、零量数和异常类型比例；只报“有撤单”不够。
3. 滑动窗口的 `initial_state` 必须与窗口起点对齐；文件级状态不可静默广播。现有 dataset 已拒绝默认广播。
4. `delta_time_seconds` 的单位、午休策略和 clip 边界要作为显式配置/审计项，不能由代码自动猜测或替换。
5. 评估需要最低有效窗口门槛，并把恒定 mid、NaN spread、全加单生成列为退化告警；没有达到门槛时只报告 pipeline smoke，不报告“复现成功”。
6. 训练/验证/测试必须按交易日或月份严格时间切分。当前 2024-01-02 训练、2024-01-03 验证/测试只适合 smoke，不能代表论文的 2024-01 至 2025-11 / 2025-12 切分。

## 后续扩展方式

修改 `repro/configs/small_repro.json` 中的 `source_root`、`days`、`codes`/`constituents`、时间切分和事件上限；换数据源前先复核 `repro/wind_io.py` 的列位、价格量纲、成交/撤单语义。使用 `python repro/run_all.py --config <config> --stage prepare train evaluate audit report`，产物写入独立 `output_root`，不会覆盖原始数据和 released checkpoint。

---

# 2026-09-01 第二轮补充审查（"再看看"）

## 1. 原始数据没有丢失，但被"半迁移"到 data/raw，且 README 已过期

首轮末尾怀疑"原始 CSV 缺失"，第二轮核实后反转：原始 Wind CSV **仍在磁盘上**，只是自 15:59-16:01 起被部分移入 `data/raw/`，迁移**未完成且不对称**：

- `20240102/20240102/`：只剩 `000001.SZ`（3 个 CSV 齐全）；`000002.SZ`、`000333.SZ` 的目录已移入 `data/raw/20240102/20240102/`。
- `20240103/20240103/`：有 4758 个目录（2458 个 .SZ + 2300 个 .SH），但 `000001/000002/000333.SZ` 均不在根目录，全部在 `data/raw/20240103/20240103/`。
- `data/raw/20240102/20240102/000001.SZ` 是**空目录**（0 个 CSV），而根目录同名目录有 3 个 CSV —— 迁移在这一只股票上中断/遗漏，造成"两份残留、一份真空"。
- `data/raw/README.md` 仍写着"原始数据保留在项目根目录、这里不复制"，与磁盘现状不符，需要更新。

对账结果（6 个关键源）：

| 源 | 根目录 | data/raw |
|---|---|---|
| 20240102/000001.SZ | 3 CSV ✓ | 空目录 ✗ |
| 20240102/000002.SZ | — | 3 CSV ✓ |
| 20240102/000333.SZ | — | 3 CSV ✓ |
| 20240103/000001.SZ | — | 3 CSV ✓ |
| 20240103/000002.SZ | — | 3 CSV ✓ |
| 20240103/000333.SZ | — | 3 CSV ✓ |

## 2. manifest 与磁盘状态脱节（可复现性隐患）

`repro/outputs/small_repro/shards/manifest.json` 声称 6/6 分片 `status=ok`，`source_root=C:\Users\刘赋平\Desktop\M3`。但 prepare 的 skip-existing 逻辑（`repro/prepare.py` 307 行）只检查目标 events.npz 是否存在，不校验源 CSV 是否还在：

- 当前根目录只剩 `20240102/000001.SZ` 一个源。**若从零重跑（或 `--overwrite`），000002/000333 × 2 天共 5 个分片会 `missing_source`**，只有 000001.SZ 能重建。
- 产物仍在，因此平时重跑会被 `skipped_existing` 静默跳过，掩盖"源已不在配置指向的位置"这一事实。
- 修正方向：要么把 `data/raw/` 迁移完成并同步 `source_root`，要么把剩余 CSV 迁回根目录；同时建议 prepare 在 skip 前校验源 CSV 存在，并在 manifest 里记录实际 source 路径。

## 3. 修复代码已写入（18:48-18:53）但从未重新运行

这是第二轮最重要的发现。18:48-18:53 之间，以下文件被修改（git 未跟踪，均为新增/改动）：

- `model/vq_order_model/training/tokenizer_train.py`：在训练循环前增加**epoch 补足逻辑**（`epoch_count = max(epochs, ceil(max_steps / batches_per_epoch))`）—— 这正是首轮定位的"只训 29 步"根因的修复。
- `model/vq_order_model/training/ar_train.py`：把 `history.append(metrics)` 移到 validation 之后（首轮 H1 修复），使 history 包含 `val_*` 键。
- `repro/configs/small_repro.json`：`tokenizer_epochs` 从 1 改为 **54**。
- `repro/run_all.py`、`repro/train.py`、`repro/evaluate.py`、`model/vq_order_model/training/data.py` 同步更新。

但**所有产物都是修复前生成的旧版本**：tokenizer.pt（`global_step=29`，13:38）、ar_best.pt（accuracy=1.0，13:49）、evaluation.json（13:49）、report.md（15:21）。即：**修复已就位，却从未重跑**，当前全部评估指标仍然基于塌缩 tokenizer（代码 4714），继续不可信。

按修复后的 epoch 补足逻辑：29 batch/epoch × 54 epochs = 1566 ≥ 1500，tokenizer 将真正跑到 1500 步。但需重新执行 `run_all.py` 才能验证。

## 4. metadata.json 与 checkpoint 步数矛盾

- `metadata.json`：`tokenizer_steps: 1500`；`history.json`：tokenizer 段为**空列表**；`tokenizer.pt`：`global_step=29`。
- 三个来源对"tokenizer 到底训了几步"各说一词（1500 / 0 / 29），说明 metadata/history 的生成逻辑与 checkpoint 不一致，或产物来自不同次运行。修复后重跑时应一并核对三者一致。

## 5. 全量管线与 repro 管线语义不同（扩展前提）

`data/processed/processed_m3_two_day/` 是今天 11:43-12:02 生成的**全量代理数据**：800 只股票 × 2 天，每只约 9 万事件（CSI300∪CSI500，baostock 固定 2024-01-02 成分）。但它与 repro 分片语义不同：

- `processed_m3_two_day`：`action` 列**全部 = 1**（无撤单），`order_type` 另存原始委托类型 —— 是"全加单代理流"。
- repro 分片：`add_fraction ≈ 0.83-0.87`，撤单来自逐笔成交 code C 回链 —— 是"加单+撤单代理流"。

若要用全量 800 只做论文级训练，需要先决定 action 语义：沿用 processed_m3_two_day 会丢掉撤单结构；改用 repro 式撤单回链则需要全量逐笔成交跨文件回链的验证。

## 第二轮结论

代码层面的关键 bug（29 步塌缩、history 缺 val 键）**已有修复补丁，但未重跑**；数据层面存在**未完成的迁移**和 **manifest 与磁盘脱节**。当前磁盘上没有任何一份评估产物能代表修复后的代码。下一步建议：先补全迁移并更新 README/source_root，再用 `python repro/run_all.py --config repro/configs/small_repro.json` 全量重跑，之后核对 metadata/history/checkpoint 三者一致、tokenizer perplexity 达标（`tokenizer_health_check` 会拦下塌缩）。

