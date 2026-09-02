# M3 复现项目使用操作手册

> 适用对象：首次接触本项目的使用者和企业交付方工程师。
> 配套文档：命令速查见 `docs/CLI_COMMANDS.md`，数据格式细节见 `docs/DATASET_GUIDE.md`，
> 服务器交付流程见 `docs/OPERATIONS_RUNBOOK.md`，交付验收状态见 `docs/交付问题清单.md`。

---

## 目录

1. [项目是做什么的：一页概念图](#1-项目是做什么的一页概念图)
2. [安装](#2-安装)
3. [五分钟快速上手（小规模复现）](#3-五分钟快速上手小规模复现)
4. [核心概念：阶段、配置与输出目录](#4-核心概念阶段配置与输出目录)
5. [模型选择、切换与 checkpoint 配套](#5-模型选择切换与-checkpoint-配套)
6. [模块 A：数据准备 m3-prepare](#6-模块-a数据准备-m3-prepare)
7. [模块 B：离线 tokenize m3-tokenize](#7-模块-b离线-tokenize-m3-tokenize)
8. [模块 C：训练 m3-train](#8-模块-c训练-m3-train)
9. [模块 D：评估 m3-evaluate](#9-模块-d评估-m3-evaluate)
10. [模块 E：数据校验 m3-validate](#10-模块-e数据校验-m3-validate)
11. [模块 F：报告 m3-report](#11-模块-f报告-m3-report)
12. [模块 G：一键管线 m3-run 与 preflight](#12-模块-g一键管线-m3-run-与-preflight)
13. [模块 H：配置生成 m3-gen-config](#13-模块-h配置生成-m3-gen-config)
14. [多卡训练：torchrun 与 Slurm](#14-多卡训练torchrun-与-slurm)
15. [测试与等值验证](#15-测试与等值验证)
16. [底层包 vq_order_model 与示例脚本](#16-底层包-vq_order_model-与示例脚本)
17. [常见问题与故障排查](#17-常见问题与故障排查)

---

## 1. 项目是做什么的：一页概念图

本项目是 M3（市场微观结构生成式基础模型）的工程化复现。整条链路：

```
原始行情数据                平台层 m3_platform                     交付物
┌──────────┐   m3-prepare   ┌──────────────┐   m3-train    ┌──────────┐
│ Wind CSV │ ────────────▶ │ canonical 分片 │ ───────────▶ │ AR 模型   │
│ CSV/XLSX │  (列映射转换)  │ (NPZ/Parquet  │  (VQ tokenizer│ checkpoint│
│ JSONL    │               │  + manifest)  │  + LOB 条件 AR)│          │
│ Parquet  │               └──────┬───────┘               └────┬─────┘
└──────────┘                      │ m3-validate                 │ m3-evaluate
                                  ▼                            ▼
                            audit/audit.json          evaluation/evaluation.json
                                  └──────── m3-report ─────────┘
                                          ▼
                                    report.md（复现报告）
```

两个 Python 包：

- **`m3_platform`**（`src/m3_platform/`）：平台层，负责数据管线、配置、校验、训练/评估
  服务和全部 `m3-*` 命令。日常操作只跟它打交道。
- **`vq_order_model`**（`model/vq_order_model/`）：作者发布的模型实现（VQ tokenizer +
  LOB 前缀自回归模型），保留了模型主体，只加了分布式训练等最小工程补丁（差异清单见
  `model/README.md` 末尾）。一般不直接调用，想看模型细节或跑独立小实验时用。

本项目还包含一个用于评估的**撮合回放引擎**（`vq_order_model.evaluation.matching_engine`）。
它不是神经网络 checkpoint，而是按论文事件编码和 LOB 规则实现的订单簿回放器：模型生成事件，
撮合引擎再计算成交、剩余挂单和 mid-price。除非你要改撮合语义，否则日常使用不需要单独调用它。

## 2. 安装

```bash
# 方式一：开发安装（本仓库内，改代码即生效）
pip install -e .

# 方式二：交付 wheel 安装（服务器/客户环境）
pip install m3_platform-0.1.0-py3-none-any.whl

# 固定版本环境（推荐，Python 3.11/3.12）
pip install -r requirements.lock

# 可选功能
pip install 'm3-platform[excel]'    # Excel 输入（pandas + openpyxl）
pip install 'm3-platform[parquet]'  # Parquet 路径（pyarrow>=14）
```

验证安装：

```bash
m3-validate --list-checks     # 应列出 6 个已注册 check
python -c "import m3_platform, vq_order_model; print('ok')"
```

## 3. 五分钟快速上手（小规模复现）

前提：作者 checkpoint 存在（`model/base/best.pt`、`model/tokenizer/base/best.pt`），并且数据集
按 `data/raw/<dataset_name>/` 放置。数据集不写入配置文件，而是在命令行用名称选择。

例如当前移动后的数据集是 `data/raw/20260105/`，目录下直接放各股票目录：

```text
data/raw/20260105/000001.SZ/行情.csv
data/raw/20260105/000001.SZ/逐笔委托.csv
data/raw/20260105/000001.SZ/逐笔成交.csv
```

使用数据集名运行完整小规模管线：

```bash
# 在仓库根目录执行；从 data/raw/20260105/ 读取，只先处理一只股票
m3-run --config configs/small_repro.json --dataset 20260105 --format wind_csv \
  --days 20260105 --codes 000001.SZ
```

如果省略 `--days` 或 `--codes`，程序会自动发现并处理该数据集下的全部日期或股票；
全市场数据量较大，本机建议始终先显式指定少量日期和股票。

日期和股票可以作为临时筛选条件：

```bash
m3-run --config configs/small_repro.json \
  --dataset wind_2024 --format wind_csv \
  --days 20240102 20240103 --codes 000001.SZ 000333.SZ
```

Windows PowerShell 写法：

```powershell
m3-run --config configs/small_repro.json `
  --dataset 20260105 --format wind_csv `
  --days 20260105 --codes 000001.SZ 000002.SZ
```

完整数据或外部数据集同样只传数据集名称和格式，固定从仓库的 `data/raw/<dataset>/` 读取。
不要把具体数据集路径硬编码进配置文件或仓库提交。

跑完后查看产物：

```
repro/outputs/small_repro/
├── shards/20240102/000001.SZ/events.npz   # prepare：按 日/股票 分片
├── shards/manifest.json                    #   数据清单（含 hash）
├── train/ar_best.pt, ar_latest.pt          # train：checkpoint
├── train/history.json, metadata.json       #   训练历史与元数据
├── evaluation/evaluation.json              # evaluate：rollout 指标
├── audit/audit.json, audit.md              # audit：数据校验结果
└── report.md                               # report：复现报告
```

small_repro 配置默认走 **released baseline 模式**（复用作者 checkpoint，不真正训练），
所以在 CPU 上几分钟即可完成，用于验证管线正确性。真正训练见第 8 节。

> 说明：本机只适合跑 smoke test、baseline 评估和 tiny 小实验；完整数据、`base` 以上模型和多卡
> 训练应在有足够 CPU 内存/显存的 Linux 服务器上运行。指南仍给出完整路径，但不意味着当前电脑
> 一定能执行这些命令。

## 4. 核心概念：阶段、配置与输出目录

### 4.1 阶段（stage）

| 阶段 | 命令 | 作用 | 产物 |
|---|---|---|---|
| preflight | `m3-run --stage preflight` | 训练前体检：数据/hash/配置一致性检查 | 控制台报告，失败即退出 |
| prepare | `m3-prepare` | 外部格式 → canonical 分片 | `shards/` + `manifest.json` |
| tokenize | `m3-tokenize` | 分片 → 窗口文件（流式训练前置） | `tokenized/{train,val}/` |
| train | `m3-train` | 训练 VQ tokenizer + AR 模型 | `train/` 下 checkpoint |
| evaluate | `m3-evaluate` | 加载 AR 模型做生成 rollout + 指标 | `evaluation/evaluation.json` |
| audit | `m3-validate` | 只读数据校验 | `audit/audit.{json,md}` |
| report | `m3-report` | 汇总生成 markdown 报告 | `report.md` |

各阶段产物独立落盘，**可以分开重跑**（例如只重跑评估）：

```bash
m3-run --config configs/small_repro.json --dataset 20260105 --stage evaluate report
```

只要命令包含 `prepare`（默认的一键管线包含它），就必须同时传入 `--dataset` 和
`--format`；只运行已经准备好的 `train`、`evaluate`、`audit` 或 `report` 阶段时，
可以省略 `--format`。

### 4.2 配置文件

- 格式：JSON（`configs/small_repro.json`）或 YAML（`configs/full_repro.yaml` 等模板），
  语义一致。
- 每个 `m3-*` 命令都接受 `--config`；命令行参数只在值非 None 时覆盖配置字段——
  适合临时调参，不用改文件。
- YAML 支持 `${ENV_VAR}` 环境变量展开；数据集通过 `--dataset` 和 `--format` 选择，固定从
  `data/raw/<dataset>/` 读取：

```bash
export M3_OUTPUT_ROOT=/srv/m3/outputs           # 运行产物（不入 git）
```

Windows PowerShell 使用 `$env:` 语法：

```powershell
$env:M3_OUTPUT_ROOT = 'D:\m3\outputs'
```

完整数据模板面向 Linux/服务器环境；在 Windows 本机上建议只使用相对路径的
`small_repro.json` 做 baseline 或 tiny smoke test。

- 生成自己的配置模板：`m3-gen-config --output configs/my.yaml`（见第 13 节）。

### 4.3 配置结构速览

```yaml
output_root: ${M3_OUTPUT_ROOT}/m3-run   # 所有产物的根
data:            # 完整数据运行的数据契约（event_mode；路径由 --dataset 注入）
splits:          # 时间切分：strategy: time + train/val/test 日期列表
prepare:         # 通用处理参数；dataset/format 由命令行传入
tokenize:        # 离线 tokenize 参数（可选）
train:           # 模型规模/窗口/步数/优化器/分布式相关
evaluate:        # 窗口数/温度/种子
distributed:     # backend/expected_world_size/allow_world_size_change
```

**必填语义**（漏了会在 preflight 或运行时报错，这是设计行为）：
`splits.strategy` 必须显式声明（`time` 或 `random`）；完整 Parquet 数据集的 manifest 必须含
`event_mode`（`strict_events` 或 `proxy_events`）。运行完整配置时必须传 `--dataset` 和 `--format`。

## 5. 模型选择、切换与 checkpoint 配套

### 5.1 可用模型尺寸

| `model_size` | 约参数量 | 作者 AR checkpoint | 建议用途 | 资源提示 |
|---|---:|---|---|---|
| `tiny` | 10M | `model/tiny/best.pt` | 本机 smoke test、小数据实验 | CPU 可跑，速度最快 |
| `small` | 25M | `model/small/best.pt` | 单卡原型和中等规模实验 | 建议 GPU |
| `base` | 75M | `model/base/best.pt` | 作者 released baseline、服务器训练 | 需要更多显存/内存 |
| `large` | 366M | 未发布 | 服务器多卡训练 | 不要填写不存在的 released checkpoint |
| `xlarge` | 1.27B | 未发布 | 大规模研究/集群训练 | 需要专用多卡资源 |

作者只发布了 `tiny/small/base` 的 AR 权重，以及共享的
`model/tokenizer/base/best.pt` tokenizer；`large/xlarge` 只能从头训练，不能切换到作者
baseline。模型大小是结构选择，不是自动下载开关；运行时不会联网下载权重。

### 5.2 三种训练/使用模式

| 目标 | 配置/命令特征 | 是否更新权重 | 适合场景 |
|---|---|---|---|
| 作者 baseline | 设置 `released_ar_checkpoint` | 否 | 复现作者权重、验证管线 |
| 内存训练 | 清空 `released_ar_checkpoint`，不设置 `tokenized_root` | 是 | 小数据、本机实验 |
| 流式训练 | 清空 `released_ar_checkpoint`，设置 `tokenized_root` | 是 | 完整数据、大模型、服务器 |

### 5.3 如何切换模型

**A. 切换作者 baseline（不训练）**

配置中必须同时指定 tokenizer 和 AR checkpoint：

```yaml
train:
  tokenizer_checkpoint: model/tokenizer/base/best.pt
  released_ar_checkpoint: model/base/best.pt   # 改成 model/tiny/best.pt 或 model/small/best.pt
  model_size: base                              # baseline 的结构以 checkpoint 内配置为准
```

也可以临时覆盖，不修改配置文件：

```bash
# 评估作者 tiny baseline
m3-train --config configs/small_repro.json \
  --dataset 20260105 \
  --released-ar-checkpoint model/tiny/best.pt \
  --model-size tiny
m3-evaluate --config configs/small_repro.json --dataset 20260105
```

如果输出目录里已经有旧的评估结果，先换一个 `--output-root`；需要由管线强制重算时使用
`m3-run --stage evaluate --force`（`m3-evaluate` 本身没有 `--force` 参数）。

切换后请确认 AR checkpoint 与 tokenizer 配套，并删除或换用新的输出目录，避免把旧的
`train/ar_best.pt` 当成新模型。baseline 模式会把 checkpoint 复制到输出目录，
`metadata.json` 中的 `mode` 应为 `released_baseline`，`tokenizer_steps` 和 `ar_steps` 应为 0。

**B. 从头训练 tiny/small/base**

清空 released checkpoint；如果不设置 `tokenized_root`，使用内存模式：

```bash
# 本机推荐：tiny + 少量步数
m3-train --config configs/small_repro.json \
  --dataset 20260105 \
  --released-ar-checkpoint "" --model-size tiny \
  --tokenizer-steps 50 --ar-steps 300 --batch-size 8
```

`--model-size small` 或 `--model-size base` 只改变新建模型结构；它不会把已有
`ar_best.pt` 转换成另一个尺寸，也不会自动加载作者同尺寸权重。

**C. 服务器上训练 large/xlarge**

先用 `m3-tokenize` 生成窗口，再启用流式训练：

```bash
m3-tokenize --config configs/full_repro.yaml --dataset my_parquet_dataset \
  --dataset my_parquet_dataset \
  --tokenizer model/tokenizer/base/best.pt --device cuda
m3-train --config configs/full_repro.yaml \
  --dataset my_parquet_dataset \
  --tokenized-root /data/m3/outputs/tokenized/train \
  --model-size large --ar-steps 100000 \
  --mixed-precision bf16 --gradient-checkpointing
```

`xlarge` 的命令相同，只需把 `--model-size large` 改为 `xlarge`：

```bash
m3-train --config configs/full_repro.yaml \
  --dataset my_parquet_dataset \
  --tokenized-root /data/m3/outputs/tokenized/train \
  --model-size xlarge --ar-steps 100000 \
  --mixed-precision bf16 --gradient-checkpointing
```

两种大模型都应先完成 1–2 卡 smoke test，再提交长时间多卡作业。

### 5.4 切换前检查清单

1. checkpoint 文件确实存在，且没有把 tokenizer checkpoint 当作 AR checkpoint；
2. tokenizer 与 AR checkpoint 的 `codebook_size`、事件特征顺序一致；
3. 新旧运行使用不同 `output_root`，或先确认不会覆盖需要保留的产物；
4. 评估时当前输出目录的 `train/ar_best.pt` 确实是目标模型；
5. 改变卡数恢复训练时，显式处理 `distributed.allow_world_size_change`，并接受实验性标记。

## 6. 模块 A：数据准备 m3-prepare

职责：把任意支持的外部格式转换为 canonical 分片布局，并生成带双层 hash 的 manifest。
**5 种输入格式**共用一个出口：

```
<output_root>/shards/<day>/<code>/events.npz（小规模）
                    或 events.parquet（canonical Parquet）
<output_root>/shards/manifest.json
```

### 6.1 Wind CSV（深交所导出，本项目主路径）

```bash
m3-prepare --config configs/small_repro.json \
  --dataset 20260105 --format wind_csv
```

常用命令行参数（也可在 `prepare` 段设置通用处理参数）：

| 字段 | 含义 | 默认示例值 |
|---|---|---|
| `--dataset` | `data/raw/<dataset>/` 下的数据集名称 | `20260105` |
| `--format` | 原始数据格式（不会猜测） | `wind_csv` |
| `--days` / `--codes` | 要准备的日期与股票；省略时自动发现 | 自动发现 |
| `--max-events` | 单分片事件数上限 | `20000` |
| `--sessions` | `both` / `am` / `pm` | `both` |
| `--gap-policy` | 午休缺口处理：`reset` / `raw` | `reset` |
| `--price-scale` | 原始整数价格 → 元的除数（Wind 1e-4 元） | `10000.0` |

注意：转换器按深交所导出的**固定列布局**解析（列位详见
`src/m3_platform/data_pipeline/wind_io.py` 头部注释），换数据源前先核对列位、价格量纲、
撤单语义和交易时段（详见 `docs/DATASET_GUIDE.md`）。

### 6.2 Parquet（canonical 标准数据集，完整数据运行用）

```bash
m3-prepare --config configs/full_repro.yaml \
  --dataset my_parquet_dataset --format parquet
```

此模式**校验后原子复制**：输入已是 canonical 布局（按日/股票分区 + manifest），prepare
负责验证 schema、`event_mode` 和双层 hash（`manifest_hash` + `dataset_content_hash`），
确认无误后整体落盘。任何一个分区缺失/损坏都会一次性列出全部问题并以 `PreparationError`
失败，不会留下半成品。

### 6.3 通用表格：CSV / TSV / Excel / JSONL（新增的第一批适配器）

适合 Wind/Choice/iFinD/AkShare/Tushare/BaoStock 等"导出文件"。核心是**列映射**：在配置
`prepare.mapping` 里声明"标准字段 ← 你的列名"，一套代码覆盖所有表格类导出。

```bash
m3-prepare --config configs/sample_tabular.yaml \
  --dataset tabular --format csv
```

`sample_tabular.yaml` 中的 mapping 写法（右侧换成你的实际列名）：

```yaml
prepare:
  mapping:
    day: trade_date             # 日期（YYYYMMDD）
    code: symbol                # 股票代码
    times: timestamp            # 事件时间
    relative_open_price: relative_open_price   # 5 个事件标量字段
    log_volume: log_volume
    delta_time_seconds: delta_time_seconds
    action: action
    side: side
    lob: [lob_0, ..., lob_39]                 # 40 个 LOB 列（ask/bid 各 10 档 × 价/量）
    initial_state: [mid, best_bid, best_ask, time_since_open, open_price, return_from_open]
```

要点：

- **9 个标量字段 + 40 个 `lob` 列 + 6 个 `initial_state` 列全部必填**，缺一个就报错；
- Excel（`.xlsx/.xls`）需要 `pip install 'm3-platform[excel]'`；
- JSONL 每行一个 JSON 对象，键名即列名，同样走 mapping；
- 转换结果统一写 canonical Parquet + manifest，后续 tokenize/train/evaluate 与 Wind 路径
  完全一致。

### 6.4 prepare 的失败语义（重要）

- 任一请求的 day/code 缺失 → 收集**全部**缺失项后一次性抛 `PreparationError`，退出码 1，
  不写成功 manifest；
- 数据和 manifest 先写临时兄弟目录，全部完成后才 rename——中途失败不会污染已有产物；
- 已有产物 + 源缺失时标记 `missing_source`，不会静默跳过。

## 7. 模块 B：离线 tokenize m3-tokenize

职责：把（大）数据集预先切成训练窗口文件，让训练变成流式读取，内存占用与数据量无关。
**完整数据/大模型训练前必须先跑这一步**；小规模内存模式可以跳过。

```bash
m3-tokenize --config configs/full_repro.yaml \
  --tokenizer model/tokenizer/base/best.pt \
  --window-size 1024 --stride 256 --batch-size 8 --device cuda
```

产物：`<output_root>/tokenized/{train,val}/`，含自己的 `manifest.json`。
之后在 `train` 配置里设置 `tokenized_root` 指向该目录，训练自动进入流式模式。

## 8. 模块 C：训练 m3-train

### 8.1 三种模式（由配置自动选择）

| 模式 | 触发条件 | 用途 | 默认 batch / lr |
|---|---|---|---|
| released baseline | `released_ar_checkpoint` 已设置 | 复用作者 checkpoint 做评估/审计基线，**不训练** | — |
| 内存 | 未设置 `tokenized_root`，也无 released checkpoint | 小数据快速实验 | 8 / 3e-4 |
| 流式 | `tokenized_root` 已设置 | 完整数据、大模型 | 96 / 2e-4 |

### 8.2 单卡训练示例

```bash
# 内存模式小实验（覆盖 small_repro 的 baseline 设置，真正训练 tiny 模型）
m3-train --config configs/small_repro.json \
  --dataset 20260105 \
  --released-ar-checkpoint "" --model-size tiny \
  --ar-steps 300 --lr 3e-4 --batch-size 8

# 流式模式（先跑过 m3-tokenize）
m3-train --config configs/full_repro.yaml \
  --dataset my_parquet_dataset \
  --tokenized-root "$M3_OUTPUT_ROOT/m3-run/tokenized/train" \
  --model-size base --ar-steps 100000 --lr 2e-4 \
  --mixed-precision bf16 --gradient-checkpointing --save-every 500
```

常用参数分组：

- **模型**：`--model-size tiny|small|base|large|xlarge`、`--window-size`、`--stride`；
- **优化**：`--lr`、`--weight-decay`、`--lr-schedule constant|cosine`、`--warmup-steps`、
  `--grad-accum-steps`、`--mixed-precision none|bf16`；
- **显存**：`--gradient-checkpointing`（大模型省显存，速度换空间）；
- **数据切分覆盖**：`--train-days` / `--val-days`；
- **tokenizer**：`--tokenizer-steps 0` 表示复用 `tokenizer_checkpoint` 不重训。

### 8.3 checkpoint 与断点续训

产物：`<output>/train/` 下 `ar_best.pt`（验证损失最优）、`ar_latest.pt`（最新）、
`tokenizer.pt`、`history.json`、`metadata.json`，以及同目录 `run_context.json`
（运行指纹：配置快照、git/PyTorch/CUDA、manifest hash 等）。

```bash
# 从最近状态续训（RNG / scheduler / 优化器 / 数据游标全部恢复）
m3-train --config configs/full_repro.yaml --dataset my_parquet_dataset \
  --resume-path "$M3_OUTPUT_ROOT/m3-run/train/ar_latest.pt"
```

**多卡恢复约束**：默认要求恢复时 world-size 与保存时一致；确实要改变卡数，需在配置中
显式设置 `distributed.allow_world_size_change: true`，且结果会在审计报告中标注实验性。

## 9. 模块 D：评估 m3-evaluate

加载训练好的 AR checkpoint，在测试分片上做"给 prompt → 自回归生成 → 与真实对比"的
rollout 评估：

```bash
m3-evaluate --config configs/full_repro.yaml --dataset my_parquet_dataset \
  --num-windows 1000 --prompt-tokens 256 --gen-tokens 512 \
  --temperature 1.0 --seed 2026
```

- `--num-windows`：评估窗口数（按 shard 轮转分配）；`--prompt-tokens`/`--gen-tokens`：
  条件长度 / 生成长度；
- 评估按 shard **流式加载**（大测试集不会撑爆内存）；
- 训练时的特征 clip（`train/feature_clip.npz`）会自动应用；
- 产物 `evaluation/evaluation.json`：汇总指标（KS/Wasserstein 距离、风格化事实等）+
  每窗口明细 + plots。已存在时默认跳过，`--force` 强制重算。

## 10. 模块 E：数据校验 m3-validate

只读校验，不改动任何数据。对 `shards/` 每个分片跑注册表 check，写
`audit/audit.{json,md}`：

```bash
m3-validate --config configs/full_repro.yaml
m3-validate --list-checks    # 查看已注册的 check
```

6 个内置 check（自动发现，可自行注册新 check）：

| check | 检查内容 |
|---|---|
| `finiteness` | 无 NaN/Inf |
| `lob_shape` | LOB 形状 [N,2,10,2]（40 值） |
| `constant_mid` | 中间价非恒定 |
| `timestamp_monotonic` | 时间戳单调 |
| `clip_exceedance` | 特征 clip 越界比例 |
| `manifest_schema` | manifest 字段/`event_mode`/双层 hash 合法性 |

**训练前必跑**：`m3-run --stage preflight` 内部也会做关键一致性检查。

## 11. 模块 F：报告 m3-report

汇总本次运行的全部产物成一份 markdown 报告：

```bash
m3-report --config configs/full_repro.yaml
```

报告包含：配置快照、运行指纹（git commit / Python / PyTorch / CUDA）、
manifest/content hash、`event_mode`、checkpoint 路径、审计与评估结果摘要。
交付检查清单里要求的关键溯源字段都来自这里。

## 12. 模块 G：一键管线 m3-run 与 preflight

日常推荐入口，按顺序执行多个阶段：

```bash
# 小规模（本机）
m3-run --config configs/small_repro.json --dataset 20260105 --format wind_csv                       # 默认全阶段
m3-run --config configs/small_repro.json --dataset 20260105 --format wind_csv --stage prepare train # 只要前两段
m3-run --config configs/small_repro.json --dataset 20260105 --format wind_csv --force               # evaluate 也重算

# 完整数据（服务器）——注意 preflight 在最前
M3_OUTPUT_ROOT=/srv/m3/outputs \
  m3-run --config configs/full_repro.yaml \
  --dataset my_parquet_dataset --format parquet \
  --stage preflight prepare tokenize train evaluate audit report
```

**preflight 做什么**：验证数据根/manifest 存在、`event_mode` 与配置一致、双层 hash
匹配、splits 日期在数据范围内、分布式配置自洽（`expected_world_size` 等）。任何一项
不过立即非零退出，把问题挡在训练之前。

另外：只要配置里声明了 `data` 段（完整数据运行都有），`m3-run` 在执行
prepare/train/evaluate 前**会自动先跑 preflight**，不必显式写出。

## 13. 模块 H：配置生成 m3-gen-config

从现有 JSON 配置生成带注释的 YAML 模板，改起来不用从零写：

```bash
m3-gen-config --output configs/my_run.yaml --base configs/small_repro.json
```

## 14. 多卡训练：torchrun 与 Slurm

三层封装，自上而下：

```
scripts/submit_slurm.sh       Slurm 集群：sbatch 提交（自动带资源参数）
  └─ scripts/slurm/m3_train.sbatch   srun 单任务模板
      └─ scripts/launch_torchrun.sh  torchrun 包装（校验 world-size、选 master 端口）
          └─ m3-train                平台训练服务（读 RANK/WORLD_SIZE/LOCAL_RANK）
scripts/train_server.sh       无 Slurm 的多卡服务器：直接用，内部转 launch_torchrun
```

### 14.1 普通多卡服务器

```bash
pip install -e .   # 服务器上先装一次

# 8 卡流式训练
scripts/train_server.sh --nproc 8 --config configs/full_repro.yaml -- \
    --tokenized-root /data/m3/tokenized --model-size large \
    --mixed-precision bf16 --lr-schedule cosine --save-every 500

# 单卡续训
scripts/train_server.sh --nproc 1 --config configs/full_repro.yaml -- \
    --resume-path /data/m3/out/train/ar_latest.pt
```

### 14.2 Slurm 集群

```bash
scripts/submit_slurm.sh --config configs/full_repro.yaml --gpus 8 --partition gpu
# 多节点（先过 2-GPU smoke！）
scripts/submit_slurm.sh --config configs/full_repro.yaml --gpus 8 --nodes 2
```

行为细节：

- `launch_torchrun.sh` 会**校验**实际 nproc 与配置的 `distributed.expected_world_size`
  一致，不一致退出码 2（可用 `ALLOW_WORLD_SIZE_CHANGE=1` 显式放行）；
- Slurm 环境自动用 `SLURM_JOB_ID` 派生固定 master 端口、用 `SLURM_NNODES/PROCID/
  NODELIST` 推导多节点参数；
- 模板设计为**每节点 1 个 task**，torchrun 在 task 内起全部本地 rank——所以
  `--ntasks-per-node` 保持默认 1，不要手动调大；
- DDP 下只有 rank 0 写共享产物（checkpoint/报告），`distributed.output_policy: rank0`。

## 15. 测试与等值验证

```bash
# 全量测试（当前基线：101 passed / 3 skipped，skip 为本机无 pyarrow/多进程环境）
python -m pytest tests/ model/tests -q

# CPU 等值验证：迁移后管线 vs 冻结基线（prepare+baseline train+audit）
python -m pytest tests/test_golden_cpu.py -q

# GPU 等值验证（服务器，含 evaluate rollout）
python qa/test_evaluate_golden.py

# 交付验收门（小配置跑 prepare+audit+report，并报告 pyarrow/cuda 可用性）
python qa/full_repro_acceptance.py --config configs/small_repro.json
```

golden 基线（`golden/`）冻结了迁移前的确定性产物，任何改动管线代码后都应跑一次
CPU 等值验证确认没有漂移；详见 `golden/README.md`。

## 16. 底层包 vq_order_model 与示例脚本

一般通过 `m3-*` 命令间接使用。需要独立小实验（不想要整条管线）时，用
`model/examples/` 下的脚本直接驱动底层包：

```bash
# 训练 tokenizer（输入 .npz：events [N,5] + lob [N,2,10,2] + 可选 initial_state [N,6]）
python model/examples/train_tokenizer.py --data train.npz --output tokenizer.pt \
  --window-size 128 --batch-size 8 --epochs 1

# 多个 .npy 先打包成 .npz
python model/examples/prepare_dataset.py --events events.npy --lob lob.npy \
  --initial-state state.npy --output train.npz

# 训练 LOB 条件 AR 模型（--tokenizer 提供时用 VQ 码）
python model/examples/train_model.py --data train.npz --output ar.pt \
  --tokenizer tokenizer.pt --model-size tiny --window-size 128 --max-steps 100

# 按月连续训练（checkpoint 记录数据游标/月份/RNG，--resume 无缝续训）
python model/examples/train_monthly.py --data-root ../data/processed/xxx \
  --months 2024-01 --output-dir ../checkpoints/m3_proxy --model-size tiny --max-steps 100

# 回放评估：真实 vs 生成事件跑撮合引擎，出 KS/Wasserstein/风格化事实报告
python model/examples/evaluate_rollout.py --real real.npy --generated generated.npy \
  --lob initial_lob.npy --initial-state initial_state.npy --output report.json

# 最小推理示例
python model/examples/minimal_inference.py
```

要点：

- `--initial-state-mode file_proxy` 是显式的**代理数据模式**（文件级 [6] 初始状态），
  结果**不得**宣称 strict paper reproduction；
- 撮合引擎（`vq_order_model.evaluation.matching_engine`）：`[ask,bid]` LOB 张量、
  tick 0.01、手数取整，支持加/撤单、价格优先撮合、部分成交、中间价快照；
- 训练循环/评估对 canonical Parquet 分片的流式读取也在底层包内（工程补丁之一）。

## 17. 常见问题与故障排查

| 现象 | 原因与处理 |
|---|---|
| 命令退出码 1，日志带堆栈 | 预期失败语义：数据缺失/schema 不符/hash 不一致都会非零退出。先看错误信息第一行 |
| `--format` 缺失或报 invalid choice | `--format` 是必填项；合法值 `wind_csv/parquet/csv/excel/jsonl`。程序不会根据扩展名猜格式 |
| `no converter registered for format 'xxx'` | `--format` 拼写错误；合法值 `wind_csv/parquet/csv/excel/jsonl` |
| prepare 报 `PreparationError: missing partitions ...` | 请求的 day/code 在源数据里不存在。检查 `prepare.days/codes` 与源目录命名 |
| 表格转换报 mapping 缺字段 | mapping 必须 9 标量 + 40 lob + 6 initial_state 全齐，逐一对照第 6.3 节 |
| Excel 输入报 ImportError | `pip install 'm3-platform[excel]'` |
| Parquet 相关报错 | `pip install 'm3-platform[parquet]'`（或 lock 里的 pyarrow==18.0.0） |
| preflight 报 event_mode 不一致 | manifest 的 `event_mode` 必须与配置 `data.event_mode` 相同；只改一边不行 |
| preflight 报 splits 日期超出范围 | `splits.train/val/test` 的日期必须在已准备数据范围内 |
| resume 报 world_size 不一致 | 默认禁止跨卡数恢复；确认用原卡数，或配置 `allow_world_size_change: true`（结果为实验性） |
| torchrun 报 `nproc ... does not match expected_world_size` | 配置的 `distributed.expected_world_size` 与 `--nproc` 不一致；改配置或改 nproc |
| 多节点训练 hang 在初始化 | master 地址/端口不可达；检查节点间网络，或显式 `--master-addr/--master-port` |
| 改了 `--model-size` 但仍在用旧模型 | `--model-size` 只影响从头创建的结构；baseline/评估实际使用 `train/ar_best.pt`。清空 `released_ar_checkpoint` 做新训练，或指定对应尺寸的 released checkpoint |
| `large/xlarge` 找不到作者 checkpoint | 作者没有发布这两个尺寸的 `best.pt`；只能在服务器上从头训练 |
| tokenizer 与 AR checkpoint 加载时报 shape/codebook 错误 | 两者不配套，或 checkpoint 内配置与命令不一致；优先使用 `model/tokenizer/base/best.pt`，并检查 checkpoint 内显式配置 |
| 切换模型后评估结果没变化 | 输出目录中仍是旧的 `train/ar_best.pt` 或已有缓存；换 `--output-root`，或使用 `m3-run --dataset <name> --format <format> --stage train evaluate --force` 重新生成 |
| 评估跳过提示 evaluation.json 已存在 | 默认缓存语义，加 `--force` 重算 |
| 显存不足 (OOM) | 加 `--gradient-checkpointing`、减小 `--batch-size` 或 `--window-size`、开 `--mixed-precision bf16` |
| 报告里 proxy_events 警告 | 正常：代理事件模式不允许宣称 strict reproduction，交付表述要对应 |

### 交付相关提醒

- 原始数据、checkpoint、运行产物**永远不入 git**（`.gitignore` 已配置）；数据集统一放在
  `data/raw/<dataset>/`，运行产物放在 `output_root` 指定目录；
- 服务器端验收清单（pyarrow 全流程、GPU 等值、2-GPU smoke、多节点 Slurm、Linux 全量
  测试、干净环境 wheel 冒烟）见 `docs/交付问题清单.md` P3 节；
- wheel 交付与 SHA256 记录见 `docs/RELEASE_NOTES.md`。
