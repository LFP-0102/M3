# M3 CLI 命令

`pip install -e .` 后所有 `m3-*` 命令在项目根目录直接可用。每个命令都可通过
`--config configs/small_repro.json` 加载管线配置，并用命令行参数覆盖单个字段
（仅当值非 None 时才覆盖）。`--config` 省略时默认使用 `configs/small_repro.json`；
`--output-root` 覆盖输出根（相对路径基于仓库根解析）。数据集不写入配置，统一用
`--dataset <name>` 选择 `data/raw/<name>/`；`--format` 明确指定输入格式，程序不会猜格式。

## m3-run

按阶段执行整条管线（默认顺序 `prepare train evaluate audit report`）。

```bash
m3-run [--config <path>] --dataset <name> --format <format>
        [--days <day> ...] [--codes <code> ...]
        [--output-root <path>] [--force] [--stage <stage> ...]
```

完整数据运行时请显式设置外部路径：

```bash
M3_OUTPUT_ROOT=/srv/m3/output \
  m3-run --config configs/full_repro.yaml --dataset my_dataset --format parquet \
  --stage preflight train evaluate audit report
```

- `--stage prepare train evaluate audit report`：选择阶段（tokenize 仅在同时请求
  tokenize 和 train 时运行）。
- 默认包含 `prepare`，因此必须显式传 `--dataset <name> --format <format>`；只运行已准备好的
  后续阶段时可省略 `--format`。
- `--force`：已有产物也重新生成（默认 evaluate 在 `evaluation.json` 存在时跳过）。
- 分阶段执行、断点续跑同原 `run_all.py` 语义：各阶段产物落盘后即可单独重跑后续阶段。

## m3-prepare

Wind CSV → 分片（`<output>/shards/<day>/<code>/events.npz` + `manifest.json`）。

```bash
m3-prepare [--config <path>] --dataset <name> --format <format>
           [--days <day> ...] [--codes <code> ...] [--constituents <path>] [--max-events <n>]
           [--sessions both|am|pm] [--gap-policy reset|raw]
           [--price-scale <float>] [--output-root <path>] [--force]
```

已有产物在源 CSV 缺失时会标记 `missing_source` 而不是误跳过。

Parquet 输入示例：

```bash
m3-prepare --config configs/full_repro.yaml --dataset my_dataset --format parquet \
  --output-root "$M3_OUTPUT_ROOT"
```

通用表格输入（CSV、Excel、JSONL）通过配置中的 `prepare.mapping` 映射外部列到标准
字段，再统一输出 canonical Parquet：

```bash
m3-prepare --config configs/your_tabular.yaml --dataset tabular --format csv \
  --output-root /srv/output
```

Excel 需要安装 `pip install 'm3-platform[excel]'`；mapping 必须包含 day、code、times、
5 个事件字段、40 个 `lob` 字段和 6 个 `initial_state` 字段。

## m3-tokenize

离线把分片 tokenize 成窗口文件（流式训练前置）。

```bash
m3-tokenize [--config <path>] [--tokenizer <path>] [--window-size <n>]
            [--stride <n>] [--batch-size <n>] [--device cpu|cuda]
            [--dataset <name>]
            [--output-root <path>] [--force]
```

产物写入 `<output-root>/tokenized/{train,val}/`，含 `manifest.json`。

## m3-train

训练 VQ tokenizer + LOB 条件 AR 模型。三种模式由配置自动选择：

| 模式 | 触发条件 | 默认 batch / lr |
| --- | --- | --- |
| 流式 | `tokenized_root` 已设置 | 96 / 2e-4 |
| 内存 | 未设置 tokenized_root 且无 released checkpoint | 8 / 3e-4 |
| released baseline | `released_ar_checkpoint` 已设置 | —（复用作者 checkpoint，不训练） |

```bash
m3-train [--config <path>] [--model-size tiny|small|base|large|xlarge]
         [--window-size <n>] [--stride <n>] [--batch-size <n>]
         [--tokenizer-steps <n>] [--tokenizer-batch-size <n>] [--tokenizer-epochs <n>]
         [--ar-steps <n>] [--ar-epochs <n>] [--lr <float>] [--weight-decay <float>]
         [--grad-accum-steps <n>] [--warmup-steps <n>]
         [--lr-schedule constant|cosine] [--mixed-precision none|bf16]
         [--save-every <n>] [--eval-every <n>] [--gradient-checkpointing]
         [--shuffle-seed <n>] [--resume-path <path>] [--num-gpus <n>] [--seed <n>]
         [--train-days <day> ...] [--val-days <day> ...]
         [--tokenized-root <path>] [--tokenizer-checkpoint <path>]
         [--released-ar-checkpoint <path>] [--dataset <name>]
         [--output-root <path>]
```

- `--train-days` / `--val-days` 覆盖 `splits.train` / `splits.val`。
- checkpoint 落盘：`<output>/train/{ar_best.pt,ar_latest.pt,tokenizer.pt,history.json,metadata.json}`。
- 断点续训：`--resume-path <ckpt>` 从保存的 RNG / scheduler / data-cursor 状态恢复。
- 多卡：由 `torchrun` 设置 `RANK/WORLD_SIZE/LOCAL_RANK`，见 `scripts/train_server.sh`。

## m3-evaluate

加载训练好的 AR 模型，对测试分片做生成 + 评估 rollout。

```bash
m3-evaluate [--config <path>] [--num-windows <n>] [--prompt-tokens <n>]
            [--gen-tokens <n>] [--temperature <float>] [--seed <n>]
            [--dataset <name>]
            [--output-root <path>]
```

产物写入 `<output>/evaluation/evaluation.json`（summary + 每窗口报告 + plots）。

## m3-validate

只读数据校验：对 `<output>/shards` 的每个分片运行注册表 check 并写
`audit/audit.json` + `audit/audit.md`。

```bash
m3-validate [--config <path>] [--output-root <path>]
m3-validate --list-checks   # 列出已注册的 6 个 check
```

已注册 check：`finiteness`、`lob_shape`、`constant_mid`、`timestamp_monotonic`、
`clip_exceedance`、`manifest_schema`（自动发现，见 `m3_platform.data_validation.registry`）。

## m3-report

生成 markdown 复现报告（`<output>/report.md`）。

```bash
m3-report [--config <path>] [--output-root <path>]
```

## m3-gen-config

生成带注释的 YAML 配置模板（纯新增能力，不改变现有 .json 语义）。

```bash
m3-gen-config [--output <path>] [--base <json路径>]
```

默认写入 `configs/small_repro.yaml`。

## 退出码

全部命令成功返回 0，异常返回 1（错误日志含堆栈）。

交付 wheel 包含 `m3_platform` 与 `vq_order_model`，Parquet 支持由 `pyarrow>=14` 提供；
`requirements.lock` 固定 Python 3.11/3.12 用户态版本，GPU 服务器按驱动选择匹配的 CUDA
PyTorch wheel。
