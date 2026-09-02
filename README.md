# M3 项目

M3 市场微观结构生成式基础模型的小规模复现代码，按企业级工程结构组织：核心逻辑在
`src/m3_platform` 平台包中，`model/vq_order_model` 基于作者 released 包做了分布式训练
所需的最小补丁，随 wheel 一起安装；差异清单见 [`model/README.md`](model/README.md)。

## 目录

- `src/m3_platform/`：平台包（common / runtime_config / data_pipeline /
  data_validation / model_train / model_eval / cli）
- `configs/small_repro.json`：默认小规模复现配置（值与原 `repro/configs` 一致）
- `model/`：模型源码、训练模块、模型测试（含 `vq_order_model` 及最小工程补丁）
- `tests/`：迁移后的测试（pytest / unittest 兼容）
- `golden/`：迁移前冻结的确定性产物，用作等值验证对照（见 `golden/README.md`）
- `qa/`：GPU 等值验证脚本 + 演示素材
- `docs/`：使用手册（`USAGE_MANUAL.md`，新用户从这里开始）、论文资料、数据说明（`DATASET_GUIDE.md`）、CLI 文档（`CLI_COMMANDS.md`）、计划和审计报告
- `scripts/train_server.sh`：服务器 torchrun 训练包装
- `data/raw/`：由交付方提供的原始 Wind CSV（不随仓库分发）；`data/processed/`、`data/tokenized/`：生成产物
- `notebooks/`、`presentations/`、`tmp/`：本地分析或临时目录，不属于代码交付

## 安装

```bash
pip install .
# development checkout:
pip install -e .
# tested user-space versions:
pip install -r requirements.lock
```

一次安装即可导入 `m3_platform` 和 `vq_order_model`（后者经 hatchling force-include
装为顶级包），无需 sys.path hack。

## 常用入口

在项目根目录运行：

```bash
m3-run --config configs/small_repro.json --dataset 20260105 --format wind_csv \
  --days 20260105 --codes 000001.SZ
```

按阶段执行：

```bash
m3-run --config configs/small_repro.json --dataset 20260105 --format wind_csv \
  --days 20260105 --codes 000001.SZ \
  --stage prepare train evaluate audit report
```

常用子命令（完整清单见 `docs/CLI_COMMANDS.md`）：

```text
m3-prepare   数据准备（Wind CSV / Parquet / CSV / Excel / JSONL -> canonical 分片）
m3-tokenize  离线 tokenize（流式训练前置）
m3-train     训练（流式 / 内存 / released baseline 三模式）
m3-evaluate  生成 + 评估 rollout
m3-validate  数据校验（注册表自动发现 6 个 check）
m3-report    生成 markdown 报告
m3-gen-config 生成带注释的 YAML 配置模板
```

复现输出默认写入 `repro/outputs/small_repro/`（保留旧路径以兼容既有引用；`repro/`
本身已退役，目录会被 pipeline 按需重建）。服务器多卡训练见
`scripts/train_server.sh`。

## 测试与等值验证

```bash
python -m pytest tests/ model/tests -q        # 全量测试
python -m pytest tests/test_golden_cpu.py -q # CPU 等值（train(released)+audit vs golden）
python qa/test_evaluate_golden.py            # GPU 等值（服务器，含 evaluate rollout）
```

当前两日数据是 `proxy_events` 小规模复现，不代表论文规模的 strict reproduction。扩展到
完整数据或其他股票前，请先核对数据列位、价格量纲、撤单语义和交易时段（见
`docs/DATASET_GUIDE.md`）。

## 完整数据交付

原始行情按 `data/raw/<dataset>/` 放置，checkpoint 位于仓库外。设置 `M3_OUTPUT_ROOT` 后，使用
`configs/full_repro.yaml`（或更小的 `configs/sample_parquet.yaml`）：

```bash
export M3_OUTPUT_ROOT=/srv/m3/outputs
m3-run --config configs/full_repro.yaml --dataset my_dataset --format parquet \
  --stage preflight train evaluate audit report
```

标准格式为按日/股票分区的 Parquet；manifest 必须声明 `event_mode`。
`manifest_hash` 是规范化 manifest JSON 的 SHA256，`dataset_content_hash` 是分区路径、大小
及文件 SHA256 的汇总。默认断点恢复要求 world-size 一致；改变卡数需显式实验性开关。
