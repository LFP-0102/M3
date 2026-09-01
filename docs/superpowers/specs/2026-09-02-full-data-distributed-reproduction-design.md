# 完整数据与多卡服务器复现平台设计

## 目标

在不牺牲本机小规模 smoke reproduction 的前提下，把 M3 工程升级为可交付的完整数据复现平台：原始数据由使用方准备，Parquet 作为训练标准格式，Wind CSV 作为导入适配层；训练和评估支持通用 `torchrun` 与 Slurm；运行过程具备可审计、可恢复和可验证的企业级行为。

## 约束与非目标

- 原始 Wind/Parquet 数据不提交到 Git 仓库；代码必须支持外部数据根目录。
- `.pt` checkpoint 不作为源码包的一部分；通过外部路径或制品存储提供。
- 保留现有 `m3-*` CLI 和 `configs/small_repro.json` 的基本语义。
- 本次不改变模型结构、论文编码定义或 matching engine 的经济语义。
- 完整数据的 strict/proxy 语义必须显式标记，不能由代码静默推断。

## 总体架构

```text
Wind CSV ──┐
           ├─> 标准化导入 ─> Parquet 分区 + manifest ─> preflight ─> split
Parquet ───┘                                                   │
                                                               ├─> train (torchrun/Slurm)
                                                               ├─> evaluate
                                                               └─> audit/report
```

训练、评估和审计只依赖统一的数据读取接口，不直接读取 Wind CSV。CSV 转换器和 Parquet 读取器都必须产出相同的事件编码、LOB 侧序、时间单位和 `initial_state` 语义。

## 数据契约

### 标准格式

采用按交易日和股票分区的 Parquet 数据集，逻辑分区为：

```text
<dataset_root>/
  manifest.json
  events/day=YYYYMMDD/code=000001.SZ/*.parquet
```

每个数据文件包含对齐的 `events`、`lob`、`initial_state`、`times` 字段；字段 schema、dtype、shape、单位、编码和 `event_mode` 写入 manifest。大数据集按日/股票/可配置行数切分，读取器支持流式迭代，不要求一次性载入内存。

### 导入与校验

- `m3-prepare --source-format wind_csv`：保留现有 Wind CSV 导入行为，输出标准 Parquet/manifest。
- `m3-prepare --source-format parquet`：校验并规范已有 Parquet 数据，不重复转换。
- manifest 记录 schema 版本、源路径、分区列表、行数、hash、数据模式和转换参数。
- 缺少请求分区、文件损坏、schema 不匹配、非有限值、时间不单调或事件/LOB 未对齐时，命令返回非零退出码。
- `proxy_events` 与 `strict_events` 是显式枚举；报告中必须显示，禁止把代理数据标成论文严格复现。

## 配置与运行

保留本机 smoke 配置，并新增完整数据配置模板：

- `configs/small_repro.json`：小数据、本机 CPU/GPU 验证。
- `configs/full_repro.yaml`：外部 `dataset_root`、输出根目录、训练/验证/测试时间切分、数据模式、checkpoint URI/路径、分布式参数和资源约束。

相对路径只相对仓库根解析；外部路径支持绝对路径和环境变量引用。每次运行将解析后的配置复制到输出目录，并记录 git commit、Python/PyTorch/CUDA 版本、世界大小、数据 manifest hash 和随机种子。

## 分布式训练

- 单卡和多卡统一走同一训练服务；多卡由 `torchrun` 注入 `RANK/WORLD_SIZE/LOCAL_RANK`。
- 新增通用启动包装脚本，以及 Slurm `sbatch` 模板；脚本只负责资源和环境设置，训练逻辑仍在 Python 服务中。
- rank-zero 负责目录初始化、日志汇总、checkpoint 和报告写入；其他 rank 不覆盖共享产物。
- 数据集按 rank/worker 可复现分片；每个 epoch 的 shuffle seed、数据游标和 sampler 状态进入 checkpoint。
- checkpoint 至少包含模型、optimizer、scheduler、AMP 状态（若启用）、全局步数、epoch、数据游标、Python/NumPy/Torch RNG 和配置摘要。
- 恢复时校验模型尺寸、数据 manifest hash、schema 版本和 world-size 兼容性；不兼容时给出明确错误。

## Pipeline preflight 与失败语义

`m3-run` 在 prepare/train 前执行 preflight：

1. 检查数据根目录和 manifest。
2. 检查 train/val/test 分区存在且无交集违规。
3. 检查 tokenizer/checkpoint 路径或制品 URI 可解析。
4. 检查 GPU 数量、`torchrun` 环境和关键配置。

任何必需条件不满足都立即以非零状态退出，不生成“成功但空”的后续阶段。允许的降级行为（例如 audit 中的统计告警）必须在报告中标记，不得吞掉错误。

## 交付与制品

- 源码 wheel 不包含原始数据和训练 checkpoint。
- 提供标准样例数据、小型 manifest、数据导入指南、checkpoint 外置说明和 SHA256 校验方式。
- 提供锁定依赖文件；最低支持 Python 3.11，并记录 CUDA/PyTorch 兼容矩阵。
- CI 至少覆盖：fresh install、CLI help、样例数据 prepare/validate、CPU tiny smoke、torchrun 双进程断点恢复。

## 验收标准

1. 在无仓库内原始数据和 checkpoint 的 fresh environment 中，安装 wheel 后 CLI 可用，并能按文档接入外部数据。
2. 本机 `small_repro` 全量测试继续通过。
3. 使用样例/fixture 数据，CSV 和 Parquet 两条入口产生等价 manifest 与审计结果。
4. 缺失数据、schema 错误和 checkpoint 不存在均返回非零退出码。
5. `torchrun --nproc_per_node=2` 的 smoke 训练可完成；中断后恢复与不中断运行在固定 fixture 上得到一致的步数和结果摘要。
6. Slurm 脚本只需替换资源参数和路径即可提交同一 Python pipeline。
7. 报告明确区分 `proxy_events` 和 `strict_events`，并包含配置、代码、数据和环境指纹。

