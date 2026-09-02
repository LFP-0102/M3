# 数据集与数据准备指南

## 数据形态

### Canonical Parquet（完整数据）

生产训练统一消费以下布局：

```text
<dataset_root>/manifest.json
<dataset_root>/events/day=YYYYMMDD/code=000001.SZ/part-000.parquet
```

每个分区包含 5 个事件列、`times`、40 维 `lob` 与 6 维 `initial_state`。manifest 必须声明
`schema_version: m3.parquet.v1`、`event_mode`、`partitions` 与 `source`，并记录
`manifest_hash`（规范化 JSON SHA256）和 `dataset_content_hash`（分区路径/大小/文件 SHA256
汇总）。

### Legacy NPZ（仅 small_repro 兼容）

分片产物 `<output>/shards/<day>/<code>/events.npz` 包含 4 个数组（`np.savez_compressed`）：

| key | shape | 说明 |
| --- | --- | --- |
| `events` | `[N,5] float32` | `(relative_open_price, log1p(volume), delta_time_seconds, action, side)`，PAPER 编码 |
| `lob` | `[N,2,10,10] float32` | `(side=ask/bid, level, price[yuan]/volume[shares])` |
| `initial_state` | `[N,6] float32` | `(mid, best_bid, best_ask, time_since_open, open_price, return_from_open)` |
| `times` | `[N] int64` | 原始 HHMMSSmmm 供应商时间戳（仅审计/切分用） |

`manifest.json` 记录每分片的 `status`（`ok` / `missing_source` / `no_open_price` /
`empty` / `non_finite`）、事件数、`open_price`、逐行审计与
`paper_encoding` / `event_mode: proxy_events` 元信息。

## PAPER 事件编码

- action：**1=加单(add)，0=撤单(cancel)**
- side：**1=buy(bid)，0=sell(ask)**
- `relative_open_price = price / open_price - 1`，价格锚 = 当日开盘价
- `log_volume = log1p(volume)`，`delta_time_seconds` 为相邻事件时间差（秒）
- LOB 的 side 顺序是 **`["ask", "bid"]`**（lob[0]=ask，lob[1]=bid）
- `initial_state` 中 `time_since_open` 以早盘开盘时刻（09:30:00.000）为基准

注意：这是**事件序列的论文编码**。引擎内部 `MatchingEngine` 用 ADD=0/CANCEL=1、
BUY=0/SELL=1 的常量，`replay_paper_events` 在引擎边界做转换（见
`m3_platform.model_eval.service`）。

## 原始 Wind CSV（只读）

`data/raw/<dataset>/` 下按以下任一布局存放（推荐单日数据集直接使用 `<code>/`）：

```text
data/raw/<dataset>/<day>/<day>/<code>/
data/raw/<dataset>/<day>/<code>/
data/raw/<dataset>/<code>/
```

- `逐笔委托.csv`：加单来源（委托类型 `'0'`/`'1'`，价格/数量为正才保留）
- `逐笔成交.csv`：撤单来源（成交代码 `'C'`，经 `逐笔委托.交易所委托号` 回链原单）
- `行情.csv`：十档盘口 + 开盘价

事件流合并规则：

- 按供应商时间戳升序合并；同一毫秒内**委托文件排在成交文件之前**（加单先于自己的成交）
- 撤单必须回链到同日的有效委托，否则计入 `cancels_unmatched`
- 撤单价格取原委托价格、数量取成交记录数量

## 通用 CSV / Excel / JSONL 导入

企业交付提供 `csv`、`excel`、`jsonl` 三种适配器。它们只负责把外部表格映射为
canonical Parquet，不改变 manifest、双 hash、`event_mode` 或时间切分契约。配置中使用
`prepare.mapping` 声明源列名；`lob` 必须映射 40 个列，`initial_state` 必须映射 6 个列：

```yaml
prepare:
  mapping:
    day: trade_date
    code: symbol
    times: timestamp
    relative_open_price: relative_open_price
    log_volume: log_volume
    delta_time_seconds: delta_time_seconds
    action: action
    side: side
    lob: [lob_0, lob_1, "...", lob_39]
    initial_state: [mid, best_bid, best_ask, time_since_open, open_price, return_from_open]
```

Excel 读取需要 `m3-platform[excel]`（openpyxl）；三种适配器均需要 pyarrow 写出 Parquet。
缺失源、映射不完整或数值非法时会返回 `PreparationError`，不会覆盖已有输出。

## 关键参数语义

| 参数 | 含义 |
| --- | --- |
| `sessions` | `both`=上午(09:30-11:30)+下午(13:00-15:00)；`morning` / `afternoon` 只保留一段 |
| `gap_policy` | `reset`：每段首个事件 `delta_time=0`（午休不计入 gap）；`raw`：保留真实墙钟差 |
| `price_scale` | 供应商价格整数的除数（默认 10000 → 元） |
| `max_events_per_shard` | 每 (day, code) 事件上限，`None` 保留全天 |
| `days` / `codes` | 日期与股票代码列表；`codes` 与 `constituents` 二选一 |

`m3-prepare --dataset <name> --format <format>` 中的 `--format` 必须显式指定，不会根据
扩展名或目录内容猜测；旧版 `--source-format` 仅作为兼容别名。`prepare` 的 skip-existing
只检查目标 `events.npz` 是否存在，不校验源 CSV；源缺失时
标记 `missing_source` 而不是静默跳过。

直接调用底层 `prepare_dataset("wind_csv", ...)` 时不会自动继承 CLI/pipeline 的全部严格
交付校验；企业交付应统一使用 `m3-prepare` 或 `m3-run`，并在训练前执行 `m3-validate`。

## 数据校验（m3-validate）

对 `shards` 每个分片运行注册表 check（`m3_platform.data_validation.registry`，装饰器
自动发现）：

- `finiteness`：events/lob/state 有限性
- `lob_shape`：LOB 张量形状与侧序
- `constant_mid`：中间价是否恒定（评估指标退化的提示，不判错）
- `timestamp_monotonic`：`times` 单调性
- `clip_exceedance`：训练特征裁剪边界越界率（对比 `train/feature_clip.npz`）
- `manifest_schema`：manifest 键与状态 schema

结果写入 `audit/audit.json`（结构化）+ `audit/audit.md`（可读报告）。

## proxy_events 与扩展前提

当前 `configs/small_repro.json` 通过 Wind CSV 生成的是 **`proxy_events`**：加单+撤单代理流
（撤单来自逐笔成交 code C 回链），`add_fraction ≈ 0.83-0.87`。它是小规模 pipeline
复现，**不代表论文规模的 strict reproduction**。

扩展到全市场 / 更多股票前，先决策：

1. 撤单语义：沿用 code-C 回链需要全市场逐笔成交跨文件回链的验证；改用代理流会丢掉
   撤单结构。
2. 价格量纲 / 列位：换数据源前先复核 `wind_io` 的列索引与 `price_scale`。
3. 交易时段与隔夜：`sessions` / `gap_policy` 需按数据源确认。
