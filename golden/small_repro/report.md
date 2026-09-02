# M3 小规模复现报告（small-scale reproduction）

- 生成时间：2026-09-01 20:20:11，总耗时 0s


## 数据与划分

- 原始数据根：`C:\Users\刘赋平\Desktop\M3\data\raw`；事件编码：paper_m3_v1 （action 1=add/0=cancel，side 1=bid/0=ask，价格锚=日开盘价，价格单位=元，量=股）
- 时段过滤：both；会话间隔策略：reset（reset=每个时段首笔 Δτ=0）
- train 天：['20240102']；val 天：['20240103']；test 天：['20240103']


## 分片审计

| 分片 | 事件数 | 开盘价 | 加单占比 | 加单中买占比 | Δτ p95 (s) | Δτ max (s) | 撤单匹配失败 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20240102/000001.SZ | 20000 | 9.39 | 0.832 | 0.532 | 0.300 | 1.3 | 0 |
| 20240102/000002.SZ | 20000 | 10.44 | 0.870 | 0.593 | 0.360 | 2.2 | 0 |
| 20240102/000333.SZ | 20000 | 54.63 | 0.826 | 0.475 | 0.420 | 1.8 | 1 |
| 20240103/000001.SZ | 20000 | 9.19 | 0.833 | 0.615 | 0.280 | 1.4 | 0 |
| 20240103/000002.SZ | 20000 | 10.15 | 0.854 | 0.503 | 0.340 | 1.6 | 0 |
| 20240103/000333.SZ | 20000 | 54.59 | 0.828 | 0.427 | 0.350 | 2.0 | 0 |

## 训练

- tokenizer：0 steps；AR：model_size=base，window=1024，stride=256，steps=0，seed=2026
- train shards：20240102/000001.SZ/events.npz, 20240102/000002.SZ/events.npz, 20240102/000333.SZ/events.npz
- 本次为 released baseline：tokenizer 与 AR 均直接复用作者 checkpoint，未执行本地训练。

## 评估（生成 vs 真实，同一初始盘口重放）

- 窗口有效性：总计 8，有效 6，退化 2；以下汇总仅使用有效窗口。

| 指标 | real | generated |
| --- | ---: | ---: |
| KS(收益率, h=1) | - | 0.0258 |
| Wasserstein(收益率, h=1) | - | 0.0000 |
| |收益|自相关 | 0.0580 | -0.0008 |
| 峰度 | 180.45 | 113.40 |
| 加单占比 | 0.855 | 0.846 |
| KS(相对开盘价, 加单) | - | 0.4757 |
| KS(log 量, 加单) | - | 0.1838 |
| KS(Δτ) | - | 0.4137 |

### 逐窗口曲线

![evaluation\plots\window_00.png](<evaluation/plots/window_00.png>)
![evaluation\plots\window_01.png](<evaluation/plots/window_01.png>)
![evaluation\plots\window_02.png](<evaluation/plots/window_02.png>)
![evaluation\plots\window_03.png](<evaluation/plots/window_03.png>)
![evaluation\plots\window_04.png](<evaluation/plots/window_04.png>)
![evaluation\plots\window_05.png](<evaluation/plots/window_05.png>)
![evaluation\plots\window_06.png](<evaluation/plots/window_06.png>)
![evaluation\plots\window_07.png](<evaluation/plots/window_07.png>)

## 标注与局限（重要）

- 本报告是**小规模 pipeline 复现**（单/双日、少数股票、tiny 模型），不是论文规模的 strict reproduction。
- 事件流为严格加单+撤单组合（撤单来自逐笔成交成交代码'C'，经交易所委托号回链，证据见 repro/wind_io.py）；委托类型'0'按限价加单、'1'按市价加单处理，'U'等罕见类型跳过并计数。
- 20240102/20240103 位于论文训练窗口（2024-01 起）内：若改用 released tokenizer/checkpoint 评估本数据，存在训练集污染，需另行标注。
- 生成温度=1.0、窗口/prompt 长度、评估窗口数见 evaluation.json 的 config 段。
- 只读审计：6/6 个分片通过有限性/结构检查；0 个分片存在恒定 mid 退化。详见 `audit/audit.md`。
