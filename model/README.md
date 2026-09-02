---
library_name: pytorch
tags:
  - finance
  - limit-order-book
  - order-flow
  - time-series
  - generative-model
  - custom-code
license: cc-by-nc-4.0
---

# M3: A State-Event Generative Foundation Model for Market Microstructure Dynamics

<!-- This folder is the prepared open-source release package for GitHub and Hugging Face. -->

<!-- It contains the released M3 LOB-prefix autoregressive checkpoints and one shared base VQ tokenizer checkpoint. Each model folder contains only the original training `best.pt`. -->

## Files

```text
tiny/best.pt
small/best.pt
base/best.pt
tokenizer/base/best.pt
vq_order_model/
examples/minimal_inference.py
requirements.txt
config.json
LICENSE
```

AR model release status:

| Model | Size | Open-sourced |
| --- | ---: | :---: |
| tiny | 10M | ✅ |
| small | 25M | ✅ |
| base | 75M | ✅ |
| large | 366M | ❌ |
| xlarge | 1.27B | ❌ |

Released tokenizer:

| Component | Checkpoint |
| --- | --- |
| VQ tokenizer2 base | `tokenizer/base/best.pt` |

### Note on the Deprecated Zero-Inflated Time Head

Tokenizer checkpoint may still contain legacy `time_head.*` parameters from an earlier zero-inflated time modeling
experiment. This branch is **deprecated** and is not used in the M3 tokenizer.

For the released tokenizer, time decoding is performed with `decode_time_mode="reconstruction"`, i.e., `delta_time_seconds` is
**decoded directly from the continuous reconstruction head**. Users should ignore this head and use the reconstruction-based time output.


## Install

```bash
pip install -r requirements.txt
```

## Minimal Inference

The `examples/` folder contains one tiny smoke-test sample (`prompt_ids.npy`, `conditioning.npz`, and `example_metadata.json`). Then run:

```bash
python examples/minimal_inference.py --model-size base
```

Switch model size with:

```bash
python examples/minimal_inference.py --model-size tiny
python examples/minimal_inference.py --model-size small
```

The tokenizer decoded feature order is:

```text
[relative_open_price, log_volume, delta_time_seconds, action, side]
```

## Training

This release now includes CPU-safe training loops under
`vq_order_model/training/`. Training data is supplied as a NumPy `.npz`
archive with:

```text
events: [N, 5] = [relative_open_price, log_volume, delta_time_seconds, action, side]
lob: [N, 2, 10, 2] = [side, level, price/volume]  # required for AR training
initial_state: [N, 6]                                   # optional
```

Train the tokenizer:

```bash
python examples/train_tokenizer.py --data train.npz --output tokenizer.pt \
  --window-size 128 --batch-size 8 --epochs 1
```

To pack separate NumPy arrays first:

```bash
python examples/prepare_dataset.py --events events.npy --lob lob.npy \
  --initial-state state.npy --output train.npz
```

Train the LOB-conditioned autoregressive model (using tokenizer codes when
`--tokenizer` is provided):

```bash
python examples/train_model.py --data train.npz --output ar.pt \
  --tokenizer tokenizer.pt --model-size tiny --window-size 128 --max-steps 100
```

The resulting checkpoints use the same `model_state_dict` and configuration
fields consumed by the existing tokenizer and cached LOB rollout loaders.
The original CSI 300/500 raw dataset is not included; convert another source
dataset to the schema above first.

For ordered monthly continuation, use `examples/train_monthly.py`. The released
tokenizer is loaded by default and AR checkpoints are written to a separate
output directory:

```bash
python examples/train_monthly.py --data-root ../data/processed/processed_m3_two_day \
  --months 2024-01 --output-dir ../checkpoints/m3_proxy \
  --initial-state-mode file_proxy --model-size tiny --max-steps 100
```

`file_proxy` is an explicit proxy-data mode for archives that contain one
file-level `[6]` initial state. It must not be reported as strict paper
reproduction. The default `window` mode rejects such archives unless a true
window-aligned `[N, 6]` state is supplied. Use `--resume` with `latest.pt` to
continue in deterministic file/batch order; the checkpoint records the data
cursor, month, RNG state, and optimizer state.

## Matching engine and evaluation

The paper-style aggregate-depth replay engine is available from
`vq_order_model.evaluation.matching_engine`. It uses `[ask, bid]` LOB tensors,
event features in the order shown above, price tick `0.01`, and unit lot
rounding. It supports add/cancel, price-priority matching, partial fills and
mid-price snapshots.

Replay real and generated events and write diagnostics with:

```bash
python examples/evaluate_rollout.py --real real.npy --generated generated.npy \
  --lob initial_lob.npy --initial-state initial_state.npy --output report.json
```

The report includes KS/Wasserstein return distances, stylized facts, and a
directional buy-stress diagnostic. The TWAP helper is available as
`vq_order_model.evaluation.metrics.twap_impact` for experiments that provide
an engine factory.
# 相对作者 released 包的工程补丁

本目录保留作者模型主体，并仅加入企业复现所需的兼容补丁：

- AR/VQ tokenizer 默认 codebook size 调整为 32768，与完整数据配置和 checkpoint 配置保持一致；
- AR 模型增加 `gradient_checkpointing` 开关，降低大模型显存占用；
- 训练循环加入 DDP best/monthly checkpoint 的 rank 同步、全 rank cursor 收集和原子写入；
- 评估与训练支持 canonical Parquet 分片及流式读取。

加载 checkpoint 时优先使用 checkpoint 内的显式 `ar_config`/tokenizer config；交付前应在目标
服务器验证 checkpoint 中的 `codebook_size` 与配置一致。
