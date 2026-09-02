# M3 复现运行手册

## 安装

在 Linux/CUDA 服务器上创建 Python 3.11/3.12 环境，安装发布 wheel 和
`requirements.lock`。Parquet 路径需要 `pyarrow>=14`。

发布前重新构建并记录 wheel 校验值：

```bash
python -m build --wheel
sha256sum dist/m3_platform-*.whl
```

## 数据导入与校验

原始 Wind CSV 不入仓库。将数据准备为 canonical Parquet 分区，并生成
`manifest.json`。配置必须显式声明 `event_mode` 与 `splits.strategy: time`。

```bash
m3-prepare --config configs/full_repro.yaml
m3-validate --config configs/full_repro.yaml
```

审计前确认 `manifest_hash`（规范化 manifest）和 `dataset_content_hash`（分区路径、大小、文件 SHA256）均已记录。

## 单机小规模复现

```bash
m3-run --config configs/small_repro.json --stage prepare train evaluate audit report
```

## 多卡与 Slurm

```bash
scripts/launch_torchrun.sh --config configs/full_repro.yaml --nproc 8
scripts/submit_slurm.sh --config configs/full_repro.yaml --gpus 8 --nodes 1
```

多节点提交时由 Slurm 提供 `SLURM_NNODES/SLURM_PROCID/SLURM_JOB_NODELIST`，并固定可达的 master 端口；集群上必须先完成 2-GPU smoke。

## 恢复与故障处理

恢复时默认要求 checkpoint 的 `world_size` 与当前一致；改变卡数必须显式设置
`allow_world_size_change: true`，并在审计报告中标注实验性结果。保留
`latest.pt`、`best.pt`、monthly checkpoint 及同目录 `run_context.json`。

## 交付检查

确认报告包含配置快照、Git/Python/PyTorch/CUDA 指纹、manifest/content hash、
`event_mode` 和 checkpoint 路径；`proxy_events` 结果不得宣称 strict reproduction。
最终交付的 commit、wheel 文件名和 SHA256 写入 [RELEASE_NOTES.md](RELEASE_NOTES.md)。
