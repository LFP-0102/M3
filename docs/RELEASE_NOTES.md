# M3 交付记录

## 当前交付

- Implementation commit: `e0dd3e57` (clean final code before release metadata)
- Package: `m3_platform-0.1.0-py3-none-any.whl`
- 构建方式：`python -m build --wheel`
- 本地验证 wheel SHA256：
  `D58FEB8A3EAD6666A364EF289B0004C745CDA0BAB87AA6B1C8CA9368752FC62C`

Wheel location used for delivery: `C:\Users\刘赋平\Desktop\M3-release\m3_platform-0.1.0-py3-none-any.whl`

发布时应在最终构建环境重新计算 SHA256；wheel 文件名应与 Git commit 一并登记。

## 环境限制

本机未安装 PyArrow，且无 CUDA/多卡环境。Parquet 全流程、GPU 等值、2-GPU/Slurm
和 Linux fresh-install 属于客户服务器验收项，见 [运行手册](OPERATIONS_RUNBOOK.md)。
