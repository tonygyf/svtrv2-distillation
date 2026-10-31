# SVTRv2 OCR 蒸馏实验平台

上游 OpenOCR 保留原有许可和代码；本目录提供固定配置、可恢复训练队列、
CTC 蒸馏损失和评估。用户创新方法尚未实现。

已完成官方 Tiny/Base 六数据集权重评估及 A–E 两阶段真实数据短跑。
短跑结果不能当作完整训练的算法精度。完整状态请看 `results/STATUS.md`。

| 方法 | 教师 | 学生 | 完整预算 |
| --- | --- | --- | --- |
| A 无蒸馏 | — | Tiny | CTC 20 + CTC/SGM 20 epochs |
| B 标准 KD | 官方 Base | Tiny | 同上 |
| C RLD | 官方 Base | Tiny | 同上 |
| D SKD | 官方 Base | Tiny | 同上 |
| E RLD + SKD | 官方 Base | Tiny | 同上 |

方法来源、CTC 对齐、blank 策略、SKD 论文/代码差异、超参数和评估口径见
[protocol.md](docs/protocol.md)。新增逻辑集中于 `losses.py`；训练使用原版
`tools.engine.trainer.Trainer`，基线保留 MSR、FRM 和第二阶段 SGM。
官方 README 的 IC13/IIIT5k 列和 Tiny OST 分数与配套 CSV 有差异，
核对记录见 [source-discrepancies.md](docs/source-discrepancies.md)。

## 环境与数据

宿主 GPU 0 有其他任务；本实验容器映射宿主 1、2、3 为容器 0、1、2。
NGC 25.12 支持本机 Blackwell GPU；环境与论文原版并非逐包相同。

```bash
docker build -f reproduction/Dockerfile -t svtrv2-distillation:ngc25.12 .
docker run -d --name svtrv2-distillation --runtime=runc \
  --device=nvidia.com/gpu=1 --device=nvidia.com/gpu=2 --device=nvidia.com/gpu=3 \
  -e NVIDIA_VISIBLE_DEVICES=void \
  --shm-size 16g -v "$PWD:/workspace" -w /workspace \
  svtrv2-distillation:ngc25.12
docker exec svtrv2-distillation bash reproduction/scripts/download_weights.sh
docker exec svtrv2-distillation python reproduction/scripts/download_data.py
```

下载官方 Union14M-L-Filtered 五个训练 LMDB、Common 六测试集、Union14M
七测试子集、OST 两子集。按固定数据 revision 和 SHA256 验证；2 MiB 分块
缓存可重试。数据约 13 GB；checkpoint 和训练输出另计。下载遵循原数据集许可，
不向 Git 提交数据和模型二进制。

## 验证与训练

官方分类损失数值对照需要额外下载两份参考文件到被忽略的 references/：

```bash
docker exec svtrv2-distillation bash reproduction/scripts/download_references.sh
docker exec svtrv2-distillation python -m reproduction.tests.test_losses
docker exec svtrv2-distillation python -m reproduction.scripts.run_suite --smoke
```

完整五组实验：

```bash
docker exec -d svtrv2-distillation bash -c \
  'bash reproduction/scripts/run_full.sh > logs/full-pipeline.log 2>&1'
docker exec svtrv2-distillation tail -f logs/full-suite.log
# 单组逐批损失、吞吐和 ETA：
docker exec svtrv2-distillation tail -f reproduction/runs/full/none/stage1/console.log
```

每个 GPU 负责一条串行队列；成功阶段通过 completed.json 跳过。中断后重新
运行从 latest.pth 的下一个 epoch 恢复。单条命令例如：

```bash
docker exec -e CUDA_VISIBLE_DEVICES=0 svtrv2-distillation python -m reproduction.train \
  --method rld --stage 1 --epochs 20 --output reproduction/runs/manual/rld-stage1
```

学生权重、优化器和训练日志在 `reproduction/runs/`，不提交 Git。每组训练
完成后，队列自动严格重载 CTC 推理权重，在全部 15 个测试子集上评估 clean、
dark、noise、blur，同时测 CER、词准确率、参数量、延迟、吞吐和显存。

只验证官方权重：

```bash
docker exec -e CUDA_VISIBLE_DEVICES=0 svtrv2-distillation python -m reproduction.evaluate \
  --size tiny --suite common --output reproduction/results/tiny-official-common.json
```

所有汇总使用 `python -m reproduction.scripts.report` 生成；不存在结果的
完整实验会明确显示 pending，不会复用短跑精度填表。

## 本次运行的 GPU 故障恢复

2026-10-30，旧容器的新进程出现 NVML Unknown Error，基线第二阶段在训练前
退出；已完成的第一阶段 20 epochs 和仍在训练的 KD/RLD 均保留。恢复容器
`svtrv2-cdi-recovery` 使用 CDI 显式映射宿主 GPU 1/2/3，pip 环境与原容器
逐项一致。审计记录见 `results/gpu-recovery-20261030.json`。CDI 配置要求见
[NVIDIA 文档](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)。

当前续跑调度在宿主运行：

```bash
python3 reproduction/scripts/recover_suite.py --self-check
python3 -m reproduction.tests.test_recovery
# 调度已运行时不要再启动；共用 full-pipeline.lock 防止重复队列。
python3 -u reproduction/scripts/recover_suite.py > logs/recovery-suite.log 2>&1
```

调度同时检查两个容器的训练/评估进程及宿主 GPU 计算进程；仅在没有计算
进程的 GPU 上启动下一组，不根据剩余显存争用其他用户的 GPU。已完成阶段
沿用原 checkpoint，后续预算仍为每阶段 20 epochs。恢复不会重启旧容器、
Docker 或驱动。只有五组训练和全部 15 子集 × 4 条件评估都通过检查，才写入
完整套件完成标记。

本次用户要求改为单卡：`drain_to_one_gpu.py` 等 KD、RLD 当前阶段完成第 1
轮并验证完整 checkpoint 后停止这两个进程，基线继续占用宿主 GPU 1。基线
完成后使用 `recover_suite.py --host-gpu 1 --serial` 依次运行剩余方法；迁移
过程记录在 `logs/drain-to-one-gpu.log`。checkpoint 包含模型、优化器和学习率
调度器，但不包含完整随机数状态，续跑后的随机轨迹可能不同。
