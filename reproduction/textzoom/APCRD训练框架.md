# APCRD：可切换的渐进迁移训练框架

本轮正式运行一个 Tiny→Tiny seed42、30 epoch / 3900 step。结果、固定协议、检查报告及逐图配对区间在 `../results/textzoom/apcrd/`。当前看板为 http://100.88.81.10:5094/charts ，C/E6和更早实验在同一入口归档。

## 四个分支

| `--policy` | 更新方式 |
|---|---|
| `supervised` | 原始真实标签CTC，复现E1 |
| `e3b` | 原E3-B置信度加权序列KD，含原首轮线性预热 |
| `progressive` | 原E3-B样本权重与KD不变，改为四阶段系数 |
| `adaptive` | 四阶段系数，加CTC优先梯度投影及范数上限；本轮正式使用 |

`train_transfer.py` 负责训练；`transfer_control.py` 负责调度、梯度控制及状态监控；`run_transfer.py` 串行执行检查、训练、开发评估、汇总。旧训练入口和结果不改写。

Student始终接收真实LR并全参数训练；Teacher始终接收HR且冻结。初始化、数据顺序、优化器、LR日程、训练预算与基线匹配；不在阶段切换时重置优化器。前5轮λ=0，随后10轮余弦增到1，中间10轮保持1，最后5轮余弦减到0。各阶段末保存检查点；保留Last与按开发词准选择的Best。

KD不是逐帧KL：沿用E3-B，教师CTC采样K=4条折叠转写，在学生上计算长度归一化的序列CTC交叉熵。置信度是教师贪心转写的CTC序列概率几何均值。样本归一化方式不变。

## 自适应更新

分别计算完整Student参数上的监督梯度 `gC` 和KD梯度 `gK`。若内积为负，只将 `gK` 在 `gC` 方向的负分量去掉；再将KD范数限制到CTC范数以内。最终交给原clip5与AdamW的是 `gC + λ(t) * capped_gK`。

这是[Gradient Surgery / PCGrad](https://arxiv.org/abs/2001.06782)已知投影思想的非对称、监督优先应用，增加范数约束；不是新颖性证明，也不是Bright-to-Dark的双层优化复现。只约束原始梯度，不能保证AdamW预条件后的有限更新必然提升性能。无需CTC二阶导数。

StudentMonitor记录训练CTC和训练词准的EMA，用于观察；本版阶段边界固定，不按EMA阈值改变阶段。真正的自适应控制使用当前训练批次的监督/KD梯度，不读取验证或测试反馈。没有额外添加逐样本学生权重或字符级Loss。

## 执行与恢复

在既有容器 `/workspace` 内、`CUDA_VISIBLE_DEVICES=0`（对应本机GPU1）执行：

```bash
python -m reproduction.textzoom.run_transfer
```

该入口有串行锁、协议/源码/数据哈希检查、完成结果复用和未完成轮次恢复。正式结果目录已冻结，改算法时必须新建输出与协议，不能覆盖本次结果。

单独开发分支可用新的输出目录：

```bash
python -m reproduction.textzoom.train_transfer --policy progressive --seed 42 --output reproduction/runs/textzoom-transfer/progressive-development
```

默认30轮、5/10/10/5、KD最大1、梯度比率1。独立命令不会自动排队，请不要与既有训练抢占GPU。

记录每轮CTC/KD、教师权重直方图与分位数、学生表现、计划λ与实际KD系数、梯度范数及冲突比例；另每10步保留详细日志。历史字段 `kd_schedule_sum` 存储的是轮均值，图表按轮均值展示。

## 检查与本轮结论

5项控制器单测通过；四分支短跑精确匹配原E1/E3-B或E1预热，激活自适应KD确实改变Student。正式训练完成174参数张量各3900次更新，Teacher哈希保持不变，全部阶段快照及Best/Last开发重评估已核对。

|方法，seed42固定Last|词准 %|CER %|
|---|---:|---:|
|E1|66.428|20.474|
|E3-B|66.786|19.847|
|APCRD-v1|67.264|20.404|

词准提高但CER未超过E3-B。按预设双基线规则未追加种子。仅正式运行adaptive；尚未通过完整progressive分支消融区分调度、投影和范数上限的各自贡献。没有新测试集推理，没有独立泛化结论，也不声称一次训练证明稳定提升。

补充审计：3步精确一致不等于整段训练逐比特一致。正式预热前四轮开发词准与历史E1一致，第五轮不同；此时KD实际更新仍严格为零。首个日志CTC差异见 `mechanism-audit.json`，原因尚未定位，不能将单种子全部差异归因于新机制。
