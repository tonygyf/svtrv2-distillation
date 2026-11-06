# TextZoom HR→LR 首轮对照

当前阶段：[APCRD统一入口三种子归因比较](APCRD归因比较方案.md)已完成，五策略各42/43/44种子共15次完整训练。[审核结论](../results/textzoom/apcrd-attribution/审核结论.md)与[论文证据总入口](../results/paper-evidence/README.md)。

上一轮：[APCRD渐进自适应训练框架](APCRD训练框架.md)，四个可切换分支，正式seed42已完成；结果在 `../results/textzoom/apcrd/`。

上一阶段入口：[C阶段迁移完整验证方案](C阶段迁移完整验证方案.md)。C-Sup、C-FixedKD、C-RelayKD各五种子，固定30轮3900步；与既有五种子E1/E3-B比较。这里的C指分阶段教师接力，和下文首轮实验及后来的无KD像素课程E1-C分开记录。协议与结果在 `../results/textzoom/staged-transfer/`，当前页仍为 [SwanLab图表页](http://100.88.81.10:5094/charts)，旧实验在同页归档入口。

另按用户提出的严格E3-B Stage-wise方案补做一次seed42，见 [E6方案](E6Stagewise验证方案.md) 与 `../results/textzoom/stagewise-e3b/E6单种子检查.md`；这轮合计16次新正式训练，E6与C五种子分表，不混合统计。

容器内执行 `python -m reproduction.textzoom.run_staged_transfer` 可继续固定协议队列；完成后执行 `python -m reproduction.textzoom.audit_staged_transfer` 做CPU审计。脚本会核对冻结源码、数据及预检协议，不能在续跑时更换方法。`plot_staged_transfer` 模块仅导出已完成结果的PNG/SVG，无训练或测试推理。

执行依据：[用户研究方案](../docs/textzoom-research-proposal.md)。本轮完成 E0～E2 及教师适配对照；对齐感知、正确性门控、质量加权和多层特征作为后续有条件的研究步骤，不宣称已经实现创新。

## 数据与划分

官方来源：[TextZoom](https://github.com/WenjiaWang0312/TextZoom)，使用其 README 的 Google Drive LMDB 文件。下载脚本固定五个文件 ID，支持断点重试，记录字节数与下载后的 SHA256；没有声称使用作者提供的远程校验和。

- train1：14573 对；train2：2794 对；合计 17367 对。
- 测试：Easy 1619、Medium 1411、Hard 1343；合计 4373 对。
- 所有 HR/LR 均解码检查，未发现损坏；训练与测试没有完全相同的图像字节哈希。
- 8 条训练标签按现有 94 字符字典过滤后为空或超长，排除并保留审计。
- 余下 16522 对用于训练、837 对用于开发验证。按训练 HR 文件哈希固定划分；完全相同的 HR 图像进入同一侧。没有使用测试子集选 epoch。
- 这种划分不保证所有同场景近重复图像分离，现有预训练语料与 TextZoom 的来源重叠情况也尚未核实。

完整逐样本审计保存在 `../results/textzoom/data-audit.json`，不提交 Git；下载来源与 SHA256 在 `download-manifest.json`。

## 公平比较

| 编号 | 学生初始化 / 训练 | 教师 |
| --- | --- | --- |
| E0 官方 Tiny | 官方 Tiny 权重直接评估 HR/LR | — |
| E0 已复现 Tiny | 前轮无蒸馏最终权重直接评估 HR/LR | — |
| 参考 Base | 官方 Base 直接评估 HR/LR，额外能力参考 | — |
| E1 | 官方 Tiny 初始化，LR 有监督微调 30 轮 | — |
| T | 同一官方 Tiny 初始化，HR 有监督微调 30 轮 | — |
| E2 | 同一官方 Tiny 初始化，LR 标签 + HR→LR 序列蒸馏 30 轮 | 原始官方 Tiny，冻结 |
| E2T | 同一官方 Tiny 初始化，LR 标签 + HR→LR 序列蒸馏 30 轮 | T 的 HR 开发集 Best，冻结 |

E1/E2/E2T 没有串联额外微调预算；它们都从同一个权重独立训练。教师 T 在学生训练前单独适配，成本和检查点单独记录。各模型均评 HR 与 LR，Best 和 Last 分开报告；Last 还在全部 15 个标准 STR 测试子集上评估通用识别保留情况。固定 batch 128、种子 42、AdamW、学习率 1e-4、weight decay 0.05、逐步 cosine 衰减、BF16、梯度裁剪 5；各学生均 3900 次更新。

输入统一采用 RGB、双三次缩放至 32×128、归一化至 [-1,1]。这是一套明确的首轮 TextZoom 对照协议，和官方 SVTRv2 原生 MSR 评估输入不同；不能直接宣称复现 TextZoom 其他论文或 SVTRv2 原论文分数。标准 STR 保留测试使用官方 MSR。

## 蒸馏与恢复

普通 E2 使用 CTC **序列分布**的 Monte Carlo 交叉熵：教师在 HR 上给出路径概率，每图采样 4 条路径，CTC 折叠成文字序列，学生在 LR 上最大化这些序列的 CTC 概率。使用按目标长度归一化的 CTC NLL、temperature=1、KD 权重 1，首轮线性 warmup。它传递教师分布而非直接逐帧 KL，不假设 HR/LR 字符位置一致。空转写作为合法 CTC 序列参与损失。

教师始终 eval、冻结且无梯度，训练前后完整状态哈希校验。教师构建后恢复学生随机数状态；KD 权重为零时，有/无教师两次真实短跑的学生权重完全一致，验证记录在 `rng-check.json`。正式 checkpoint 原子写入模型、优化器、调度器与 Python、NumPy、Torch CPU/CUDA 随机状态，按完整轮次恢复。早期未匹配 dropout 状态的未完成试跑移入被忽略的 diagnostics，未纳入正式比较。

每轮只评训练集划出的开发集，Best 只按开发集准确率选择。测试报告包含原文严格准确率、ASCII 小写字母数字规范化词准确率、汇总 CER 和覆盖样本数。保留逐图预测，以供 HR/LR 错误分析。TextZoom 总分为三个子集合并后的按图加权准确率，同时保留各难度结果。

## 命令与可视化

在现有容器内执行：

```bash
python -m reproduction.textzoom.download
python -m reproduction.textzoom.data
python -m reproduction.tests.test_textzoom
CUDA_VISIBLE_DEVICES=0 python -u -m reproduction.textzoom.run_suite
```

容器 GPU 0 对应宿主 GPU 1。队列只用这一张卡。完成的阶段不会重复训练；报告、预测、事件与权重分别在 `reproduction/results/textzoom/` 和 `reproduction/runs/textzoom/`。结果服务按文件变化自动更新 [SwanLab 图表页](http://100.88.81.10:5094/charts)。

首轮实际结果见 [结果总结](../results/textzoom/首轮结果总结.md)。后续质量加权、对齐改进与多层特征不是本轮已完成的算法；普通蒸馏的当前收益很小，应结合配对得失样本和通用识别退化判断下一步。


## 2026-11-05：训练审查及三种子复核

E1/E2 的 seed 42、43、44 已完成同配置 30 轮重复，最新审查见 [训练审查与三种子结果](../results/textzoom/训练审查与三种子结果.md)。固定 Last 的词准确率均值为 E1 73.344%、E2 73.588%；CER 均值为 16.130%、16.056%，但 CER 有一个种子略变差，不能宣称稳定改善。Best 只按训练内部开发集选择，六个 Best 均已独立复算开发集。

新增算法已暂停。本轮 E2 是自实现的 CTC 序列分布蒸馏对照，不等同于 RLD/SKD 论文算法。此前约 69% 的教师结果是 LR 输入诊断；它实际用于授课的 HR 测试词准确率超过 92%，两种输入不能混为同一能力比较。

容器内只读审查命令：`CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 python -m reproduction.textzoom.audit_training`。会核对六次运行的日志、配置、优化器计数、权重变化、独立开发集成绩，并用小批真实训练图回放梯度，不改写已有训练检查点。
