# Dev837 · 固定预算质量辅助探索

工程目标是旧 Dev837 的词准确率达到70%；所有结果仍是探索性结果。部署保留官方 SVTRv2 Tiny，仅输入 LR。官方 MSR、SGM、GTCLoss、优化器、学习率、初始化、数据划分、30 Epoch/3900 Step及真实LR主分支不变。

本轮只有四次正式训练：复用 HMH seed42，补43/44；新增 `AQ-Rank` 和 `AQ-Shuffle` 各seed42。不会根据中途结果自动增加变体、种子或轮次。

## 新机制与对照

主、辅官方监督损失各0.5，不增加KD、字符损失或部署分支。

- 每个样本在真实LR主分支已有前向的logits上，额外计算无梯度CTC NLL/原始目标长度。仅将它作为下一轮排序状态，不改变本轮损失或更新权重。
- `AQ-Rank` 将上一轮难度最高三分之一分配HR辅助，中间MR，最低LR。第一次没有分数，采用固定私有随机顺序。
- `AQ-Shuffle` 用随机顺序分配相同数量的HR/MR/LR，也计算、记录训练分数，匹配额外计算开销。它与Rank首轮分配完全相同。
- 每轮三个域样本数尽量均衡，余数按轮次循环分配。30轮累计各165220，Rank/Shuffle逐轮域计数完全相同；不约束每个样本各10次。因此历史逐图等曝光随机混合仅作次级对照。
- 两个CTC不可行训练ID的难度标为未知，排序时用有限样本的中位数；不把官方zero_infinity产生的零值当成“容易”。真实监督及所有样本仍保留。
- 该分数是增强后的训练识别难度，不是校准过的物理质量。BatchNorm、每批域构成及数据增强的交互仍可能影响结果，不能只凭提升认定唯一机制。

每轮的样本分配和分数写入 `quality-trace.npz` 并纳入检查点，支持恢复与精确重放。主LR的顺序和增强哈希与已有同种子S1逐轮核对。Best按开发词准首次严格最大选取，Last固定第30轮主报告，两者分开。

## 执行与验证

以下命令在现有Docker内执行，调度器仅使用已配置的GPU1、2；先核验进程、显存与利用率，最多占用两张，不终止其他任务。已完成的正式运行自动复用。

```bash
python -m reproduction.textzoom.explore70.run --part hmh
python -m reproduction.textzoom.explore70.preflight
python -m reproduction.textzoom.explore70.run --part quality
CUDA_VISIBLE_DEVICES= python -m reproduction.textzoom.explore70_analysis
```

预检包括5项单元检查和两个策略各2轮×3步短跑：首3步模型、优化器、调度器、随机状态和分数状态相同；第二轮策略确实分化。正式配置不使用短跑分数选算法。

报告在 `reproduction/results/textzoom/explore70-v1/`。中文总结、Best/Last、逐种子配对差值、字符编辑变化、bootstrap及各运行审计均保留；不得把单种子图像bootstrap解释为训练随机性验证。

SwanLab `http://100.88.81.10:5094/charts` 默认一页显示本轮进度、柱状图、训练曲线和真实LR错误样本；历史页面折叠为归档。新正式训练通过原有native_sync纳入左侧记录，不删除历史实验。

## 独立验证隔离

`seal.py`下载固定revision的ESTR真实夜景子集，`profile_sealed_validation.py`核查60张图的标注映射、字典和原文件哈希。数据保留在 `data/independent-sealed/`，不被训练或开发集评估入口读取。

这是跨照明候选，规模小，不是已合格的大规模真实LR确认集。场景、上游预训练和其他项目的使用记录仍需审查，登记文件中 `model_inference_allowed=false`。本轮不评估任何模型，不使用这些标签挑选训练方案。来源：[作者数据集](https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset)、[对应论文](https://arxiv.org/abs/2604.23685)。
