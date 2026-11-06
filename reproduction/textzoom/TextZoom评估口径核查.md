# TextZoom评估口径初查

核查日期2026-11-05。本次只读取已有报告和原始论文，未新增测试集推理，也未据测试表现调整FD协议。

## 本项目两个分数的含义

|已有模型|训练划分开发集|官方测试集|
|---|---:|---:|
|E1 seed42 Last|837图，词准66.4277%|4373图，词准73.3592%|
|E2 seed42 Last|837图，词准66.1888%|4373图，词准73.5193%|

开发集从官方训练数据按固定HR哈希划出；不是官方easy/medium/hard测试集的子集。历史测试值来自 `reproduction/results/textzoom/E1-lrft-last.json` 和 `E2-rawKD-last.json`，按三子集样本数加权，不是把三个准确率等权平均。

因此“开发集66%低于某篇TextZoom测试结果”不能直接说明基线有实现错误。训练标签、样本难度、归一化和识别器也需一致。

## 已核对的原始来源

- [TextZoom/TSRN原论文，ECCV2020作者预印本](https://arxiv.org/abs/2005.03341)：任务为真实场景文字图像超分辨率。
- [TATT原论文，CVPR2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Ma_A_Text_Attention_Network_for_Spatial_Deformation_Robust_Scene_Text_CVPR_2022_paper.pdf)：TextZoom使用17367对训练图像；测试为easy1619、medium1411、hard1343。它训练超分网络并以文字识别评价可读性。
- [C3-STISR原论文，IJCAI2022](https://www.ijcai.org/proceedings/2022/0238.pdf)：利用识别、视觉和语言线索指导超分辨率，并非本项目直接微调LR识别器的相同系统。
- [ECCV2024论文表1原始PDF](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/02357.pdf)：同一TextZoom表分别报告CRNN、MORAN、ASTER识别率，明确区分LR bicubic与HR参考及SR方法，说明识别器是不可忽略的比较条件。

本项目采用SVTRv2-Tiny及官方Union14M预训练权重，直接更新识别器；不能把现有73%直接宣布优于以上SR方法。公平比较需固定测试集合、识别器及其训练/冻结方式、预训练数据、图像尺寸和文本归一化，必要时重新评估对方输出。

## 本轮已确认的输入与训练

HR、LR均RGB bicubic到32×128并归一化到[-1,1]，不存在模型一端直接使用低分辨率原尺寸的情况。两端最后encoder特征同为[B,256,4,32]。

五种子仍沿用这个输入协议，不在同轮改变分辨率或预训练设置。全参数优化与3900步预算由配置、优化器状态及梯度诊断验证。

Best分数高于Last本身不是过拟合证据：Best就是按开发词准极大值选择。是否过拟合要结合逐轮趋势与跨种子结果，不能因单个峰值改选模规则。

预训练精确重叠已有本地审计，场景级同源尚未完全排除；历史TextZoom测试分数也已被查看过，不能声称它是从未接触的独立外部泛化集。真正独立的外部测试仍待建立。
