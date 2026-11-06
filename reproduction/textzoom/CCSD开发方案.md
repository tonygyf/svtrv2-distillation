# E / CCSD-v1 开发协议 · 2026-11-06

仅开发一个候选，与D、E3-B、DLRG分离。知识对象为GT转写与易混淆负转写之间的序列判别间隔。不做帧KL或CTC字符对齐，不增加网络模块。

## 已有工作与定位

CTC序列/N-best蒸馏已有研究，不能把Top-K候选当作创新。Ding、Chen、Huo的Interspeech2019工作讨论帧对齐问题，并研究整句/片段N-best转写知识迁移：
https://www.isca-archive.org/interspeech_2019/ding19b_interspeech.pdf

KD-LTR（MM2023）已经在低分辨率STR中迁移视觉关注、语义和软序列知识：
https://arxiv.org/abs/2308.02770 ，https://github.com/csguoh/KD-LTR

N-best重排序也用于提高序列蒸馏伪标签质量，例见NAACL2024：
https://machinelearning.apple.com/research/accurate-knowledge-distillation

这些并不等同本实现的Huber间隔损失，但表明候选序列知识的总体思路不是空白。本次只检验低分辨率候选关系是否有用，尚无穷尽式新颖性证明。“反事实”只是候选假设的暂名，没有进行图像干预或识别因果效应，正式结果称候选序列间隔蒸馏更准确。

## 候选缓存

冻结官方SVTRv2 Tiny，分别读取训练集16522对HR/LR。两端均使用已有RGB bicubic32×128输入协议。

1. HR和LR各做prefix beam，宽度8，每帧保留top5非blank类别并保留当前prefix末字符；没有语言模型。它是剪枝近似搜索，不能称为全空间精确Top-K。
2. 合并两端候选。用当前94字符训练字典、最大25字符与CTC最小路径长度检查可行性。
3. 在lower-alnum规范化后，要求负转写与GT不同，编辑距离为1或2。大小写/标点等价项不计负样本，例如Modern!相对modern无效，mod ern也不能充当不同转写。
4. 对保留候选用全95类（含blank）的CTC前向算法精确重评分。相同规范化负转写保留LR概率最高的原始表示；每图按LR概率取最多4项。

负候选为空时只用CTC。没有把完整删除为空串的转写纳入候选，因此不覆盖所有blank/删除混淆。编辑距离在规范化字符串上计算，CTC概率在原始训练字符上计算；两种长度不总相同，原始长度变化另有审计记录。

所有候选构造与Teacher评分离线进行。缓存保留来源HR/LR/两者、原始CTC分数、GT、负候选和margin，Teacher参数哈希验证不变。没有用开发/测试候选更新训练缓存。

## 序列间隔目标

m_T=[logP_T(GT|HR)−logP_T(negative|HR)]/L_GT。
m_S=[logP_S(GT|LR)−logP_S(negative|LR)]/L_GT。

同一图所有候选都除以共同的真实训练标签长度，以减小样本长度造成的尺度差异，同时保持候选概率排序。没有对每个负候选分别除以其长度，也没有在N-best集合内重归一化概率。

L_E为Huber(m_S−m_T)的逐图均值，再对整个批量取均值；没有候选的图贡献0，仍保留真实标签CTC。Teacher margin停止梯度。Teacher的负margin保留，不截断、不根据正确性或置信度门控，本轮不混入B。

总loss=CTC+λ_E L_E。λ_E仅由固定1024张训练图的初始CTC/Huber均值比校准一次，之后固定，无搜索、无warmup。另报告两项梯度范数；损失尺度相等不保证梯度尺度相等，不据此再调参。

## 实验与检查

Student与E1同一官方Tiny初始化；seed42、30轮3900步、batch128、AdamW lr1e-4 wd0.05、余弦学习率、BF16、梯度裁剪5。所有训练样本每轮一次。推理仍为原Tiny的LR贪心CTC，不使用Teacher、候选或GT，参数量不增加。

- prefix beam与小型CTC路径穷举逐项比对，包括重复字符和blank。
- 完整CTC序列概率与枚举验证。
- 规范化重复/非法/不可行候选检查。
- Teacher目标无梯度；相同margin时loss为0；有差异时Student获得梯度。
- 无候选与整批分母检查，避免只对有候选的图额外放大loss。
- 关闭间隔项的三步真实模型参数/优化器与E1精确回归；开启后检查有限性与更新。

固定Last CER为主，Best按开发词准最早严格最大值选择，仅补充。对照E1、E2、E3-B同seed42，不把其多种子均值混入该表。单次相对E1的CER改善≥0.3pp仅允许考虑五种子验证，不是有效性结论；未达到则关闭本配置，不追加变体。

## 训练结束后的机制分析

另生成开发集837图的候选银行，规则完全相同。只在训练/选模结束后，比较E0、E1、CCSD对相同候选的Teacher-margin MAE、符号一致率、GT高于负候选比例和相关性；不用于调参。贪心识别仍用全部开发图，候选关系改善并不等于识别改善。

没有测试图推理。逐图配对bootstrap只条件于当前已拟合模型，开发集重复使用且没有场景聚类处理，不能推断跨种子稳定性。

## 产物

代码：ccsd.py、cache_ccsd.py、train_ccsd.py、run_ccsd.py。
结果：reproduction/results/textzoom/ccsd。
候选缓存与权重：reproduction/runs/textzoom-ccsd；诊断子目录不会注册为原生SwanLab正式实验。
当前研究页只显示E；D和更早阶段保留在同一归档页。正式CCSD训练完成后由既有同步服务注册到左侧列表。
