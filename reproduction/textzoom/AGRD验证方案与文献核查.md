# D / AGRD逐阶段验证 · 2026-11-06

本轮只检验D。E作为理论备选，F不投入计算。不把DLRG/E3-B/FD叠加到新候选。A已有单种子原型、B部分完成、C只有相关对照，沿用此前覆盖核查，不把三者统称已全部完成。

## 文献核查

- KD-LTR：One-stage Low-resolution Text Recognition with High-resolution Knowledge Transfer，MM2023，已涉及HR→LR视觉关注、语义对比及软转写知识。不能把普通HR特征指导或字符关注图当新贡献。原文：https://arxiv.org/abs/2308.02770 ，作者代码：https://github.com/csguoh/KD-LTR 。
- DCTC：Self-Distillation Regularized Connectionist Temporal Classification Loss for Text Recognition，AAAI2024，研究CTC自蒸馏与MAP潜在对齐。原文：https://ojs.aaai.org/index.php/AAAI/article/download/28575/29118 。
- DARLING：Choose What You Need: Disentangled Representation Learning for Scene Text Recognition, Removal and Editing，CVPR2024，已涉及文字内容与风格表示解耦。原文：https://openaccess.thecvf.com/content/CVPR2024/html/Zhang_Choose_What_You_Need_Disentangled_Representation_Learning_for_Scene_Text_CVPR_2024_paper.html 。
- Cloze Self-Distillation，CVPR2025，基于上下文软预测和伪标签缓解标注噪声。原文：https://openaccess.thecvf.com/content/CVPR2025/papers/Maracani_Accurate_Scene_Text_Recognition_with_Efficient_Model_Scaling_and_Cloze_CVPR_2025_paper.pdf 。
- CCD：Cross-corruption distillation for robust instruction following under text corruptions，ETRI Journal，2026-09-21首次发表。确实研究扰动诱发的输出响应差异，但任务是文本扰动下的指令跟随，并非直接验证视觉退化OCR。因此是F的相关机制，不能仅凭标题宣称F完全重复。原文：https://onlinelibrary.wiley.com/doi/abs/10.4218/etrij.2026-0159 。
- ResKD已研究残差引导的额外学生补偿：https://arxiv.org/abs/2006.04719 。Attention Transfer已有基于激活/梯度的关注迁移：https://arxiv.org/abs/1612.03928 。故“残差分支＋梯度掩码”本身不能主张首创，需要确认OCR任务中的对象定义、效用和现有机制差异。
- TextZoom原论文讨论成对采集的错位与对齐模块：https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123550647.pdf 。本轮采用的局部匹配不是其CAM原样复现。

本轮是针对性查证，不是穷尽新颖性检索；没有把未读论文的细节补成事实。

## 阶段1：冻结模型诊断

Teacher为官方Tiny；Student为既有E1 seed42 Last，两者参数全冻结。训练样本按固定seed20261106选2048张，开发集全837张；不读测试图。两端输入沿用32×128协议，末层空间特征[B,256,4,32]。

以LR网格为锚，局部±1行/±2列余弦最近邻把HR特征传输到LR位置；相似度相同时优先短位移。这使残差与学生推理坐标一致，但并不保证正确几何配准。

M=|∂logP_CTC(GT|HR)/∂FHR| / (该绝对梯度＋每图绝对梯度均值＋eps)，停止梯度，范围[0,1]。M随HR特征一起传输到LR网格。这里只用教师特征的一阶梯度，不求CTC二阶导数。M称“识别敏感度”，不能直接称字形分割真值。

对照raw、aligned、sensitive残差，以及打乱HR配对的局部匹配；同时记录残差能量、位移、双向匹配一致性及oracle注入后的CTC识别。最近邻天然能降低特征距离，所以能量下降不是几何纠错的证明。oracle使用HR和GT，只用于诊断，绝非可部署成绩。

## 阶段2：可预测性

只用冻结Student的LR特征预测目标，输入不含HR、GT或教师输出。每种目标各测一个固定线性1×1岭回归和一个3×3→32→1×1小卷积；共6个拟合，不做超参数网格。小卷积固定20轮、只用训练图优化，取Last，不按开发分数选轮。

同时报告R²、Pearson、零预测/训练均值预测MSE，以及实际注入冻结Student后的CER。raw残差中显式包含−FLR，故再以“打乱HR、保留LR成分”的线性对照限制解释。不能把正R²本身当成恢复了缺失HR信息。

开发图上的探针效用用同一FP16缓存特征基线比较，另审计它与FP32原E1的差异。均值MSE优势及CER差异按图配对bootstrap，不把128个位置当独立样本。开发集已复用，不作确认性显著性结论。

原诊断脚本额外设了“冻结非线性探针CER改善≥0.3pp才完整训练”的保守门槛，原失败记录保留。该门槛比用户阶段2“可预测后单种子短跑”的原要求更强。阶段3据正R²、MSE优势和小的正向预测效用按原计划执行，**不改变诊断结果、目标定义或损失，不把这次放行当成支持五种子训练**。

## 阶段3：唯一完整模型候选

AGRD-v1：与E1同一官方Tiny初始化，加入零输出初始化的小残差分支，输入Student LR特征，经训练Teacher-LR通道均值/标准差归一化；残差加回Student特征后经过原CTC头。分支参数约8.2万，推理保留此分支，不需要HR、GT或Teacher。

训练缓存只含16522张训练图的固定Teacher sensitive残差。全部样本仍有真实标签CTC监督；loss=CTC+λR SmoothL1。λR只用训练集固定1024张的初始CTC/SmoothL1均值比校准一次，不搜索、不按开发结果改权重。总30轮3900步，batch128，AdamW lr1e-4 wd0.05，余弦学习率，BF16及裁剪5，与E1一致。

零输出初始化保证首次前向保持原学生；关闭补偿时的真实模型三步参数/优化器与E1精确回归，再验证开启后的三步有限性。正式主结果为固定Last，Best按开发词准选择，仅补充。

阶段3以同seed42 E1为开发筛选主对照，CER改善≥0.3pp才进入后续配对五种子验证；E3-B同seed结果一并展示，不用幸运的E3-B seed42单独判负。单种子不支持稳定有效性。若进入五种子，仍要求CER均值改善≥0.3pp且≥4/5改善，并报告配对不确定性、推理成本和容量对照。

## E / F备选边界

E暂不训练：需核查已有序列/N-best KD及KD-LTR的候选路径使用。负候选必须在当前94字符训练字典、CTC可行长度与lower-alnum评估规范下真正不同；例如插入空格的“mod ern”在规范化后可能等同“modern”，不能当有效反事实负样本。

F暂不训练：需定义CTC序列而非简单帧logit差异，并与CCD的响应迁移机制逐项比较，不能靠任务名更换宣称新颖。
