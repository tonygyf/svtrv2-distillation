# 源码接口、监督与论文模块映射

## 当前模型图

```mermaid
flowchart LR
 X[RGB MSR输入 Bx3xHxW] --> P[双卷积PatchEmbed H/4 W/4]
 P --> S1[Stage1 64通道 3层 局部卷积]
 S1 --> S2[Stage2 128通道 6层 局部和全局混合]
 S2 --> S3[Stage3 256通道 3层 全局]
 S3 --> F[二维特征 Bx256xH/8xW/4]
 F --> R[RCTC 行内混合与高度attention]
 R --> Z[BxTx95 logits T=W/4]
 F --> G[SMTRDecoder 子串前后向预测]
 Z --> CT[CTC监督]
 G --> SG[SGM监督 仅训练]
```

形状是按当前可整除MSR输入和卷积配置推导，不代表任意输入或每个中间tensor都已动态测量。构建和参数统计已CPU实测。

## 数据流与监督图

```mermaid
flowchart TB
 I[train1/train2 固定索引] --> LR[LR原图]
 I --> HR[HR原图]
 I --> GT[文字GT]
 LR --> A[按样本/epoch确定性PARSeq增强]
 A --> M[按原LR比例MSR]
 HR --> HM[同MSR桶 无PARSeq]
 GT --> LE[GTCLabelEncode 子串及CTC目标]
 M --> F[共享Tiny]
 HM -.仅历史双视图入口.-> F
 LE --> SL[CTC图数权重 + SGM token权重]
 F --> SL
 SL --> OPT[AdamW OneCycleLR 一次更新]
```

主监督：`L_sup=.1 L_CTC + L_SGM`。同一逻辑batch拆多个MSR微批，CTC按微批样本占比，SGM按前后子串有效token占比聚合。双视图入口是`.5 L_sup(LR)+.5 L_sup(aux)`；历史KD另加，不能忽略其相对放大。

```mermaid
flowchart LR
 X[仅LR输入] --> M[官方MSR]
 M --> E[原Tiny编码器]
 E --> R[RCTC]
 R --> C[argmax 合并相邻重复 去blank]
 C --> T[文本]
```

原模型不需要HR、辅助头、教师或SGM推理。新结构头若通过，应在checkpoint单独保存；移除后原始strict-load和logits一致性必须验证。

## 可复用位置

|接口|路径|限制|
|---|---|---|
|二维视觉特征|openrec/modeling/encoders/svtrv2_lnconv_two33.py:forward|最适合结构头；用hook/独立wrapper，不改官方实现|
|CTC前分类特征|openrec/modeling/decoders/rctc_decoder.py:fc输入|已经聚合高度，不足以恢复真实二维笔画位置|
|高度attention|同文件attn_ctc2d|按高度softmax；不是按字符实例分割的mask|
|语义辅助|openrec/modeling/decoders/smtr_decoder.py|从共享特征预测子串；无字形mask GT|
|官方组件|reproduction/textzoom/aligned/components.py|保持模型/词表/MSR/初始化不变|
|监督归一化|reproduction/textzoom/domain_transfer/train.py:supervised_loss|复用，避免微批token平均变更|
|评估|reproduction/textzoom/aligned/train.py:evaluate|固定837图；原始预测另做S/D/I；不按新Best挑结果|
|GT CTC占用后验|reproduction/textzoom/dlrg.py及kdltr/loss.py|已有实现，不能等同真实字符框/笔画标注|
|K4序列蒸馏|reproduction/textzoom/train.py:sequence_kd|自定义采样目标，不是SVTRv2官方loss|
|CPPD退化模拟|/home/gyf/ocr-curriculum-research/paired_frontier/degradation.py|固定32×128实现；移植MSR前重校准，不能直接调用assert固定尺寸版本|

## 已有方法与重复风险

|历史模块|目录|结论/新文献重叠|
|---|---|---|
|普通/置信度/正确性KD|train.py,reliability.py,e3*|E3权重不是新结构信息；PRISM不等于重命名置信度|
|字符后验DLRG|dlrg.py,train_dlrg.py|已有GT字符序列聚合；与新字符对齐提案重叠|
|TAG/条件选择|tag.py,conditional_kd|教师优势/可靠性已尝试，不重置为新方法|
|单层FD/AGRD|feature_distillation.py,agrd.py|特征拟合/残差已有；轻量HR特征重建不是完全未探索|
|CCSD|ccsd.py,train_ccsd.py|候选序列关系已有|
|APCRD/自适应|transfer_control.py,student_adaptive|调度/梯度调整已有|
|R/A/K|geometry/model.py,domain_transfer|恢复网络改变推理、增强改变数据；不能与移除型结构头混为一谈|
|HR/MR/LR顺序|staged_aux,order_controls,endpoint_controls|大量完成；无独立稳定顺序证据|
|长度/blank/一致性|length_intervention,moment_kd,drop_path|输出时序诊断保留；不是唯一病因|
|KD-LTR|kdltr|视觉焦点/字符语义/软标签已联合适配且失败；未证明每项单独必然失败|

## 13篇机制对应与优先级

|论文|可迁移对象|当前重叠|未覆盖/障碍|阶段|
|---|---|---|---|---|
|TiGeSR|显式结构目标、多任务边缘loss|普通HR辅助不是mask预测|轻量结构头；目标生成与配准|1|
|Text Gestalt|笔画attention监督|已有attention/特征KD|笔画识别器预训练、规则字典；不能拿CTC当笔画|1/3|
|GlyphTSR|区域结构增强/TIRL思想|已有局部加权|全文/代码不足，不编写其loss|暂缓|
|TATT|语义先验-空间attention|SGM、KD-LTR部分覆盖|原模块位于SR推理路径，移除后需新设计|备选|
|PEAN|多任务恢复与识别|SGM已是辅助识别|不是直接可插拔小头；扩散先验开销|1思想|
|PRISM|潜在结构均值/方差|标量置信度不同|完整训练缺失；方差不等于已校准可靠性|2|
|StyleSRN|Gram统计一致性|FD/统计桥接部分接近|空间不敏感无法保证字符身份；风格负对照|2备选|
|LEMMA|显式位置压缩展开/跨模态融合|已有RCTC高度attention、KD-LTRmask|位置GT可靠性、推理成本|3|
|CCDPlus/CCD|局部字符表征、自监督|DLRG/KD-LTR已有字符池化|CCDPlus未证完整代码；需分割和跨视图对应|4|
|DCTC|CTC潜在帧标签正则|当前未找到正式实现|双CTC计算、内部backward、SGM权重与reduction|4独立|
|Blank分析|非blank邻域帧选择|已有事后blank标量校准|训练时序mask不同；HR/LR尖峰未对齐|4独立|
|UnionST|渲染mask/坐标/多退化|CPPD仅相机退化替代|新来源与字库预算；并非官方课程调度器|5|
|EfficientNetV2|尺寸和正则联动|旧固定阶段与MSR不同|MSR不是随epoch缩放；小宽度可能CTC不可行|5|

## 原创性边界

以上现阶段均为A/B/C类复现、迁移或组合。只有新机制、单模块证据、增量消融及独立来源泛化均成立后才讨论D/E。不得用论文中的SR→外部识别器分数证明Tiny训练期小头会有效。
