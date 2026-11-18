# 本次探索扩展的来源与边界

用户已在上一轮结束后明确授权继续：允许小幅改善或接近持平的候选进入探索。因此本次SAFM补种子不称为通过旧0.3pp门槛；旧报告、源码和权重均保留。本次补齐baseline/plain/safm的43、44，共6次，复用三组seed42；单LR协议不变。

备选固定四次seed42：freq、fusion、glyph、glyph_aux。均30轮3900步，按固定Last完整报告，不使用Test/ESTR，不按中途分数删实验。保留Last/Best及逐样本预测。最多GPU1/2/3，保留GPU0。

## 频率路线

依据Chen等，Frequency-aware Feature Fusion for Dense Image Prediction，TPAMI2024，DOI10.1109/TPAMI.2024.3449959，https://arxiv.org/abs/2408.12879 。本目录依据论文算法独立实现，没有复制未澄清许可证的FreqFusion源码。

浅层stage0与最终二维特征来自同一次LR前向。沿高度对齐，学习局部softmax低通核、残差高通核和有界双线性采样偏移，最终回到原深层网格并零初始化残差输出。与原文区别：非等比OCR网格、简化初始融合、共享低维通道、单组偏移、原CTC尺寸输出；不是完整FreqFusion复现。fusion为不使用动态滤波/偏移的简单跨尺度对照，参数量不完全匹配，必须报告此混杂。

## 字形路线

依据Yang等，Class-Aware Mask-guided feature refinement for scene text recognition，Pattern Recognition2024，DOI10.1016/j.patcog.2023.110244，https://arxiv.org/abs/2402.13643 。独立实现规范类别字形预测、上采样—下采样表征与形变采样/注意力融合。

目标由训练标签和DejaVuSans固定字体渲染；逐字符先二值化，再写类别ID，最后最近邻缩放，避免抗锯齿把边界变成错误字符类别。字体由镜像内matplotlib资源读取并记录哈希。它不是照片的像素标注，不假定与LR笔画配准。真实标签只参与训练目标，不作为Neck输入；推理只使用LR预测的结构特征。

glyph_aux保留仅训练期字形监督，评估时直接走原识别器；glyph增加推理期预测结构融合。分割项是逐图前景/背景平衡交叉熵，固定系数1；选择依据原论文lambda=1，基础监督在本项目为官方0.1CTC+SGM，损失尺度不声称与原文相同。

与原CAM区别：不替换SVTRv2，不引入TPS或作者ConvNeXt/自回归解码器，规范目标宽度随MSR变化，轻量分支和单组有界偏移，不使用作者预训练权重。本轮属于CAM启发型OCR适配，不能称作者方法严格复现，也不直接宣称原创。
