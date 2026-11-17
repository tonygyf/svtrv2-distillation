# 文献—源码—模块证据矩阵

日期：2026-11-16。本表是原文关键方法、消融与选定官方源码的静态审计，**不是作者实验复现报告**。11篇指定论文取得全文；另取得CCD 2023供辨别CCDPlus来源。GlyphTSR、CCDPlus仅核查出版元数据与作者仓库，缺全文。源码固定版本、下载URL与SHA256见evidence各仓库manifest及downloaded-sources.json；没有安装或运行第三方训练系统。

## 总览

|论文|知识对象/方法|官方实现资格|本项目决策|
|---|---|---|---|
|TiGeSR, CVPR2026|显式glyph与RGB联合扩散、两阶段恢复|训练代码可读；依赖VAE、mask、预训练组件|仅借鉴结构目标；不搬整套扩散|
|Text Gestalt, AAAI2022|笔画识别器注意力监督|训练loss可读；依赖预训练笔画识别器|Stage1依据；非直接字符mask|
|GlyphTSR, TIP2026|文本区域/字形指导|仅benchmark仓库，无模型Python代码；缺全文|暂缓实现|
|TATT, CVPR2022|文本先验二维注意力与空间形变约束|多模型混合训练仓库，须限定对应分支|后续独立位置/先验模块|
|PEAN, ACM MM2024|扩散修正文本先验、注意力调制|训练入口及模型可读，多个外部组件|暂不引入扩散；参考独立辅助监督|
|PRISM, 2026预印本|先验流匹配与概率结构表征|模型/推理有；完整训练入口未找到|Stage2概念依据，不能称完整复现|
|StyleSRN, ICCV2025|文本风格嵌入与Gram监督|模型有；论文Gram训练loss未找到|独立候选，非默认有效组件|
|LEMMA, IJCAI2023|位置显式增强与语义融合|模型、训练loss可读|注意与既有KD-LTR重叠|
|CCDPlus, TPAMI2025|字符到字符蒸馏|关联仓库标注CCD 2023；缺Plus全文|不可当Plus完整源码|
|DCTC, AAAI2024|CTC潜在对齐自蒸馏|纯PyTorch参考实现；原论文另有CUDA/Paddle实现|Stage4独立小模块|
|Analyzing the Importance of Blank…, Interspeech2025|blank邻域选择的CTC蒸馏|ASR实验脚本与依赖链|Stage4独立对照，不等价blank logit校准|
|UnionST, CVPR2026|合成引擎与自演化数据|渲染代码、字符mask/坐标输出|Stage5新数据预算单独控制|
|EfficientNetV2, ICML2021|联合调整尺寸、增强与正则|TensorFlow训练源码|课程参考；不是OCR尺寸直接套用|

## 1. TiGeSR

**Restore Text First, Enhance Image Later: Two-Stage Scene Text Image Super-Resolution with Glyph Structure Guidance**。Minxing Luo、Linlong Fan、Qiushi Wang等，CVPR2026。[原文](https://openaccess.thecvf.com/content/CVPR2026/papers/Luo_Restore_Text_First_Enhance_Image_Later_Two-Stage_Scene_Text_Image_CVPR_2026_paper.pdf)；[作者代码](https://github.com/OpenVeraTeam/TiGeSR)。Apache-2.0代码，外部模型/数据另计。

Stage1同时恢复图像与glyph latent，Stage2以恢复结构指导更强图像生成。配置指向UNet2OutPipeline_wEncoder；DiffTSR_base.py实际路径有RGB/mask噪声MSE、20倍sigmoid focal、mask像素L2与Sobel边缘MSE。**当前执行路径不包含Dice有效项**，不能按函数名抄公式。不是一个即插即用的轻量文字边缘头。

Mask依赖预处理和合成监督，真实标签字符串不足以还原照片的字体位置。Table6中粗糙字体/SAM目标并非总好于Empty Mask：错误结构可能有害。迁移方案是训练期轻量HR结构目标；属于新适配，须先证明配准与目标可靠，不能继承论文收益。

## 2. Text Gestalt

**Text Gestalt: Stroke-Aware Scene Text Image Super-resolution**。Jingye Chen、Haiyang Yu、Jianqi Ma、Bin Li、Xiangyang Xue，AAAI2022，DOI[10.1609/aaai.v36i1.19904](https://doi.org/10.1609/aaai.v36i1.19904)，[arXiv2112.08171](https://arxiv.org/abs/2112.08171)，[代码](https://github.com/FudanVI/FudanOCR/tree/main/text-gestalt)。仓库根许可证未确认，不能默认可复制公开。

规则将字符分解为笔画序列，预训练笔画识别器提取attention；源码stroke_focus_loss.py组合图像MSE与笔画注意力L1，可包含识别正确样本筛选。需要english_decomposition.txt与专门checkpoint。额外识别器用于训练监督，原SR网络仍保留在推理端。

可迁移的是训练期结构辅助思路，**不是将SGM/CTC注意力直接解释为笔画真值**。若改成Sobel边缘，只能称边缘监督适配。

## 3. GlyphTSR

**GlyphTSR: Text-Rich Scene Image Super-Resolution Beyond Glyph Priors**。Na Jiang、Yuxuan Qiu、Jiawei Zhang等，IEEE TIP35:9272–9284，2026，DOI[10.1109/TIP.2026.3725881](https://doi.org/10.1109/TIP.2026.3725881)。[关联benchmark](https://github.com/qyx596/tsisr-benchmark)。

已核对Crossref出版记录及作者摘要中的CAE、GRE、glyph guider、TIRL名称。**未取得全文，不写TIRL公式或未经核实的输入形状。** 仓库树0个Python文件；主要为1203组合成配对及160组真实捕获benchmark，README限制学术非商业用途。这不是官方训练实现，暂不进入代码迁移。

## 4. TATT

**A Text Attention Network for Spatial Deformation Robust Scene Text Image Super-resolution**。Jianqi Ma、Zhetong Liang、Lei Zhang，CVPR2022；[原文](https://openaccess.thecvf.com/content/CVPR2022/papers/Ma_A_Text_Attention_Network_for_Spatial_Deformation_Robust_Scene_Text_Image_CVPR_2022_paper.pdf)，[arXiv2203.09388](https://arxiv.org/abs/2203.09388)，[代码](https://github.com/mjq11302010044/TATT)。

将一维识别先验与二维视觉注意力结合，处理空间形变；训练还利用形变约束。源码interfaces/super_resolution.py混合很多历史架构，不能把任意分支都归到TATT。完整方案包含先验识别器与SR计算，不满足原Tiny部署约束；仅迁移训练期先验约束属于适配。与SGM及KD-LTR语义/位置机制部分重叠，不能换名算全新方向。

## 5. PEAN

**PEAN: A Diffusion-Based Prior-Enhanced Attention Network for Scene Text Image Super-Resolution**。Zuoyan Zhao、Hui Xue、Pengfei Fang、Shipeng Zhu，ACM MM2024，DOI[10.1145/3664647.3680974](https://doi.org/10.1145/3664647.3680974)，[arXiv2311.17955](https://arxiv.org/abs/2311.17955)，[代码](https://github.com/jdfxzzy/PEAN)。

冻结PARSeq提供HR/LR文本分布，TPEM学习先验修正，AMM建模局部/全局关系，FAM对齐，ARM提供辅助CTC。训练入口先用HR先验预训练，再联合训练扩散与SR；实际含图像/笔画损失、辅助CTC、扩散损失，不能缩写为“一个attention模块”。

额外网络、checkpoint和计算显著多于当前Tiny单前向。补充消融中将SFM直接加到其他框架未必提高识别，支持逐模块验证，不支持机械拼接。可参考辅助目标设计，不先搬扩散。

## 6. PRISM

**Prior Rectification and Uncertainty-Aware Structure Modeling for Diffusion-Based Text Image Super-Resolution**。Zihang Xu、Xiaoyang Liu、Zheng Chen、Yulun Zhang、Xiaokang Yang，2026预印本，[arXiv2605.13027](https://arxiv.org/abs/2605.13027)，[代码](https://github.com/faithxuz/PRISM)。未核实正式会议归属，不标为已接收。

FMPR以flow matching修正先验；SURE预测结构潜变量均值/方差，结合边缘监督和标准高斯KL。论文目标包含图像L1、LPIPS、结构L1、潜变量KL。这里“不确定性”是结构特征潜变量方差，不是已校准的教师正确概率。

models/sure.py中logvar截断[-8,4]，可见推理cue采用μ+随机σ/1000；不能忽略这个实际实现差异。仅模型与推理，未找到完整训练入口；文件内diffusers许可证不自动覆盖仓库所有部分。Stage2可借鉴概率结构头，但须重新验证权重不坍缩，不能声称复现PRISM收益。

## 7. StyleSRN

**StyleSRN: Scene Text Image Super-Resolution with Text Style Embedding**。Shengrong Yuan、Runmin Wang、Ke Hao、Xuqi Ma、Changxin Gao、Li Liu、Nong Sang，ICCV2025。[原文](https://openaccess.thecvf.com/content/ICCV2025/papers/Yuan_StyleSRN_Scene_Text_Image_Super-Resolution_with_Text_Style_Embedding_ICCV_2025_paper.pdf)，[代码](https://github.com/Yuanssr/StyleSRN)，Apache-2.0。

ResNet18风格编码，SEB/SCFB融合风格与内容。论文以CRNN多层特征Gram矩阵比较HR/SR：各层平方差按4C²H²W²归一化，并与图像、text-focus损失联合。论文500轮训练，不能直接把权重移植到30轮协议。

model/StyleSRN.py可读，但当前公开入口中未定位到完整训练Gram损失。Gram忽略精确位置，可能帮助字体统计，也可能丢失字符次序；作为独立候选，不能默认优于既有特征蒸馏。

## 8. LEMMA

**Towards Robust Scene Text Image Super-resolution via Explicit Location Enhancement**。Hang Guo、Tao Dai、Guanghao Meng、Shu-Tao Xia，IJCAI2023，DOI[10.24963/ijcai.2023/87](https://doi.org/10.24963/ijcai.2023/87)，[全文](https://www.ijcai.org/proceedings/2023/0087.pdf)，[代码](https://github.com/csguoh/LEMMA)，Apache-2.0。

attention识别器生成字符位置图，按有效长度聚合，位置模块以IN后的视觉特征乘位置权重，再经多模态注意力和自适应融合。Position_aware_module.py、lemma.py、text_focus_loss.py及训练入口提供可追踪实现。

位置图仍是模型估计，不是像素标注；与已尝试KD-LTR的视觉聚焦明显重叠。README说明整理代码并重训，不能将当前revision称为论文原始逐比特复现。结构监督若借鉴此图，必须报告定位噪声。

## 9. CCDPlus 与 CCD 的版本区别

**CCDPlus: Towards Accurate Character to Character Distillation for Text Recognition**。Tongkun Guan、Wei Shen、Xiaokang Yang，TPAMI2025，DOI[10.1109/TPAMI.2025.3533737](https://doi.org/10.1109/TPAMI.2025.3533737)。[关联代码](https://github.com/TongkunGuan/CCD)。

Plus出版元数据已核对，全文尚缺。仓库README实际标注ICCV2023 **Self-Supervised Character-to-Character Distillation for Text Recognition**。已读的是2023原文及Dino/loss/Dino_loss.py：teacher中心化/温度、停止梯度、跨视图字符交叉熵、分割监督等。其字符对应依赖自监督局部机制，不能等同GT强制CTC对齐。

不能据2023源码补写2025新增公式。许可证信息也需澄清：README含学术用途及BSD相关表述，不能只凭其中一段认定全部可商业复制。Stage4移植前补齐Plus原文、差异及权利范围。

## 10. DCTC

**Self-Distillation Regularized Connectionist Temporal Classification Loss for Text Recognition: A Simple yet Effective Approach**。Ziyin Zhang、Ning Lu、Minghui Liao等，AAAI2024，[arXiv2308.08806](https://arxiv.org/abs/2308.08806)，[代码](https://github.com/zzyhlyoko/DCTC)。未找到明确开源许可证。

参考dctc.py在detach复制的log概率上计算CTC梯度，以gradient/softmax的类别argmin选择对齐目标，然后对原logits计算带可选margin的CE，与CTC联合。默认α=.1、β=1、s=1、m=0；不需要外部教师或对CTC求二阶导数。

作者说明纯PyTorch为参考，原实现另有CUDA/Paddle；公开实验是CRNN中文文档，不是SVTRv2 TextZoom。发现self.black命名与非flatten分支self.blank引用不一致，默认flatten路径不能替其他路径背书。移植需隔离内部backward、处理FP32、有效T、重复字符及无效路径。保留官方0.1CTC+SGM权重语义，不能直接用它替换整个GTCLoss。

## 11. Blank-aware 的实际论文

**Analyzing the Importance of Blank for CTC-Based Knowledge Distillation**。Benedikt Hilmes、Nick Rossenbach、Ralf Schlüter，Interspeech2025，[arXiv2506.01503](https://arxiv.org/abs/2506.01503)，[实验入口](https://github.com/rwth-i6/returnn-experiments/tree/master/2025-ctc-blank-kd)。

用教师非blank argmax位置及其邻域选择蒸馏时间步。邻域仍包含blank边界，**不是删除blank类别，也不是全局blank logit减常数**。论文比较过滤/阈值/随机等策略，结论依赖ASR数据集，不能概括blank越少越好。

仓库README进一步链接i6_experiments中的finetune_hubert.py及distill_baselines.py；已保存实际入口版本。依赖Sisyphus/RETURNN与ASR工程，不是独立OCR loss包。同输入语音帧的经验不自动解决HR/LR字符尖峰错位；需先解决有效时间步与语义对应。

## 12. UnionST

**What’s Wrong with Synthetic Data for Scene Text Recognition? A Strong Synthetic Engine with Diverse Simulations and Self-Evolution**。Xingsong Ye、Yongkun Du、JiaXin Zhang、Chen Li、Jing Lyu、Zhineng Chen，CVPR2026，[arXiv2602.06450](https://arxiv.org/abs/2602.06450)，[代码](https://github.com/YesianRohn/UnionST)。README嵌入MIT声明；字体/素材权利另外核查。

基于SynthTIGER扩大语料、字体、布局、形变与外观模拟，并进行数据自演化。config.yaml明确支持coord_output、mask_output、glyph_coord_output、glyph_mask_output，适合作为结构标注来源。公开字体不等于论文全部113,788字体资源。

官方训练示例svtrv2_nrtr_unionst.yml使用NRTR，不能当当前Tiny CTC协议。合成字符mask较可控，但增加新图像及新分布，必须匹配数据曝光、采样和预算；只复制模糊噪声算数据增强适配，不算完整UnionST复现。

## 13. EfficientNetV2

**EfficientNetV2: Smaller Models and Faster Training**。Mingxing Tan、Quoc V. Le，ICML2021，[PMLR论文](https://proceedings.mlr.press/v139/tan21a.html)，[arXiv2104.00298](https://arxiv.org/abs/2104.00298)，[代码](https://github.com/google/automl/tree/master/efficientnetv2)。年份早于2022，但用户指定作为课程依据。

渐进训练联合调度图像尺寸、增强/正则强度。efficientnetv2/main.py实际调度size、RandAugment、mixup/cutmix；所审版本虽计算dropout列表，随后del dp_list且赋值被注释，不能把论文概述写成当前执行行为。

这是分类与TensorFlow实现。OCR缩小宽度可能造成CTC无合法路径，mixup标签也不能直接用于字符串监督；官方MSR保宽高比与渐进尺寸课程是不同机制。Stage5只考虑保持CTC可行性和增强曝光预算的适配。

## 复用与创新性结论

1. 直接使用作者模块属于实现复用；改接口属于工程适配；将新监督对象引入当前任务仍需查重和受控验证，不能按模块数量计算创新。
2. 最先验证的不是组合，而是HR结构目标是否可信、是否与LR训练坐标一致、是否改善识别。此处尚无实验收益。
3. 已有KD-LTR、DLRG、FD与可靠性加权覆盖部分“位置—字符—置信度”思想，后续必须说明实质差异。
4. 没有确认许可证、依赖权重授权和完整实现的条目，不直接复制进准备公开的项目。
5. 当前方案只支持Stage1资格检查建议；所有训练与后续阶段等待用户确认。
