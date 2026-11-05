# SVTRv2 跨图像质量知识蒸馏研究方案

研究计划初稿 · 2026年11月5日

## 一、研究目标

暂定题目：基于质量感知知识蒸馏的鲁棒场景文字识别方法

英文：Quality-Aware Cross-Resolution Knowledge Distillation for Robust Scene Text Recognition

本研究以已经复现成功的 SVTRv2 为基础，利用 TextZoom 提供的高分辨率（HR）与低分辨率（LR）配对文字图像，研究跨图像质量知识蒸馏方法。

核心目标是在不增加模型推理复杂度的前提下，提高 SVTRv2 对低分辨率、模糊等退化文字的识别能力，同时尽可能保持其原有的通用场景文字识别性能。

具体研究目标：

1. 低质量识别增强：使蒸馏后的 SVTRv2 在 TextZoom Easy、Medium、Hard 测试集上优于原始模型和普通 LR 微调模型。
2. 跨数据集泛化：在未参与训练的低质量场景文字数据上验证提升，而非仅针对 TextZoom 过拟合。
3. 通用识别能力保持：在 IC13、IC15、SVTP、Union14M 等标准测试集上尽可能避免性能退化。
4. 推理效率保持：训练后只保留 Student，不需要 Teacher 或图像超分辨率模块。

以上是预期目标，不是已经取得的结果。

## 二、总体技术路线

现有 SVTRv2 预训练权重

同一权重初始化 Teacher 和 Student

Teacher 分支

[Closeup shot of white sign "KIOSK"](https://images.openai.com/static-rsc-4/PCs3GM9__ydtXyNNmacdcKVfUNGl6SNnDTn0YI0Kcbbp4ZTkLqMcKMQkuFs-dmvEGfYyBIFyiam9_8fw35Bc3hZW98WswwZLB9rxPXZrjSGLv9-KxCekcvzaV8u1wxdHiVPma9ls1cVyHtByBe1aBuLZIwV1cr3t3ZronFdZlOPKh0UYhg83yjOhJUU4fWwn?purpose=inline)

TextZoom HR 图像

SVTRv2 Teacher

冻结权重

输出特征、CTC 概率

Student 分支

[Market computer pc](https://images.openai.com/static-rsc-4/RbsBTgZHZO7FmVHbg_uLe6l0JxOD3CIZz6dOdmcJPEU-9Az1EErJ2gNo8EY8wEl8-6_A37DrsRFuZ4CgudHyqp9UKADJxzVEb26jD6J4vjcmTHYKBE9WaAV01SDReOoa1G5rQ-AyAAC2gNlUbU2kJead0UimoqlhtQ9MIB15vq4zuFDYWyr-ZrqYnuJbUVn-?purpose=inline)

TextZoom LR 图像

SVTRv2 Student

参与梯度更新

输出特征、CTC 概率

质量感知 + CTC 对齐蒸馏

结合真实文字标签监督

增强后的 SVTRv2 Student

推理仅输入原始 LR 图像

图像仅作机制示意，实际训练必须使用同一文字实例的 HR/LR 配对。

## 三、实验方法与主要算法

### 3.1 基础跨质量知识蒸馏

采用离线教师–学生蒸馏（Offline Knowledge Distillation）。

Teacher 与 Student 均采用 SVTRv2 识别网络。教师输入 HR 图像，学生输入对应 LR 图像，教师参数冻结，仅更新学生参数。

学生同时学习真实文字标签和教师输出的软知识。

基础损失函数：

\\[ \mathcal L\_{\mathrm{base}} =\mathcal L\_{\mathrm{CTC}} +\lambda\_{\mathrm{KD}}\mathcal L\_{\mathrm{KD}} \\]

其中，\\(\mathcal L\_{\mathrm{CTC}}\\) 为真实标签监督，\\(\mathcal L\_{\mathrm{KD}}\\) 为教师–学生知识蒸馏损失。

由于 SVTRv2 的 CTC 分支可能存在 HR/LR 时间步不一致及对齐差异，不能直接对未经对齐的输出计算逐帧 KL 散度。需要使用 CTC 序列级蒸馏，或经过明确时间对齐的帧级蒸馏。

### 3.2 CTC 对齐感知知识蒸馏

针对 HR/LR 特征序列长度、字符位置及 CTC blank 分布可能不同的问题，设计对齐感知蒸馏机制。

基本思路：

1. 提取教师和学生的 CTC 输出。
2. 根据真实标签或教师预测构建字符级对齐关系。
3. 对对应字符的概率分布或特征进行蒸馏。
4. 对 blank 区域和不可靠对齐区域采用单独处理策略。

这一模块的目标是减少直接逐帧蒸馏带来的错误监督。

初步可以使用 CTC 前向–后向算法估计标签位置后验，或者采用字符区间聚合方法实现对齐。具体选择需要通过实验验证。

### 3.3 质量感知加权蒸馏

针对 HR 图像也可能存在模糊、噪声及教师预测错误的问题，引入质量感知权重。

基本思想是根据教师预测可靠性及图像质量，动态调整蒸馏强度。

\\[ \mathcal L\_{\mathrm{QKD}} = \frac{\sum_i w_i\mathcal L\_{\mathrm{KD}}^{(i)}} {\sum_i w_i+\epsilon} \\]

其中 \\(w_i\\) 表示第 \\(i\\) 个样本的蒸馏可靠性权重。

计划依次验证三种权重策略：

- 教师正确性门控：预测正确时允许蒸馏，预测错误时降低或取消蒸馏。
- 教师置信度加权：根据 CTC 序列置信度调整蒸馏强度。
- 图像质量与预测可靠性联合加权：结合图像质量指标与教师预测可靠性。

注意，教师置信度不等于预测正确率，图像清晰度也不等于 OCR 可靠性。权重设计需要通过独立消融实验验证。

### 3.4 多层特征蒸馏（扩展实验）

如果前述方法有效，进一步研究 SVTRv2 中间特征蒸馏。

考虑两个层次：

- 视觉层：传递 HR 中更稳定的笔画、局部结构特征。
- 识别层：传递字符级语义及 CTC 输出知识。

由于 HR/LR 的空间特征不一定严格对齐，特征蒸馏需要使用投影、池化或对齐模块，避免直接强制对应位置的特征相同。

该部分作为扩展研究，不列为第一阶段的必要实现。

## 四、训练计划

预计 4 周完成首轮完整研究验证，时间为计划而非已测算的训练耗时。

第 1 周

数据准备与原始模型评测

下载 TextZoom，验证 HR/LR 配对和转写标签；加载已复现的 SVTRv2 权重；分别测试 HR、LR 识别准确率，统计教师可提供的有效监督信息。

产出：原始模型基线、配对数据加载器、错误样本分析。

第 2 周

教师适配与普通蒸馏

如原始教师在 HR 上表现不足，则利用 TextZoom 训练集 HR 微调教师并冻结。训练 LR 有监督基线，以及 HR→LR 普通知识蒸馏模型。

产出：E0、E1、E2 三组可比较结果。

第 3 周

算法改进与消融实验

加入 CTC 对齐感知蒸馏、教师可靠性加权，并比较不同权重策略及损失系数。

产出：改进模型、消融结果、初步创新点有效性判断。

第 4 周

泛化评测与结果分析

在 TextZoom、标准 STR 基准及独立退化测试集上评估，分析不同退化程度、字符长度及教师可靠性对蒸馏效果的影响。

产出：完整实验主表、泛化结果、错误案例及论文可行性结论。

## 五、实验分组与消融设计

| 编号 | 模型训练方案           | 验证目的     |
| -- | ---------------- | -------- |
| E0 | 原始 SVTRv2        | 原始识别能力   |
| E1 | SVTRv2 + LR 微调   | 排除额外训练收益 |
| E2 | E1 + 普通 HR→LR KD | 验证跨质量蒸馏  |
| E3 | E2 + CTC 对齐感知    | 验证对齐算法   |
| E4 | E3 + 教师正确性门控     | 验证错误知识过滤 |
| E5 | E3 + 质量感知权重      | 验证质量感知策略 |
| E6 | E5 + 多层特征蒸馏      | 验证扩展方法   |

E1～E6 应采用相同学生初始化、训练数据、优化器和尽可能相同的训练预算。需要固定教师模型，避免教师能力变化影响消融结论。

## 六、评价指标与预期结果

主要指标为 Word Accuracy（词级完全匹配准确率），辅助指标为 CER（字符错误率）。

| 评测数据               | 核心指标             | 研究目的   |
| ------------------ | ---------------- | ------ |
| TextZoom Easy      | Accuracy ↑、CER ↓ | 轻度低分辨率 |
| TextZoom Medium    | Accuracy ↑、CER ↓ | 中度低分辨率 |
| TextZoom Hard      | Accuracy ↑、CER ↓ | 严重低分辨率 |
| IC13 / IC15 / SVTP | Accuracy ↑或保持    | 通用识别能力 |
| Union14M 测试集       | Accuracy ↑或保持    | 复杂场景泛化 |
| 独立退化测试集            | Accuracy ↑、CER ↓ | 跨域鲁棒性  |

预期研究结果是：蒸馏模型不仅优于原始 SVTRv2，还应在 TextZoom 上优于相同训练预算下的 LR 微调模型。

是否能超过原始模型在所有数据集上的性能，必须由实验决定，不能预先保证。

尤其需要区分“低分辨率识别提升”和“通用 OCR 全面提升”。前者是第一阶段主要目标，后者需要混合数据训练或防遗忘策略进一步验证。

## 七、主要创新点定位

拟研究三个创新方向：

创新点一：跨分辨率 CTC 对齐感知蒸馏。 针对高低分辨率文字在特征序列及字符对齐上的差异，研究适用于 SVTRv2 的知识迁移机制。

创新点二：教师可靠性与图像质量联合感知。 避免直接蒸馏教师在模糊或退化图像上的错误预测，提升知识传递的可靠性。

创新点三：兼顾低质量增强与通用识别的蒸馏训练策略。 研究在增强低分辨率识别能力时如何减少对正常场景文字的性能损失。

这些是待验证的创新假设，并非已经证明的新颖贡献。正式论文需要进一步与现有 OCR 蒸馏、文本超分辨率和鲁棒识别方法进行文献对比。

## 八、最终研究成果

如果实验成功，预期交付：

- 一个增强低分辨率文字识别能力的 SVTRv2 模型。
- 一套可复现的 TextZoom HR→LR 蒸馏训练框架。
- CTC 对齐感知及质量感知加权蒸馏模块。
- 包含普通微调、传统蒸馏、改进蒸馏的完整消融实验。
- 跨数据集泛化评测、错误案例分析及论文初稿所需的实验结果。

当前最重要的决策是先完成 E0～E2。 只有确认 HR 教师具有明显信息优势，并且普通蒸馏能够带来超出 LR 微调的收益，才值得继续投入 E3～E6。

这一方案属于以 SVTRv2 为识别基础、以 TextZoom 为配对数据、以跨质量知识蒸馏为主要研究内容的独立 STR 项目，不依赖原来的 See 检测模块。