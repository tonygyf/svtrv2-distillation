# TAG-KD 相关工作定向初查

核查日期：2026-11-05。仅用于校正出处和识别邻近方向，不是完整系统综述，也未确认 TAG 具体公式具有新颖性。没有据此修改本轮冻结算法或训练参数。

|原始来源|核实内容|本轮关系与限制|
|---|---|---|
|[Kurata & Audhkhasi, Interspeech 2019](https://www.isca-archive.org/interspeech_2019/kurata19_interspeech.html)|Guiding CTC Posterior Spike Timings for Improved Posterior Fusion and Knowledge Distillation，确实讨论CTC峰值时序对蒸馏的困难，并引导峰值对齐。|语音任务证据；不直接证明本项目字符池化的失败原因。年份为2019。|
|[Takashima 作者论文列表](https://spl.ise.ritsumei.ac.jp/rtakashima/international_conferences.html)|可核实 An Investigation of a Knowledge Distillation Method for CTC Acoustic Models 的作者与题录；ICASSP2018目录也列出该文。|未在此次核查中获取该文原文，不能复述其具体算法或与TAG公式关系。|
|[Kim等，Interspeech 2024](https://www.isca-archive.org/interspeech_2024/kim24d_interspeech.html)|Guiding Frame-Level CTC Alignments Using Self-knowledge Distillation，针对教师学生帧级对齐分歧，采用共享编码层的自蒸馏。|与当前保留的序列转写KD不是同一种蒸馏目标。|
|[DCTC，AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/view/28575)|文本识别中的自蒸馏CTC，使用帧级正则与潜在对齐MAP估计。|证明STR/CTC蒸馏已有直接相关研究；没有在本轮实现或对照。|
|[CR-CTC，ICLR 2025，作者预印本](https://arxiv.org/abs/2410.05101)|通过不同增强视图间的CTC分布一致性进行正则化，作者分析了抑制尖峰的作用。|语音任务；不是本轮c×g真实标签优势门。|
|[Cloze Self-Distillation，2025作者预印本](https://arxiv.org/abs/2503.16184)|STR使用上下文感知软预测及伪标签缓解标签噪声。|需在正式文献综述中比较任务、教师目标及训练数据；此处未验证其TextZoom结果。|
|[Teacher–student complementary sample contrastive distillation，Neural Networks 2024](https://www.sciencedirect.com/science/article/pii/S0893608023006597)|出版方可检索摘要/方法描述包含根据教师与学生对真实类别预测动态刻画样本难度的思路。|与优势驱动动机邻近；当前全文访问403，未核实是否存在相同概率比门控公式。|
|[Student-Centered Distillation，TPAMI 2024](https://ieeexplore.ieee.org/document/10400954/)|出版方摘要描述按学生需求调整知识传递。|仅核实邻近方向与题录，未获得全文进行公式比对。|
|[HMAKD，CAICE 2026出版方页面](https://doi.org/10.1145/3804601.3804701)|STR中使用多教师、扰动一致性与置信度等筛选离线伪标签。|方法设定不同，不能只因名称相近认定与TAG相同或不同；需全文和代码对照。|

因此不能把“学生感知”“教师优势”“样本重加权”单独作为已确认的新颖点。正式投稿前仍需补齐2023—2026文献、公式与代码的逐项查重、TextZoom/STISR公平对照和独立测试；本次不扩展训练矩阵。
