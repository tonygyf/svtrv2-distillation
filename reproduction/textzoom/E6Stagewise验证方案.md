# E6：固定HR教师、保持原E3-B损失的Stage-wise检查

用户在C矩阵结束后要求核对Stage-wise，并提出先做seed42、30轮的最简单对照。因此只新增一次正式训练，不扩大到多种子或重跑基线。

- 教师：原始官方SVTRv2 Tiny，固定HR输入，全程eval、冻结、无梯度，构造后恢复Student随机流。
- 学生：同一官方Tiny初始化，全参数训练。
- 输入：前10轮HR，中10轮MR，后10轮真实LR；三段1300/1300/1300步，总3900步。开发验证始终输入真实LR。
- MR：从现有1024张训练图的冻结Teacher预检中，选择平均GT CTC最接近HR/LR难度中点的6×24（再上采样回32×128）。Teacher CTC为0.807865，难度中点0.840728；不查询开发结果选择尺寸。
- 损失：完全沿用E3-B的真实标签CTC＋置信度加权K4 Monte Carlo CTC转写交叉熵，归一化与权重函数不变；首130步KD预热。不是逐帧KL，不加字符级后验损失。
- 优化：AdamW1e-4、wd0.05、cosine3900、BF16、clip5；不重置优化器或学习率。本轮没有同时测试学习率重启或追加LR微调预算。

历史train.py不修改，独立trainer仅添加输入课程。关闭课程后三步真实Tiny训练的参数与优化器精确匹配已有原E3-B三步检查点；阶段边界及恒定图像测试通过后才进入正式训练。源码哈希、Teacher冻结、174个参数张量3900步、Best/Last开发成绩均核对。

主比较是同seed42的固定Last CER；Best按开发词准最早严格最大值，末五轮仅补充。即使单种子分数更高或更低，也不声明方法整体优劣。没有新增测试集推理。

这与前一轮C三组不同：C用Q1/Q2/LR课程及无权重E2序列KD；E6用HR/MR/LR及原E3-B置信度加权，Teacher不接力。不能把两者混为一次实验，也不能将差异单独归因于权重或课程的其中一个因素。

结果：reproduction/results/textzoom/stagewise-e3b；权重、配置和事件：reproduction/runs/textzoom-stagewise-e3b。容器内运行python -m reproduction.textzoom.run_stagewise_e3b。当前看板只保留当前研究与归档两个入口，E6单种子和C五种子分表。
