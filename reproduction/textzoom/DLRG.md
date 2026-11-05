# DLRG-KD v1：首次候选

保留 `train.py`、`reliability.py` 和所有 E1/E2/E3 结果；独立入口为 `train_dlrg.py`。
本候选针对 HR→LR 跨分辨率识别，不代表已验证暗光泛化或算法新颖性。

## 明确的实现

- 教师与学生均为同一官方 SVTRv2 Tiny 初始化；教师冻结，学生全参数训练。
- 监督 CTC 使用全部训练样本的真实标签，不受可靠性门控影响。
- 样本项直接复用 E3-B 的 K4、温度1 Monte Carlo CTC 转写交叉熵与序列置信度归一化。
- 字符转写来自教师的原始贪心输出。真实标签不参与字符对齐或可靠性估计。
- HR/LR 分别计算该转写的精确 CTC 前向后向后验；按字符出现次序对应，重复字符保留不同状态。两端时间长度可以不同。
- 将非 blank 字符状态后验沿时间归一化，分别加权聚合两端的95类 softmax 分布，得到每次字符出现的 qT / qS。
- 字符可靠性 r 为 qT 对教师转写该字符的概率。它是启发式评分，不是已校准的正确概率。
- 字符项先在每张图内以 r 归一化加权 KL(qT || qS)，再在图间以样本置信度归一化。
- 两端后验、教师输出、可靠性权重全部停止梯度；学生聚合概率保留梯度。
- 不对 blank 时间状态单独蒸馏，但聚合概率保留 blank 类。空转写或不可对齐只跳过字符项。

总损失 = 真实标签 CTC + warmup × (λs × 样本 KD + λc × 字符 KD)。
首轮 λs=λc=1；第一个130步线性预热。seed42，30轮3900步，batch128，lr1e-4，AdamW/余弦调度/bf16，梯度裁剪5。
Best 按开发集词准确率选择，主比较固定 Last CER；不推理测试集。

## 执行与验证

`python -m reproduction.textzoom.run_dlrg` 先获取实验串行锁，再执行三组真实模型三步短跑、字符损失独立梯度检查，然后训练和评估 Best/Last。
新结果位于 `reproduction/results/textzoom/dlrg`，权重位于 `reproduction/runs/textzoom-dlrg`。
`python -m reproduction.textzoom.report_dlrg` 导出 CSV、中文报告及逐图得失。

当前服务器使用 `svtrv2-cdi-recovery` 容器的 `CUDA_VISIBLE_DEVICES=0`，对应主机 GPU1；禁止扩大 GPU 可见范围。

测试：`python -m unittest reproduction.tests.test_dlrg reproduction.tests.test_textzoom -v`。
其中包含小型 CTC 路径精确枚举、重复字符、空目标、混合词长、不同时间轴、不可对齐与仅学生梯度检查。
关闭字符项的真实模型回归要求三步后所有参数与 E3-B 完全一致。

消融开关已准备：`--character-weight 0`、`--kd-weight 0`、`--uniform-character-weights`。本轮不自动运行消融矩阵。

SwanLab 原地址 `/charts` → 精简研究 → **DLRG 新算法验证**。
最终指标用柱状图，训练过程与逐轮验证用折线图；同 seed42 对照，不混入三种子均值或测试主表。
