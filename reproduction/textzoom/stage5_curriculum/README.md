# Stage5：等配额的增强课程对照

目的：在HR边缘辅助与DCTC未通过后，独立检验增强**分配策略**，不组合失败模块。

三组同为官方Tiny、MSR、SGM、单LR前向；同一初始化、16522训练图、30轮3900更新、128逻辑batch、seed42/43/44。轻/中/强增强的配额在每个MSR桶×词长组内相同。前三种策略共享5轮随机预热。

- Random：每轮随机分配。
- Static：第5轮结束后冻结训练CTC难度排序。
- Dynamic：逐轮更新训练CTC难度排序；EMA系数0.7。容易样本用更强增强，困难样本保留更多输入信息。

增强是在原PARSeq和MSR后作固定的双线性降采样及加噪：(1,0)、(.85,.01)、(.65,.025)，不增加教师或推理参数。难度使用已有CTCLoss的逐图输出/标签长度，通过hook读取，不增加模型前向。难度受到增强影响，不宣称它是图像内在质量或已验证的learnability frontier。无合法CTC路径的zero_infinity零值按难例处理，避免误判为容易。

这是已知自步/模型感知增强思想的任务适配与机制对照；参考EfficientNetV2的渐进正则理念，但不是该分类框架原样复现，更不预先声称原创。

主比较固定Dynamic对Random，要求三种子CER均值降低至少0.3pp、3/3方向改善、词准均值不下降且删除不全增加。Static为机制对照。原B0仅作没有额外退化的上下文，不把相对B0的差值全算成课程作用。Dev837已暴露，不用Test/ESTR选择方法。

测试覆盖共享预热、分层配额、随机状态、退化确定性；三步warmup训练比较参数、BN与优化器状态完全相等。后台任务自动检查五轮warmup哈希、全30轮样本顺序及强度配额。

运行：Docker内`python -m reproduction.textzoom.stage5_curriculum.train --policy random --seed 42 --output reproduction/runs/textzoom-stage5/random-seed42`，其余policy为static/dynamic。宿主`python -m reproduction.textzoom.stage5_curriculum.run`启动最多两张空闲GPU的串行队列；先建立protocol.json源码锁。结果在本地`reproduction/results/textzoom/stage5`，历史权重/日志不覆盖。
