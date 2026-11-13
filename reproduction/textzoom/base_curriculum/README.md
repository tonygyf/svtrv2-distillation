# Base→Tiny 课程蒸馏

固定反向课程、HMH、S1，各增加同一种冻结官方 Base HR 教师置信度 KD；反向课程另增加 Tiny HR 教师对照。
四种设置各 seed42/43/44，共12次；最多两个空闲 GPU。30 Epoch、3900 Step。主LR与辅助监督各0.5；使用原MSR、SGM、MR与官方优化器规则。

主比较：`KD-Reverse-Base` 对历史 `Order-Reverse`。固定Last30，Best仅辅助。开发门槛：CER平均改善≥0.3pp，至少2/3种子改善，词准均值不下降；另报配对区间。

入口：`python -u -m reproduction.textzoom.base_curriculum.run`。
输出：`reproduction/results/textzoom/base-curriculum/`；权重：`reproduction/runs/textzoom-base-curriculum/`。

先执行单测及数值轨迹对照：关闭KD的新反向入口与旧入口完全一致；Tiny/正向KD保持旧S2轨迹；Base三个质量阶段均验证教师冻结和KD到编码器梯度。
历史源码与正式实验文件哈希锁定，不改已有日志、检查点或数据划分。
