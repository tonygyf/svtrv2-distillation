# 条件式转写知识迁移：一次完整开发

本轮seed42固定Last为67.622%/CER18.871%，未超过同种子Reverse的
69.056%/18.708%或原Base KD的68.100%/18.708%。本分支停止扩展，
保留代码与负结果，不自动追加种子或规则变体。

固定Reverse、Base HR教师、官方Tiny/MSR/SGM。只做一个seed42，30轮3900步，
原无KD和Base KD直接复用，不做网格搜索、额外种子或ESTR补测。

对原K4教师采样转写逐条比较到训练标签的token编辑距离；只有严格优于
学生当前贪心转写的目标才参与旧KD。筛选不回传梯度。保留原转写长度除法、
置信度、K4分母、批次权重分母、预热与全部样本的主辅CTC/SGM监督。
拒绝目标不重新归一化，因此此机制会降低有效KD强度。
日志`historical_kd_loss`是在当前学生状态上计算的未筛选KD观测值，
不是历史原KD实验的训练轨迹。

区别于旧实验：E3-A按教师贪心预测正确性筛整图；TAG按教师/学生CTC概率优势
加权；这里选择实际送入KD的候选转写，不引入长度矩或新学生结构。

```bash
python -m unittest reproduction.tests.test_conditional_kd -v
python -m reproduction.textzoom.conditional_kd.run
```

入口检查GPU空闲、项目队列锁和历史来源，最多使用一张空闲GPU。
前三个正式训练步内做真实梯度检查，不另开一轮Smoke训练。
结果与已有预测的长度/教师分组、逐字符删除归因保存于
`reproduction/results/textzoom/conditional-kd/中文开发报告.md`。

主比较是固定Last对同种子Reverse，CER改善至少0.3pp且词准不降才作为继续信号。
单种子与重复开发集不能支持稳定性、因果性或独立泛化声明。
