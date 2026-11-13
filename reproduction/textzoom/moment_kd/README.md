# 保留旧序列KD的CTC长度矩候选

本轮结果为负，不能当作已验证的改进方法。结果、统计区间与诊断见
`reproduction/results/textzoom/moment-kd/本轮结论.md`。

训练公式为 `KD = beta * (old_KD + gamma * moment_KD)`。
`old_KD`完整保留K4采样、采样转写长度归一化和E3-B置信度。
`moment_KD`是学生LR与冻结Base HR教师的CTC折叠输出长度期望之间的SmoothL1。
gamma仅按训练子集的初始梯度RMS匹配分项，beta匹配组合与旧KD的初始RMS；
三种子共享常数，不根据Dev或ESTR调参。

在原Docker `/workspace` 环境运行：

```bash
python -m reproduction.textzoom.moment_kd.run
```

入口先核验历史文件、GPU空闲与共享队列锁，再做原路径三步精确重放、
训练集校准和Dry Run。最多两张空闲GPU，正式seed42/43/44各30轮3900步。
保存Last/Best与逐样本预测；三个固定Last只补测一次已暴露的ESTR60。
已完成运行会保留并复用；正式训练源码与校准结果由协议SHA锁定。

```bash
python -m unittest reproduction.tests.test_moment_kd -v
python -m reproduction.textzoom.moment_kd.analyze
python -m reproduction.textzoom.moment_kd.diagnose
```

最后一项是事后只读后验诊断，有独立GPU空闲和队列锁检查，不训练或选模型。
当前候选未通过预设门槛，不自动派生新版本。
