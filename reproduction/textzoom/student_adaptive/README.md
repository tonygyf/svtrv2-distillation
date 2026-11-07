# 学生状态自适应候选

独立入口，复用 `aligned.components` 的官方 MSR、SGM、GTCLoss、优化器和数据处理，不修改已完成的18次 aligned 对照。部署仍为原版 Tiny，不附加恢复网络或推理分支。

仅使用训练标签，按每批教师正确而学生错误的比例 A，以及学生正确而教师错误的比例 B，维护 decay=0.95 的 EMA。下一批采用 `factor=0.5+0.5*A/(A+B)`；无证据时为1。因子只降低原渐进调度的强度，范围[0.5,1]。保留 E3-B 样本置信度和共享参数梯度限幅，SGM 专属参数仍只接受监督梯度。`--projection` 独立开启冲突投影，并使用不同实验名。

记录因子、两类样本占比、名义及有效KD系数、损失与梯度范数；checkpoint保存控制器状态供恢复。控制器不使用开发/测试反馈。教师冻结，学生全参数更新。

训练入口（必须显式限制到已获授权的主机GPU1）：
```bash
CUDA_VISIBLE_DEVICES=GPU-b7840eb5-b19b-62cc-0ddd-b09bd56c4309 python -m reproduction.textzoom.student_adaptive.train --policy student --teacher tiny --seed 42 --output reproduction/runs/textzoom-student/tiny-seed42
```

增加 `--smoke-steps 3 --active-smoke` 可直接检查KD生效阶段；它跳过正式调度时点，仅供诊断，不计入正式实验。默认关闭投影。不得把冒烟的开发集数字作为方法效果。

这个候选改变训练机制而不改变推理结构，尚未证明有效。正确性分组不是迁移收益的因果证据；由于累计KD强度会降低，后续必须设置等累计强度对照，不能把少蒸馏的收益直接归因于自适应。
