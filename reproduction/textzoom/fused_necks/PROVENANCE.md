# 保留SAFM后继续论文模块串联

停止扩展Stage2可靠性支线，已有结果保留；不改变历史源码或权重。

共同训练：原官方Tiny初始化、MSR、PARSeq、SGM、0.1CTC+SGM、AdamW/OneCycle、30轮3900步、种子42/43/44。主LR全程；辅助LR→MR→HR各10轮；监督各0.5。无KD、Test/ESTR。

部署：Tiny原backbone -> 原SAFM64残差Neck -> 原LSK空间选择残差Neck -> 原CTC；不加载遥感整网权重。原SAFM初始权重与前批逐参数相同，新模块零输出投影。完整Neck247046参数，比保留SAFM增加126790。对照只将LSK空间门在H/W取均值广播，参数完全相同。模块串联不等于原创算法，预期互补尚待实测。

代码直接复用已核对的visual_neck/model.py与visual_next/lsk.py。SAFM来源ICCV2023 sunny2109/SAFMN；LSK来源ICCV2023 / IJCV2024 zcablii/LSKNet commit4671650cb38830370d63df81078338c2a3b8eb58。LSK的CC-BY-NC-4.0归属与条款见../visual_next/PROVENANCE.md和LICENSE-LSKNet，不重新标为Apache。

结果以固定Last比较已有SAFM+Reverse；小幅改善/打平均保留，双指标取舍单列，不沿用0.3pp淘汰门槛。
