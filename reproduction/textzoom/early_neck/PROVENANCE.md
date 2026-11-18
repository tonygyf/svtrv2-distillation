# 单卡：早层介入与等参数普通卷积

用户2026-11-17另授权一张卡探索改进，使用空闲GPU0，既有GPU1/2/3跨尺度队列继续。本轮仅两次seed42：早层SAFM、早层普通卷积，各30轮3900步，不追加种子或自动搜索。

共同保留Tiny官方权重初始化、末端SAFM→LSK和Reverse。新增残差适配器接在encoder.stages[0]输出，形状[B,128,H/4,W/4]，位于stage1进一步高度压缩和全局混合之前。与此前所有末端Neck及当前浅层→末端融合不同，本轮直接改变后续编码器收到的表征。骨干源码不改，但实际推理图增加了内部适配器，不能称推理架构完全不变。

复用visual_neck/model.py的VisualNeck，128→64→128通道，零初始化输出；SAFM与plain参数相等。末端SAFM/LSK权重初始化与原串联实验一致，不额外加载已训练Last。MSR、SGM、主辅各0.5、训练样本与顺序、MR比例、优化器与预算不变。无KD和新监督。固定Last，Best仅保存；只用已暴露Dev837探索，不使用Test/ESTR。

比较早层SAFM对早层plain，以及二者对已完成的SAFM＋LSK＋Reverse seed42。一次探索不能宣称稳定增长；两组均有额外参数及计算，相对旧结构不能隔离纯位置效应。没有预先认定能达到70%。

SAFM仍为ICCV2023作者机制适配，原来源和许可证见visual_neck/THIRD_PARTY.md。新接入位置属于本项目工程探索，不宣称原创SAFM。源码数值复核结果另见diagnostics/safm-core-20261117/result.json。
