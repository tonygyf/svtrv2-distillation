# SAFM＋LSK之后的跨尺度细节融合

用户在2026-11-17要求继续已有结构探索，允许最多GPU1/2/3，保留GPU0。已有SAFM＋LSK＋Reverse三种子固定Last为68.897% / CER18.553%，相对SAFM＋Reverse词准打平、CER改善0.039pp。保留小幅收益，不称显著胜出。

本轮不再修改SAFM宽度、池化或LSK门。保留原二维Tiny编码器及SAFM→LSK，将stage0浅层[B,128,H/4,W/4]与保留Neck输出[B,256,H/8,W/4]融合，返回原深层尺寸；CTC时间轴和原SGM均不变。每次前向结束清理浅层引用。

复用visual_branches/model.py中已经审计的FrequencyNeck：freq为局部softmax低/高通滤波与有界偏移，plain为普通跨尺度融合。它是FreqFusion（Chen等，TPAMI2024，DOI10.1109/TPAMI.2024.3449959，arXiv2408.12879）启发的既有独立实现，不是作者完整方法或新提出的结构。原始适配边界见visual_branches/PROVENANCE.md。此前只在单LR上测试过，尚未与当前保留结构和Reverse联合验证。

每组种子42/43/44，各30轮3900次更新。官方Tiny重新初始化，Neck输出零初始化；不加载此前Last追加轮数。主路真实LR全程、辅路LR→MR→HR各10轮，监督各0.5；原MSR、SGM、增强、优化器、学习率、训练样本顺序、MR比例与旧串联实验一致。无KD、无新结构损失。固定Last，只在已暴露Dev837探索；Best仅作辅助保存，不运行Test/ESTR。

主要比较：freq对已有SAFM＋LSK＋Reverse；freq对plain；plain对已有保留结构。普通融合比动态融合少20772参数，不能将两者差值纯归因于频率机制；整体新增结构也不是与旧模型等FLOPs对照。完整报告所有种子和S/D/I，不因中途分数停止或追加组合。70%是探索目标，不是效果保证。
