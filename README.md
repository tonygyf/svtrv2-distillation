# SVTRv2 OCR 蒸馏实验

当前研究跨图像质量知识迁移：教师接收 TextZoom HR，学生接收配对 LR，
比较原始 SVTRv2、LR 微调、普通序列蒸馏及 HR 微调教师指导 LR。
首轮采用相同官方 Tiny 初始化与学生训练预算，用户创新部分尚未实现。

- [TextZoom 数据、实验协议与运行命令](reproduction/textzoom/README.md)
- [TextZoom 首轮完整结果](reproduction/results/textzoom/首轮结果总结.md)
- [E3-A/B 三种子开发验证及逐样本一致性](reproduction/results/textzoom/e3-repeat/三种子开发验证结果.md)
- [教师置信度与字符纠错：冻结两级分析](reproduction/results/reliability-analysis/教师置信度与字符纠错分析.md)
- [SwanLab 内的自动柱状图、训练曲线与错误分析](http://100.88.81.10:5094/charts)

此前固定 Base 教师与 Tiny 学生的普通 KD、RLD、SKD、RLD+SKD 对照保留为历史实验：

- [实验说明、环境和运行命令](reproduction/README.md)
- [已验证结果与完整训练状态](reproduction/results/STATUS.md)
- [论文来源、CTC 迁移规则及实验协议](reproduction/docs/protocol.md)
- [原版 OpenOCR README](README.OpenOCR.md)

官方权重六测试集验证：Tiny **94.7559%**，Base **96.5939%**（词准确率的六集算术平均）。
历史五组正式两阶段训练和完整评估已经完成，汇总见 reproduction/results/STATUS.md。
TextZoom 首轮同时保留 Best/Last、HR/LR、通用 STR 保留测试和逐图预测。
