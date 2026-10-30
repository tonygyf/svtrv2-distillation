# SVTRv2 OCR 蒸馏实验

固定 SVTRv2-Base 教师与 SVTRv2-Tiny 学生，比较无蒸馏、标准 KD、RLD、SKD、RLD+SKD。
保留官方两阶段 CTC → CTC+SGM 训练，用户创新部分尚未实现。

- [实验说明、环境和运行命令](reproduction/README.md)
- [已验证结果与完整训练状态](reproduction/results/STATUS.md)
- [论文来源、CTC 迁移规则及实验协议](reproduction/docs/protocol.md)
- [原版 OpenOCR README](README.OpenOCR.md)

官方权重六测试集验证：Tiny **94.7559%**，Base **96.5939%**（词准确率的六集算术平均）。
五组方法均已通过两阶段真实数据短跑、冻结教师及保存重载检查；短跑不是完整精度复现。
完整训练是否完成以 results/STATUS.md 和 full-suite-completed.json 为准。
