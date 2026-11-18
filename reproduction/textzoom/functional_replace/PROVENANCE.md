# 独立研究分支：单点功能替换

用户2026-11-18要求将拆功能独立到新页面，并逐个替换；打平或小幅改善允许继续，不沿用旧0.3pp淘汰线。分支research/functional-replacement。

首候选只替换base.encoder.stages[0].blocks[0].mlp。来自Dai Shi，TransNeXt: Robust Foveal Visual Perception for Vision Transformers，CVPR2024，arXiv2311.17132；官方DaiShiResearch/TransNeXt，commit c8a99743b60ac94ac8d2bf66ffe164a440dcfe21。抽取classification/transnext.py中的DWConv和ConvolutionalGLU，保留Apache-2.0许可证。未导入作者整网和AggregatedAttention，未使用其分类权重，不宣称完整TransNeXt复现或原创ConvGLU。

官方ConvGLU的内部宽度为int(2*原FFN隐藏宽度/3)，本次64→170门控→64，34,744参数；原FFN为33,088参数，增加1,656（该FFN约5%），不是严格等参数。额外3×3 DWConv需要真正的H/W；由原ConvBlock输入捕获，每次调用后清理，不使用sqrt(N)，不改变CTC时间步。

保持原单LR官方对齐训练：16522训练图、Dev837、30轮3900步、官方MSR/PARSeq/SGM/CTC/AdamW与OneCycleLR，同seed42、原始标签与采样规则。无SAFM、LSK、Reverse、KD；它们仍在另一主线历史中。本次是单点替换而非追加Neck。

三项对照：已完成的原FFN预训练基线seed42直接复用（67.742% / CER19.242%）；reset为原FFN按原Tiny初始化规则重新初始化；convglu为替代FFN按TransNeXt线性/深度卷积规则初始化。其余权重完全保留。两组新的训练构成同一候选的冷启动控制，不同时测试其他候选。新FFN不是初始恒等函数，不宣称和原识别器起始logits相同。

探索门槛预先固定：固定Last的词准不低于原同seed基线，且CER不高于原基线，打平即允许保留。与reset的差值单独报告：只超过reset而未达到原基线，不算超过原模型；单seed通过只表示可继续，不代表稳定或显著提升。若两指标一升一降，标为权衡，不能隐瞒。完整保存Last/Best及预测，Best只按Dev词准辅助保存；不运行Test/ESTR。

本轮只运行reset/convglu各一次seed42，不因中途结果增加候选或调参。先收齐结果，才决定当前候选补种子或换下一个功能模块。无其他已预先承诺的替换训练。
