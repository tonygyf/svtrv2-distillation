# KD-LTR 的 SVTRv2/CTC 适配

来源：Guo et al., ACM MM 2023, DOI 10.1145/3581783.3611777；[全文](https://arxiv.org/abs/2308.02770)，[作者代码](https://github.com/csguoh/KD-LTR)，固定提交 `2c2ddbb951a625e640dcc422a509347e02d955a7`。

本实验不是作者ABINet/MATRN/PARSeq架构的完整复现。复用其三种迁移对象，明确改写到原生SVTRv2 Tiny：

1. 视觉焦点：末层二维特征按通道消除空间均值/标准差，教师字符后验与原生RCTC高度attention合成soft mask，计算masked cosine。Base/Tiny通道数不同，新增训练期学生线性投影；保持原生MSR空间几何，形状不匹配报错。
2. 语义对比：GT约束的CTC前向后向后验分别对HR/LR建立字符出现次序，池化原生RCTC的分类前特征；共享BiLSTM/线性投影得到字符InfoNCE，温度0.1。教师特征冻结，训练期投影可更新。不同MSR桶按原管线拆分microbatch，因此负样本来自各形状微批，不是整个逻辑batch。
3. 软标签：相同字符出现次序池化全词表原始logits，移除blank类后用温度4；Top6、beam宽3、alpha0.2、原始最大路径概率门槛0.1修正教师分布，再做KL。不将CTC blank解释为原作者EOS，不做直接逐帧对齐；这一步为固定字符长度beam，非原EOS解码器。

CTC强制对齐仅使用训练标签，权重detach；无可行路径时保留原监督并记录KD有效比例。保留完整CTC+SGM监督。旧K4 MC转写loss不叠加。

论文Sec4.2的权重是CE4、visual2、semantic0.025、soft20；官方代码`DistillLoss.py`却为CE0.025、visual4、semantic2、soft20。本轮在查看新分数前选择论文权重，除以CE4得到新增项0.5/0.00625/5，不用Dev调参。原监督和Reverse辅助仍为0.5/0.5，非原论文训练协议。

固定Base HR教师→Tiny LR学生，种子42/43/44，30轮、3900步，与历史Reverse、Reverse+BaseK4、Reverse+TinyK4配对。Last主报告，按Dev词准选Best仅辅助；不按Test/ESTR选模型。推理只有原Tiny和LR，训练投影分别保存在checkpoint的adapter_state_dict，不混入state_dict。

```bash
python -m unittest reproduction.tests.test_kdltr -v
python -m reproduction.textzoom.kdltr.run
```

队列仅使用最多两张空闲GPU，完成后自动生成Dev对照及已暴露ESTR60的固定Last补测。结果为`reproduction/results/textzoom/kdltr/`，模型为`reproduction/runs/textzoom-kdltr/`。历史正式源码、日志、预测和权重不改动。
