# DropPath 与重复 LR 前向

本目录执行预先登记的五种子 2×2：单 LR / 双 LR × 默认 DropPath / 关闭 DropPath。
默认42、43、44复用已有权重；默认123、2024和关闭组五种子共新增14次。
每次30轮3900步、固定Last、最多两张空闲GPU，不测试TextZoom Test或ESTR。

`train.py`是独立薄封装：复用原 `aligned.train` 和 `domain_transfer.train`，
关闭时仅将实例化模型的 DropPath 概率置零，不修改历史代码、输入顺序或权重。

```bash
python -m reproduction.textzoom.drop_path.diagnose
python -m reproduction.textzoom.drop_path.run
```

三步预检：相同seed/数据、原始BF16、AdamW，关闭DropPath后单LR和双LR
的可训练参数与梯度最大差为0；双LR的BN运行统计仍不同。
这两层BN位于DropPath之前，默认momentum为0.1；同一组输入连续更新两次，
对该组批次统计的有效权重为 `1-(1-0.1)^2=0.19`，单次是0.1。
五种子主指标使用列内同种子差值，不把不同DropPath列的绝对分数直接作因果对比。
由于BN也随前向次数变化，该2×2即使符合预设模式，仍不能单独证明全部收益来自DropPath。

仅当固定门槛通过，自动运行额外三个同图一致性种子。其权重只在E1 seed42 Last
及一个训练批次上校准：使对称逐帧KL初始值为原训练中**加权CTC项**的10%，
同一常数用于所有种子。双分支原CTC+SGM监督保持0.5/0.5，blank参与KL。
运行门槛不通过时不启动校准或一致性训练。

R-Drop 的双随机前向对称KL已由 [NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/5a66b9200f29ac3fa0ae244cc2a51b39-Abstract.html) 提出；
CTC文字识别也有相关的[自蒸馏工作](https://ojs.aaai.org/index.php/AAAI/article/view/28575)。
本实验是条件性机制对照，不声称原创或等同上述工作。
