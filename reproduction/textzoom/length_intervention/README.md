# 采样长度归一化受控干预

A=历史无KD Reverse，B=历史Reverse+Base KD，只新增C三个种子。
C移除每条随机采样转写NLL的长度除法，保留原置信度和课程，
用1024张训练图的初始共享参数梯度RMS比固定整体尺度。
本轮C不测ESTR或官方测试，不改历史源码、权重、日志与预测。

```bash
python -m reproduction.textzoom.length_intervention.run
python -m unittest reproduction.tests.test_length_intervention -v
```

入口包含原路径三步精确重放、校准、Dry Run、三种子队列及配对分析。
结果见 `reproduction/results/textzoom/length-intervention/中文干预报告.md`。
具体损失的AI编写来源证据见同目录 `损失来源核查.md` 和 `loss-provenance.json`。
KD实际分母是采样转写长度；贪心转写长度归一化另用于置信度。
