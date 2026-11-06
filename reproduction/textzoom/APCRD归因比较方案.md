# APCRD：统一入口三种子归因比较

本轮固定42、43、44三个种子，不再按seed42成绩筛选是否追加。五策略共15次完整训练，仅GPU1串行，每次30轮3900步。主指标是固定Last开发CER，词准确率辅助；Best按开发词准确率选择，单独保留。不推理测试集。

|策略|调度|冲突投影|KD范数上限|
|---|---|---|---|
|APCRD-E1|仅CTC|无|无|
|APCRD-E3B|原E3-B首轮预热|无|无|
|APCRD-Schedule|5/10/10/5|无|无|
|APCRD-Cap|5/10/10/5|无|CTC范数×1|
|APCRD-Full|5/10/10/5|只修正KD|CTC范数×1|

Teacher冻结原始Tiny、输入HR；Student原始Tiny初始化，全程真实LR、全参数训练。原E3-B置信度权重、K4 Monte-Carlo CTC序列KD不改。AdamW1e-4、wd.05、全程cosine3900步、BF16、clip5。阶段切换不重置优化器。

新文件 `train_attribution.py` 保留独立副本以保护上一轮冻结的 `train_transfer.py` 与APCRD-v1结果。零系数阶段明确使用 `supervised.backward()`；有效KD阶段保留对应控制器。记录30轮样本顺序哈希、CUDA随机数状态哈希和初始化，汇总前逐种子核对。同种子不意味着浮点过程自动逐比特一致，因此另外报告完整预热检查点和日志比较。

本机CUDA CTC反向在严格确定性模式下报错；小张量20次重复未观察到梯度差异。前者说明严格确定性支持缺失，不能由此认定它就是历史step540分叉的原因。诊断原始结果见 `cuda-ctc-reproducibility.json`。

预设主对照：Schedule对E3-B、Cap对Schedule、Full对Cap、Full对Schedule、Full对E1、Full对E3-B。使用同种子的837张开发图配对计算编辑数和整词得失；区间同时重采样种子和图像，避免将3×837当作2511张独立图。三个种子和多个探索对照不足以证明独立泛化或严格显著性。

逐样本分析分别报告新增正确、丢失正确、双方仍错误时的编辑数变化；按对照学生原始错误数和词长分层，记录替换/删除/插入及混淆变化。新增正确更多不必然意味着总编辑数更少，结果以真实预测核对，不预设APCRD一定胜出。

容器 `/workspace` 内，`CUDA_VISIBLE_DEVICES=0` 对应本机GPU1：

```bash
python -m reproduction.textzoom.run_attribution
```

队列支持每轮检查点恢复、完成结果复用及协议/源码/数据哈希检查。输出 `../results/textzoom/apcrd-attribution/`。当前看板仍是 http://100.88.81.10:5094/charts ，原APCRD单种子和C/E6均保存在归档。
