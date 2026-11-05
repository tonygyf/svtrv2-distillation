# E3 最小开发验证

仅两组 seed42、30轮实验：E3-A 正确性门控、E3-B 序列置信度加权。E1/E2 复用现有 seed42，不在新 E3 上运行测试集。主结果为固定预算 Last，Best 只按开发集词准确率选择。

已完成结果见 [本轮报告](../results/textzoom/e3/E3最小验证结果.md)。SwanLab `http://100.88.81.10:5094/charts` → **E3 开发验证** 显示本轮曲线、结果、门控诊断与来源核查，支持 CSV/JSON 下载。

容器 `svtrv2-cdi-recovery` 中的逻辑 GPU 0 对应宿主 GPU 1。复核/恢复命令：

```bash
docker exec -e CUDA_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 svtrv2-cdi-recovery python -m reproduction.textzoom.e3_pilot
docker exec -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=4 svtrv2-cdi-recovery python -m reproduction.textzoom.summarize_e3
```

完成的模型和评估直接复用；协议内容变化会拒绝继续覆盖。权重、优化器和随机状态在 `reproduction/runs/textzoom-e3/`，训练前 HR 教师与初始 LR 学生参考在其 `diagnostics/`。原始事件保留实际每轮门控统计，所有监督 CTC 样本均保留。

`locked-pilot.json` 在训练开始前写入数据、权重和实现 SHA256。`pilot-audit.json` 检查配置、模型更新、冻结教师、优化器计数、Best 选模和独立开发集重算。训练代码默认 `weight-mode=none` 保留既有 E1/E2 行为；新增单元测试覆盖 CTC 概率、空转写、全零门控、常量权重尺度不变及原损失逐图归约一致性。

全量预训练/ TextZoom 精确图像核查已经完成，见 [来源核查报告](../results/textzoom/e3/来源重叠核查.md)。仅在数据或审计需求发生变化时，再用无 GPU 的 `python -m reproduction.textzoom.audit_pretraining_overlap` 重新扫描。此检查不等于场景级近重复排除或独立外部泛化已完成。

两个方法均出现开发信号，但没有验证种子稳定性、统计显著性、强度匹配因果解释或独立泛化。本脚本不自动开展正式多种子、E4/E5/E6。


## E3-A / B 三种子复核

当前复核固定为 seed42/43/44，只补 A/B 的 seed43/44 四个训练，复用已有 E1/E2 和 seed42。规则、超参数、训练实现 SHA256 与单种子探索相同；不使用新 E3 的测试成绩，不启动 C 或 E4/E5。原 seed42 探索页面保留，主入口切到“三种子复核”。

```bash
docker exec -e CUDA_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=8 svtrv2-cdi-recovery python -m reproduction.textzoom.e3_repeat
docker exec -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=4 svtrv2-cdi-recovery python -m reproduction.textzoom.summarize_e3_repeat
```

重复结果在 `reproduction/results/textzoom/e3-repeat/`，新增权重与完整事件在 `reproduction/runs/textzoom-e3-repeat/`。报告包括 Best/Last/末五轮、样本标准差、逐种子配对差值、逐图跨种子纠错与字符编辑数变化。历史 E1/E2 没有逐轮 CER，其末五轮 CER 保持缺失，不重新训练或虚构数据。三次仍是同一批开发图，不作三个独立数据集或显著性证明。


## 不训练的两级可靠性与字符纠错分析

按 grill-me 确定的方案：先验证教师对错区分，再分别分析 E2−E1 与 E3-B−E2 的迁移关联，E3-A−E2 作参考。按对照错误程度和词长分层，以字符错误减少为主，词级纠错/新增错误为辅，要求三个种子同向与按图配对区间支持；不改阈值或权重。

结果见 [教师置信度与字符纠错分析](../results/reliability-analysis/教师置信度与字符纠错分析.md)。以下命令仅访问已有缓存/预测，不加载模型或执行新推理：

```bash
docker exec -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=4 svtrv2-cdi-recovery python -m reproduction.textzoom.analyze_reliability
docker exec -e CUDA_VISIBLE_DEVICES= svtrv2-cdi-recovery python -m reproduction.textzoom.report_reliability
```

本轮统计已经完成，不需要重复运行。前者会核对冻结协议与源码/输入哈希，重新执行固定的 5000 次 BCa 重采样；后者只生成报告和派生导出，不重算统计。独立测试、场景级近重复和因果机制仍未验证。
