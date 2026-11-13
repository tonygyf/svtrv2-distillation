# CTC蒸馏归因审计（2026-11-14）

入口报告：`reproduction/results/causal-audit-20261114/中文综合审计报告.md`。

本目录不接入正式训练入口，不创建优化器，不修改历史结果。`gradients.py`需要一张空闲GPU，仅计算现有Last检查点的梯度；其余计算使用CPU。未启动后续建议实验。

模块与输入：

| 模块 | 输入 | 输出 |
|---|---|---|
| `common.py` | 先前固定train1024清单 | 封存128张训练图和扫描范围的`protocol.json` |
| `pairs.py` | 正式config/events/completed、Last预测、先前源码哈希地图 | 157个配对、84组统计；缺预测明确排除 |
| `blank.py` | 原blank审计的27组Dev/ESTR缓存 | 贪心路径、重复折叠、gap代理、固定11点扫描及PDF |
| `gradients.py` | 15个现有Last、128张训练图、原教师 | 参数/层/输出梯度；BN恢复与SHA保护 |
| `summarize.py` | 前述已完成结果与历史真实梯度探针 | 分层梯度/折叠记账及统计 |
| `literature.py` | 只读Zotero快照及公开原论文 | 40项库内+8项库外审计，缺全文/未核实项明记 |
| `report.py` | 完成结果 | 中文报告、结论证据等级、核心CSV、图、完成记录 |
| `verify.py` | 结果/原缓存/检查点 | 数值恒等式、输入SHA、GPU释放与方法表schema核验 |

在项目容器、`/workspace`下按依赖顺序逐条执行：

```bash
python -m reproduction.analysis.causal_audit.pairs
python -m reproduction.analysis.causal_audit.blank
python -m reproduction.analysis.causal_audit.gradients
python -m reproduction.analysis.causal_audit.summarize
python -m reproduction.analysis.causal_audit.literature
python -m reproduction.analysis.causal_audit.report
python -m reproduction.analysis.causal_audit.verify
```

已有梯度job仅在源码SHA一致时复用。新做梯度诊断前需重新检查GPU空闲并使用项目互斥锁；训练最终状态与两次随机前向不等于完整优化轨迹。

Zotero通过用户已连接Windows设备的本地API只读获取，原始JSON/索引全文保留本机并忽略，不随Git提交。大体积`blank-topology.json`保留并记入artifact SHA清单，不提交Git；可从原缓存用`blank.py`重建，汇总CSV/PDF与代码提交。其余31条库条目未宣称完成逐篇方法审读。

完整95类概率和GT帧占用后验不在原缓存中；本轮没有编造字符熵、强制对齐或漏字的真实时间位置。所有区间属于探索性、未做选择偏差校正；Test与ESTR为已暴露评估。
