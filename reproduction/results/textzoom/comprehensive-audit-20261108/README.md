# 2026-11-08 跨质量训练综合审计

入口：[中文综合审计报告](中文综合审计报告.md)。本轮仅分析已有文件，未训练、未新推理、未用测试集继续选择模型。

- `audit-curves.pdf/png`：各方法真实LR主CTC与开发CER曲线。
- `epoch-curves.csv`、`epoch10-20-30.csv`、`metrics.csv`：逐轮及Best/Last指标。
- `paired-differences.csv`、`paired-statistics.json`：同种子差值、差值SD、图像条件及种子/图像交叉bootstrap区间、精确McNemar和本审计比较族Holm校正。
- `character-groups.csv`、`hmh-changed-cases.csv`：编辑错误和长度/重复字符/质量代理分组。
- `normalization-sensitivity.csv/json`：11个规范化空GT的评分敏感性，保留原主指标。
- `controlled-prefixes.json`：9次共同前缀复核、随机混合逐ID等曝光与训练循环AST核查。
- `historical-retention.json`：旧版适配模型的标准STR保留评估，不能外推为当前HMH的成绩。
- `data-integrity.json`、`history-inventory.json`、`selection-timeline.tsv`：精确去重、来源缺口和开发/测试使用记录。
- `run-audit.json`、`audit-data.json`：完整重算数据。
- `evidence-manifest.json`：607份原始证据文件SHA256，完成后全部再次核验；上游3.2M图像使用历史全扫记录的有限复核，没有重新全扫或内容全哈希。
- `audit-implementation.json`、`verification.json`：审计脚本/软件版本及检查结果。

复算（CPU，现有Docker依赖；只更新本目录审计产物，不写历史实验）：

```bash
docker exec -w /workspace -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 svtrv2-cdi-recovery python -m reproduction.textzoom.comprehensive_audit
docker exec -w /workspace -e CUDA_VISIBLE_DEVICES= svtrv2-cdi-recovery python -m unittest reproduction.tests.test_comprehensive_audit -v
```

原始证据清单是本轮时间快照；以后新增实验会改变历史数量，复算输出应另行留存。只提出HMH seed43/44两次补训，本轮未启动。TextZoom已暴露测试及标准STR集合不被视为新盲测，场景和上游预训练链隔离仍未完全确认。
