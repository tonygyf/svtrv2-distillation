# 论文证据入口

这里只整合索引与清理清单。正式结果和权重保留原路径，避免改变来源哈希、看板记录或后续推理入口。当前研究主表与消融共用一个看板页：http://100.88.81.10:5094/charts 。

## 当前主线：统一入口三种子

- [审核结论](../textzoom/apcrd-attribution/审核结论.md)：训练可信度、实际收益、简化候选与局限。
- [三种子主表和消融](../textzoom/apcrd-attribution/APCRD三种子归因结果.md)、[CSV](../textzoom/apcrd-attribution/comparison.csv)、[配对区间及重复性检查](../textzoom/apcrd-attribution/analysis.json)。
- [逐样本错误分析](../textzoom/apcrd-attribution/error-analysis.json)、[简化候选的额外探索对照](../textzoom/apcrd-attribution/review.json)。
- [PNG](../textzoom/apcrd-attribution/APCRD-attribution.png)、[SVG](../textzoom/apcrd-attribution/APCRD-attribution.svg)。
- [固定训练协议](../textzoom/apcrd-attribution/locked-protocol.json)、[证据清单](../textzoom/apcrd-attribution/evidence-manifest.json)、[精确日志与逐图预测压缩包](../textzoom/apcrd-attribution/exact-evidence.json.gz)。压缩包是相对仓库路径到原始UTF-8全文的JSON映射，不包含图片或权重。
- 正式权重：`../../runs/textzoom-attribution/`；原始E1/E3-B对照权重和官方预训练权重均保留。

当前主表只比较42/43/44三个配对种子。早先五种子结果还包含123/2024，不能把三种子均值与五种子均值当作同一张配对表。

## 历史阶段与负结果

- E0 / E1 / E2、教师适配和三种子复核：`../textzoom/e3/`、`../textzoom/e3-repeat/`、`../textzoom/followup/`。
- E1 / E3-B / 特征蒸馏五种子：`../textzoom/fd-five/`。
- DLRG、TAG、AGRD、CCSD：`../textzoom/dlrg/`、`../textzoom/tag/`、`../textzoom/agrd-training/`、`../textzoom/ccsd/`。
- 逐阶段冻结与像素课程：`../textzoom/supervised-schedules/`。
- HR→中间域→LR迁移：`../textzoom/staged-transfer/`、`../textzoom/stagewise-e3b/`。
- APCRD旧单种子：`../textzoom/apcrd/`。旧版与本次统一预热入口分开记录，不拼成三种子。
- 教师可靠性与字符纠错：`../reliability-analysis/`。历史测试分析只作事后描述；本次15次实验没有新测试推理。

这些记录用于消融、局限和研究过程说明；没有因为指标差就删除正式证据。完整配置、随机种子、数据划分、Best/Last评估、日志及正式模型仍在原位。

## 已做清理

- [调试清理清单](debug-cleanup-manifest.json)：317个短跑、失败预检及调试文件，约8.76GiB；逐文件记录原大小和SHA256。正式完成记录哈希核对不变。
- [调试文本证据](diagnostic-text-evidence.tar.gz)：原配置、日志与事件归档，约3.5MiB。调试权重已删除；两个必要的三步基线参考Last权重保留。
- [已完成运行的stdout清单](stdout-archive-manifest.json)、[压缩日志](completed-stdout.tar.gz)：删除重复的活动目录副本，原始事件仍保存在正式run内；锁文件保留。

没有清理数据集、正式模型、官方预训练权重、开发逐图预测或SwanLab原始记录。正式模型文件仍占约12GiB，这部分支持后续独立测试和复核，不能把负结果权重一概当成垃圾删除。
