# OCR 实验自动结果视图

主入口保持为 **http://100.88.81.10:5094/charts**。它保留 SwanLab 原有项目栏、17 条历史实验、配置与日志，在图表页默认嵌入科研结果视图，顶部可切回原始训练图表。扩展代码独立于 SwanLab 安装包；没有修改其核心源码、前端资源或数据库记录。

## 数据如何成为图表

- 多点训练/验证事件：折线；单点过程值：数值卡。
- 最终准确率、CER：指标卡、模型柱状图、排名表、消融配置列。
- TextZoom Easy/Medium/Hard：分层热力图。
- 有真实效率测量：延迟–准确率散点。
- 有逐图预测：错误样本、GT/预测和编辑路径字符混淆；没有记录时明确显示缺失。
- CSV、原始结果 JSON、论文 SVG 可下载。主结果柱状图由官方 `swanlab.echarts` API 生成选项，浏览器使用本地 ECharts 5.6.0 渲染；旧版离线 SwanLab 不支持的交互类型通过同页外部适配层承载，原始记录仍由 SwanLab 服务。

独立全屏入口是 http://100.88.81.10:5097。SwanLab 未改动的后端移至 **127.0.0.1:5098**，只在本机监听；5094 的代理保留 `/api/v1`、资源和常规操作，科研视图位于 `/research/`。用户通常直接打开 5094 即可。

## 自动发现规则

每 60 秒扫描 `/home/gyf` 下 Git 项目的 `reproduction/results`、`results`、`outputs`、`reports` 和训练运行目录。跳过模型、数据、缓存、vendor/runtime/upstream 代码副本、smoke、diagnostics 等。使用文件大小与纳秒 mtime 缓存，索引原子更新覆盖，不反复创建新 SwanLab 实验。新结果不受旧 `selection.json` 的人工选择限制。

同一图表严格筛选项目、数据集、图像条件和输入协议；Best/Last/Final 保留来源标签。准确率统一显示为百分数，CER 采用源报告已经计算好的字符错误率；Common/Union14M/OST 的均值与 TextZoom 按图加权的汇总分别标注。原始指标源名保留，过程图将常用 loss、CTC loss、学习率等归一成中文展示名。

已有适配器覆盖本项目 SVTRv2 报告、TextZoom、SeeRead 最终识别结果、普通事件 JSONL 与 OpenRec 日志，以及 MMDetection/MMOCR 的 `.log.json` 逐行训练日志。`.log.json` 不再误当单个最终结果 JSON；只有环境配置、没有训练观测的日志不显示为空实验。未知最终数据格式不会猜测数据集或单位；可按下面的统一格式输出。任意未来 OCR 项目只要采用此报告约定，就不需要手工制作图表；不能声称自动理解所有任意格式文件。

## 推荐报告约定

在项目结果目录原子写入 JSON（指标数值使用比例，不使用 0–100 百分数）：

```json
{
  "experiment": "E2 HR教师指导LR学生",
  "checkpoint_kind": "last",
  "checkpoint": "reproduction/runs/example/last.pth",
  "input_protocol": "RGB bicubic 32x128 [-1,1]",
  "normalization": "lower_alnum",
  "predictions_file": "predictions.jsonl",
  "rows": [{"dataset":"TextZoom/easy","condition":"lr","samples":1619,
    "dataset_samples":1619,"partial":false,"accuracy":0.85,"cer":0.07}]
}
```

`normalization` 可为 `raw`、`lower` 或 `lower_alnum`；中文等语言应声明 raw，避免被英语规范化误删。训练事件用 `events.jsonl`，每行包含 `event`（train/validation）、`step`、`epoch`、`loss` 或 `metrics`。过程指标无需转成最终结果。

逐图预测格式：`sample_id`、`prediction`、`ground_truth`，可加项目范围内的 `image_path`；TextZoom 使用配对 LMDB 适配器提供原始 HR/LR。比较页面不生成虚构预测、图片、置信区间或效率值。没有明确数据集信息的单独 loss/acc JSON 不会进入最终排行榜。

## 服务与验证

三个 user systemd 服务：

```bash
systemctl --user status gyf-swanlab-svtr.service gyf-swanlab-svtr-core.service gyf-ocr-dashboard.service
PYTHONPATH=/home/gyf/experiment_hub /home/gyf/experiment_hub/venv/bin/python -m unittest discover -s /home/gyf/svtrv2-distillation/reproduction/visualization/tests -p 'test_*.py'
/home/gyf/experiment_hub/venv/bin/python /home/gyf/experiment_hub/tests/native_bridge_browser_check.py
```

结果扫描不使用 GPU，服务设置 CPU/内存上限。浏览器验收直接访问 5094，检查柱状图类型、真实图片加载与原始曲线切换，截图在 `reports/research-dashboard/`。原 5094 服务单元备份在 `backups/native-bridge-20261105/`。适配层针对已固定的 SwanLab/SwanBoard 0.10.3 UI 结构；升级 SwanLab 时需重跑浏览器验收。

ECharts 静态资源：https://cdn.jsdelivr.net/npm/echarts@5.6.0/dist/echarts.min.js ，SHA256 `bf4a223524e40b77c304bec67e1222cf551f14880cf42c69dc046558e11c07b1`。图表浏览时不依赖外部 CDN。


## 精简研究视图与 Proof（2026-11-05）

5094/charts 默认打开“精简研究 · E0–E6”。主图只展示 E0、E1、E2，以及未来有明确结果的 E3/E6；E1/E2 用三个种子的均值及样本标准差，不按测试挑选种子或检查点。待验证实验不填 0、不绘制虚构柱子。Base、HR 教师与 HR 适配教师 KD 折叠到参考区；E3 两个可靠性对照、E4/E5 放消融区。其他模型和旧退化实验只在完整记录中展示。

“教师知识迁移分析”读取已有预测的分组、字符热力图和真实 HR/LR 得失样本。“完整记录 · Proof”打开冻结快照，保留全部 Best/Last 与训练曲线；原始 SwanLab 图表仍有单独入口。全屏精简入口：`http://100.88.81.10:5094/research/focused`。

快照在 `/home/gyf/experiment_hub/reports/research-dashboard/proof/`。归档复制指标来源、训练日志和逐图预测，生成逐文件 SHA256 清单；不重复复制模型权重，也不删除源文件。归档的曲线和预测读取保存的副本，指标不随实时目录变更。`/api/proofs` 列出归档，`/api/catalog?proof=标识` 等查询可复核冻结指标；完整视图的 CSV/JSON/SVG 导出随 proof 参数读取同一快照。图像继续来自保留的 TextZoom LMDB。

将来新方法需在结果报告声明 `research_family` 为 `E3-correct`、`E3-confidence`、`E4`、`E5`；纳入主表的已确定 E3/E6 分别声明 `E3`、`E6`，并记录独立 seed 与 Last。相同 family 不能混放不同算法变体。方法确定来自预设方案和开发集，不由看板按测试最高分自动提升到主表。


“E3 开发验证”页单独显示 seed42 的 E1/E2/E3-A/E3-B、开发集准确率/CER 柱状图、逐轮验证曲线、完整门控和纠错统计，以及来源核查进度。`/api/e3-pilot` 只读采集该阶段结果；新 E3 不跑测试，开发结果不混入 TextZoom 测试主图，也不自动选入主方法。


E3 页已切换为“三种子复核”，从 `/api/e3-repeat` 读取 42/43/44 的开发结果，按 Last、Best、末五轮分别显示均值 ± SD 和每个种子。训练中标明实际完成数；完成后提供同种子 E1/E2 配对及逐图一致性，CSV/JSON 经 `/api/e3-repeat/export.*` 下载。seed42 的探索页通过“查看 seed42 探索记录”保留。测试主表不填开发集分数，旧 Proof 快照不修改。


## 冻结的两级可靠性分析

“教师知识迁移分析”默认显示 837 张开发图的置信度与字符纠错：教师对错 ROC-AUC、固定置信分箱柱状图、分层关联及 BCa 区间、替换/删除/插入变化、字符热力图和全部分层机会分母。旧 4373 张测试图的原分组与样本折叠在“历史测试事后解释”，不混入开发结论。

`/api/reliability` 只读已计算 JSON，`/api/reliability/export.*` 导出协议、报告及 CSV。服务不运行 Bootstrap、模型训练或推理；分析代码及 70 个输入文件的哈希记录在 `reproduction/results/reliability-analysis/locked-analysis-protocol.json`。主统计脚本拒绝静默覆盖不同协议/输入；报告排版单独生成，不重算统计。

数据分箱图使用柱状图，关联使用散点及区间，字符错误使用柱状图/热力图，不把单点结果画成训练折线。教师只计一份数据，学生三个种子按图像 ID 共同重采样；两个主要对照的 97.5% 区间与参考对照的 95% 明确区分。“支持”标签指指定的观测关联，不能解释为因果、算法排名或独立泛化。
