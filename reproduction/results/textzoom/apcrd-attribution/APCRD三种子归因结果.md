# APCRD统一入口三种子归因比较

固定种子42/43/44，五策略各30轮3900步；全部Student真实LR，冻结原始Tiny教师HR。对照使用本轮统一入口，不直接用历史单次结果归因。

|方法|词准均值±SD %|CER均值±SD %|
|---|---:|---:|
|E1统一入口|66.069 ± 0.521|20.652 ± 0.155|
|E3-B统一入口|66.348 ± 0.565|20.265 ± 0.472|
|仅渐进调度|66.507 ± 0.069|20.513 ± 0.177|
|调度+范数限制|66.826 ± 0.420|20.513 ± 0.058|
|完整APCRD|66.468 ± 0.589|20.614 ± 0.116|

|候选 对比 对照|CER改善 pp|词准改善 pp|CER改善种子数|跨种子/图像95% CER区间|
|---|---:|---:|---:|---|
|仅渐进调度 vs E3-B统一入口|-0.248|+0.159|1/3|[-0.952613070658367, 0.5049464598346307]|
|调度+范数限制 vs 仅渐进调度|+0.000|+0.319|1/3|[-0.4707308752009655, 0.45850528323354395]|
|完整APCRD vs 调度+范数限制|-0.101|-0.358|1/3|[-0.5480104836788182, 0.360118888533065]|
|完整APCRD vs 仅渐进调度|-0.101|-0.040|0/3|[-0.530168859581942, 0.34333782677261815]|
|完整APCRD vs E1统一入口|+0.039|+0.398|2/3|[-0.47653962059261834, 0.550010026580057]|
|完整APCRD vs E3-B统一入口|-0.349|+0.119|1/3|[-1.0720270036043675, 0.4158724686602367]|

|方法|Epoch5 CER|Epoch15 CER|Epoch25 CER|Epoch30 CER|
|---|---:|---:|---:|---:|
|E1统一入口|22.186|20.590|20.668|20.652|
|E3-B统一入口|22.124|20.714|20.459|20.265|
|仅渐进调度|22.186|20.629|20.621|20.513|
|调度+范数限制|22.186|20.792|20.575|20.513|
|完整APCRD|22.186|20.691|20.598|20.614|

阶段端点只描述训练轨迹，不用于事后选checkpoint，也不能把LR与训练时长的变化排除后单独归因。梯度范数、冲突比例及范数限制激活比例见analysis.json的gradient_summary。

正值表示改善；Last为固定预算主结果，Best仅按开发词准选择并单独保留。没有根据测试调参，没有条件追加赢家种子。

逐样本新增/丢失正确、仍错误样本的字符损失、词长与原始错误数分层、教师正确性×置信度≥0.9固定分组、替换/插入/删除及混淆变化见 error-analysis.json；原始纠错样本见 error-cases.jsonl。
历史E1/E3-B重现差异和预热逐比特一致性见 analysis.json。确定性诊断不等于已经证明历史step540分叉的唯一原因。

- All comparisons reuse the same837 development images. No independent generalization or novelty claim.
- Three seeds and six exploratory contrasts, without multiplicity correction, are descriptive.
- CUDA CTC backward lacks a strict deterministic implementation; exact numerical repeatability is audited separately.
- Schedule changes include the five-epoch warmup and late decay; they are one prespecified schedule, not four separate causal modules.
- Edit-operation counts use one optimal Levenshtein alignment; ambiguous alignments need not be linguistically unique.
