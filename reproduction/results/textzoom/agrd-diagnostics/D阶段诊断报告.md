# D / AGRD：空间残差诊断与可预测性测试

训练/开发图分离，未读取测试图。Teacher为官方Tiny，Student为冻结的E1 seed42 Last。只训练小型残差探针，没有进行端到端OCR训练。

## 固定定义

LR网格为锚点；半径1行/2列的余弦最近邻将HR特征传到LR网格。该匹配是启发式对应，不是已证实真实几何对齐。
M=abs(∂logP_CTC(GT|HR)/∂F_HR)/(abs梯度+每图平均abs梯度+eps)，detach后随HR特征传输到LR网格；只是一阶识别敏感度，不是已证明的字形掩码。
raw=FHR−FLR；aligned=warp(FHR)−FLR；sensitive=warp(M)×aligned。输出均在LR坐标。
oracle残差使用额外HR，其中sensitive目标还使用GT计算梯度；这些只用于诊断，不能当成可部署成绩。真正预测补偿仅输入学生LR特征。

## 冻结模型的诊断

|变体|词准 %|CER %|
|---|---:|---:|
|teacher_hr|87.933|5.810|
|teacher_lr|55.197|29.886|
|teacher_raw_oracle|87.933|5.810|
|teacher_aligned_oracle|72.401|14.060|
|teacher_sensitive_oracle|70.251|18.592|
|teacher_shuffled_oracle|0.956|94.213|
|student_lr|66.428|20.474|
|student_raw_oracle|83.632|6.949|
|student_aligned_oracle|72.999|11.364|
|student_sensitive_oracle|74.671|12.898|

逐图均值：raw MSE=0.281316；aligned MSE=0.239866；打乱HR配对后局部匹配 MSE=0.598473。
非同坐标匹配比例=0.402；互相最近邻比例=0.643。
最近邻按定义可以降低特征差异；残差能量减少不等于几何错位被纠正，打乱配对与识别变化用于限制该解释。

## 独立图像上的预测

训练集固定2048张，开发集全部837张。线性1×1岭回归固定正则1e-3；3×3→32→1×1小卷积探针固定20轮，不按开发集选轮或超参数。只训练探针，OCR两端冻结。

|目标|探针|R²|Pearson|均值预测MSE优势95%CI|补偿后Student CER|
|---|---|---|---|---|
|raw|ridge1x1|0.0945|0.3788|[0.02395199497409494, 0.027197961599912092]|21.357|
|raw|conv3x3|0.0772|0.3569|[0.01949890162929305, 0.02249528177559883]|21.543|
|raw|shuffled_HR_ridge_control|-0.5423|0.2312|[-0.14912962252485568, -0.13861330631572927]|99.698|
|aligned|ridge1x1|0.0980|0.3882|[0.021118802944334, 0.023917138060552637]|21.380|
|aligned|conv3x3|0.0730|0.3568|[0.01569119229703572, 0.01806636982516184]|21.380|
|sensitive|ridge1x1|0.0607|0.3124|[0.0019693598239318207, 0.0022267761450954085]|20.242|
|sensitive|conv3x3|0.0496|0.2951|[0.0016113435821243302, 0.0018356841435158578]|20.288|

R²采用开发集每个固定坐标的目标均值作分母，仅用于评分；另报训练均值预测基线，探针拟合未使用开发样本。CI以图像为重采样单位，10000次；开发集复用且没有场景聚类处理。
残差中包含−FLR，因此R²为正可能来自可见LR成分；打乱HR的raw对照保留此项，不可把高相关本身解释为恢复了HR信息。

## 决定

stop_current_target_before_full_training
{"oracle_student_CER_improvement_at_least_point3": true, "heldout_R2_positive": true, "MSE_beats_train_mean_with_positive_image_CI": true, "predicted_student_CER_improvement_at_least_point3": false}
只有sensitive非线性探针同时通过oracle效用、正R²、优于训练均值及预测后CER改善≥0.3pp才进入单种子完整训练。此门槛只用于当前开发筛选。
线性或小卷积失败不证明残差在理论上不可预测；直接注入旧Student还受跨网络特征基底兼容性限制。本结论只关闭/保留本次定义。
E保留为理论备选，F未启动。历史E1/E3-B五种子作为基线，不将本轮探针分数混成完整AGRD训练结果。
