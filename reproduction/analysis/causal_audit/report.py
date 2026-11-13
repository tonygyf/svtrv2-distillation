"""Publish the completed causal audit without changing training or dashboards."""
import collections
import statistics
from reproduction.analysis.causal_audit.common import ROOT,OUT,read,save,export,sha


def mean(rows,field):return statistics.mean(r[field] for r in rows)


def main():
    pairs=read(OUT/'paired-database.json');summary=read(OUT/'diagnostic-summary.json')
    literature=read(OUT/'literature/method-audit.json')
    calibration=read(ROOT/'reproduction/results/blank-audit-20261113/blank-comparison.json')
    topology=read(OUT/'blank-topology.json')
    counter=read(OUT/'blank-counterfactual.json')
    claims=[
      dict(id='C1',level='已验证（限定已运行设置与Dev）',claim='12个教师KD及3个一致性配对的删除增加/预测缩短复现',
        evidence='paired-database.json；既有error-attribution与blank-audit原始逐图文件',limit='同数据/共享对照的相关设置，不是15项独立研究；不能推广所有CTC KD'),
      dict(id='C2',level='已验证反例',claim='一致性模型平均blank更低且删除更多，排除统一的blank均值升高解释',
        evidence='blank-summary.csv；ctc-collapse-accounting.csv',limit='均值不足以解释，不代表blank时间拓扑无作用'),
      dict(id='C3',level='已验证路径记账',claim='一致性模型更多非blank帧被合并为重复，三个种子都输出更短',
        evidence='ctc-collapse-accounting.csv，逐图路径见blank-topology.json',limit='CTC折叠的确定性记账，不是训练形成机制的因果证明'),
      dict(id='C4',level='已验证（解码干预）',claim='固定模型降低blank logit改变D/S/I；原训练集校准未达到净收益门槛',
        evidence='blank-counterfactual.csv；既有blank-comparison.json',limit='改变解码器，不改变视觉表征；不能推断训练期blank是KD负迁移的主要中介'),
      dict(id='C5',level='不支持通用冲突解释',claim='终点固定训练批次中Tiny KD全参数CTC余弦6/6正，Base5/6正',
        evidence='gradient-parameters.csv；gradient-jobs/*.json',limit='只128训练图、两个随机前向/种子；不是完整训练轨迹或全体样本'),
      dict(id='C6',level='初步信号',claim='教师错误但当前学生正确的训练观察更易出现输出梯度冲突',
        evidence='gradient-strata.csv',limit='该组Base14、Tiny15次重复观察，非14/15张独立样本；不是门控一定有效的证据'),
      dict(id='C7',level='证据不足',claim='DropPath多采样是辅助收益唯一机制',
        evidence='配对2×2及已暴露Test统一复核；dp-zero-state-comparison.json',limit='Test未复现Dev净收益；30轮dp=0可训练参数并非数值完全相同'),
      dict(id='C8',level='已核实实现差异',claim='TextZoom K4采样转写长度加权CTC-NLL不是Hinton逐帧KL，也非原论文规定的greedy长度除法',
        evidence='reproduction/textzoom/train.py、reliability.py；paper-evidence-methods-20261114.md',limit='不说明该自定义目标无效；ESTR正向小样本结果保留'),
      dict(id='C9',level='已核实未实现',claim='DCTC、对称blank选择、CanKD、EKD等尚未完整实现；Bright-to-Dark只是思想借鉴',
        evidence='literature/method-audit.json；原论文方法段落/作者代码',limit='历史负结果不能视为这些方法已经被证伪'),
    ]
    save('claims.json',claims)
    selected=['Aligned-E3B-BaseT','Domain-HK','StageAux-S2','KD-Reverse-Base','KD-Reverse-Tiny',
              'Consistency-DualLR','Norm-Reverse-Base','Domain-L','DPZero-DualLR',
              'registered Default Dual/E1 five-seed','registered DropPath difference-in-differences']
    table=[]
    for r in pairs['groups']:
        if r['candidate'] not in selected:continue
        if r['candidate']=='DPZero-DualLR' and r['control']!='DPZero-E1':continue
        s=r['statistics'];ci=s['crossed_seed_image_ci95']
        table.append(dict(candidate=r['candidate'],control=r['control'],seeds=str(r['seeds']),
            word_gain_pp=s['word_improvement_pp'],cer_improvement_pp=s['cer_improvement_pp'],
            word_crossed_ci95=str(ci['word']),cer_crossed_ci95=str(ci['cer']),
            cer_improved_seeds=s['cer_improved_seeds'],n_seeds=s['n_seeds']))
    export('key-paired-results.csv',table)
    collapse=summary['collapse'];ctable=[]
    for code in ['Order-Reverse','KD-Reverse-Base','KD-Reverse-Tiny','Domain-L','Consistency-DualLR']:
        rows=[r for r in collapse if r['dataset']=='dev' and r['code']==code]
        ctable.append(dict(code=code,**{k:mean(rows,k) for k in ['nonblank_frames','repeated_frames_removed',
            'raw_collapsed_characters','normalized_predicted_characters','deletions']}))
    export('ctc-collapse-group-summary.csv',ctable)
    text='''# SVTRv2 × CTC 知识蒸馏：系统性归因与文献方法审计

审计日期：2026-11-14。范围：现有源码、配置、检查点、预测、训练日志、Zotero索引全文。未启动新训练、未执行优化器更新、未修改历史正式源码/权重/预测/日志。附件原文在“特别注意：如果论文的方法”处中断，本报告覆盖其余完整可见要求。

## 结论先行

1. **不能把当前结果概括成“CTC蒸馏普遍无效”。** 主TextZoom目标是自定义的K4采样转写CTC-NLL与置信度/采样长度重加权，早期Union14M帧级KL/RLD/SKD则是另一协议。多种控制器失败往往仍作用于同一个基础KD目标；不是对20多篇独立论文的完整复现。
2. **删除增加和输出缩短是这批匹配运行中的可重复行为，但没有找到统一训练因果机制。** Tiny/Base教师都出现，不是Base容量差异的充分解释。一致性模型无教师仍出现，却具有更低的平均blank。
3. **发现两种不同的路径变化。** 教师序列KD的非blank帧减少；一致性模型非blank帧增加，但连续同类重复帧更多被折叠，最后字符更少。这是路径层面的记账证据，不等于已经解释为何训练产生这些路径。
4. **blank仍值得研究，但研究对象应从一个均值转为时间结构、重复折叠与字符身份。** 解码干预证明能移动错误组成，尚未证明其能修复KD学习失败。
5. **没有证据支持立刻再堆新Loss。** DCTC等相关方法尚未实现，值得先做原式/源码核对；后续只保留一个清楚隔离变量的机制实验，而非继续排列课程或门控。

## 1. 本轮完成与证据范围

已有基座审计的172次正式TextZoom运行、344份Last/Best、713份预测/670388条记录作为索引；本轮重新读取配置、事件与逐图结果，建立配对库。119次有源码哈希，53次旧运行没有；兼容Git源码不等于记录了执行commit。没有补造历史commit。

本轮产物：**157个同种子对照、84个分组统计**（含注册五种子合并别名和交互项）；27个缓存模型的Dev/ESTR共24219个图像终点；11个固定blank偏移、594行反事实扫描；15个模型×2次随机前向的无更新梯度诊断，共3840条训练图输出梯度观察。

旧协议、官方组件对齐协议、几何/恢复改动均独立标记。计数含多个相关设置和共享对照，不能当作独立样本数或多次复制证据。一个旧适配教师KD运行未找到完整兼容的837张LR Last预测，列入`paired-unavailable.json`，不以Best或不对应文件替代。

### 配对资格与不能排除的混杂

- 检查初始化SHA、seed、逐轮采样/增强输入哈希、MSR/SGM、batch、优化器、LR事件、DropPath、学生前向/BN次数、教师SHA及冻结标记、epoch/step、固定Last。
- 配对库A标签仅表示**已记录的共同条件核验通过**，不是绝对确定性或中介因果证书。BN次数部分由经过审查的入口/前向次数推导，并非每一步都有运行计数快照；历史未记录字段明确为unknown。
- 同图双前向同时改变DropPath采样、梯度平均与BN更新；属于组合处理，不能单独宣称多质量内容有效。课程之间需再检查HR/MR/LR累计曝光量；HMH与S1并非等曝光顺序对照。
- dp=0的三步诊断参数/梯度曾相同，但30轮Last所有可训练参数最大差约0.0162–0.0176，BN running统计也不同。短步等价不能当作完整训练数值等价；浮点/后端等原因仍未归因。
- 837张Dev被长期反复使用，表内区间均为探索性、未做多重选择校正。TextZoom Test和ESTR已经暴露，不能称盲测；没有使用本轮扫描选择最佳b或新增模型。

### 核心配对结果

以下Acc变化正为好；CER改善正表示CER降低，单位均为百分点。区间同时重采样种子和图片；另保存仅图片区间和种子t区间，三个种子仍不足以精确估计训练分布。

| 候选 / 对照 | 种子数 | Acc变化 | CER改善 | CER跨种子×图片95%区间 |
|---|---:|---:|---:|---|
'''
    for r in table:
        text+=f"| {r['candidate']} / {r['control']} | {r['n_seeds']} | {r['word_gain_pp']:+.3f} | {r['cer_improvement_pp']:+.3f} | {r['cer_crossed_ci95']} |\n"
    text+='''
完整的逐种子D/S/I/长度差值见CSV。不能只挑均值胜出的比较。H+KD的CER有正向点估计，但词准下降、区间跨零；Reverse+两种教师与一致性也未提供双指标稳定净收益。取消采样长度除法CER均值不变，不能把长度归一化宣判为唯一根因。

## 2. 损失究竟是什么：必须纠正的名称

TextZoom实际目标（省略batch分组实现）为：

```text
pi_ik ~ product_t p_T(.|HR_i,t),  k=1..4
y_ik = CTC-collapse(pi_ik)
c_i = exp[-NLL_T(greedy_T_i|HR_i) / max(1,len(greedy_T_i))]
KD = sum_i c_i mean_k[NLL_S(y_ik|LR_i)/max(1,len(y_ik))] / sum_i c_i
```

**KD分母是每个采样转写的长度，不是教师贪心转写长度。** 后者用于另一项置信度。这里是冻结教师、detach采样/权重的序列目标；不会直接把教师同一时间帧的blank后验拿来做KL。

来源也重新核验：本项目的该实现由Codex助手在2026-11-05的写文件工具调用引入，首次留存提交`061baca`；本轮再次核对原会话两条记录的SHA均匹配。它不是CTC原论文或官方SVTRv2规定的损失。证据为`results/textzoom/length-intervention/loss-provenance.json`；不能用Git账户名推定人类作者，也不能因AI编写就直接判断数学设计错误。

单个转写CTC-NLL的logit梯度可写为 `p_S(t,c)-q_S(t,c | y,x)`；q是学生在该目标转写下的CTC占用后验。K4目标把若干这样的梯度按采样长度与c重加权。因此，即使没有显式blank匹配，也会通过潜路径重新分配blank/字符梯度。该数学关系解释了“可能的途径”，并没有证明哪种偏移必然发生。

一致性项则是同一LR张量两次随机前向的全类别逐帧对称KL，先对类别求和，再对时间平均。两支均参与梯度。**同T只保证索引可比较，不保证DropPath扰动后的字符尖峰语义完全对应。** 它与K4转写监督、U协议GT强制对齐帧KL、额外HR真实标签监督必须分列。

P1公共监督为官方`0.1*CTC+SGM`；双视图监督为0.5/0.5。KD未再乘0.5。比较损失标量时必须计入这些实际系数、分组图像/SGM token权重及全局clip，不能仅看配置中的lambda。

## 3. Blank与CTC路径：本轮新增发现

缓存保存的是每帧nonblank argmax、blank与其最大值的margin、blank相对nonblank总质量的odds，能精确重建当前解码约定的blank概率与贪心路径。**缓存不是95类全概率；不能从它补造字符熵、GT强制对齐后验或真实漏字时间位置。**

### 3.1 平均blank不足以解释输出缩短

| 模型 | 平均blank（每图后验均值再平均） | blank argmax占比 | Dev删除总数/种子 |
|---|---:|---:|---:|
'''
    for r in summary['blank']:
        if r['dataset']=='dev':text+=f"| {r['code']} | {100*r['blank_mean']:.3f}% | {100*r['blank_argmax']:.3f}% | {r['deletions']:.1f} |\n"
    text+='''
一致性模型的平均blank和argmax占比都下降，删除却增加；最长blank比例总体也未随删除同步上升。故“整体blank升高/变长→统一导致15/15删除”不成立。

### 3.2 折叠记账揭示两种路径行为

每个时间步argmax路径严格满足：`折叠前nonblank帧数 - 连续同类重复压缩数 = 原始折叠字符数`。其后还要进行大小写/ASCII评分归一化，不能把被过滤的标点都算删除。

| 模型 | nonblank帧/种子 | 压缩掉的重复帧/种子 | 原始折叠字符/种子 | 评分字符/种子 |
|---|---:|---:|---:|---:|
'''
    for r in ctable:text+=f"| {r['code']} | {r['nonblank_frames']:.1f} | {r['repeated_frames_removed']:.1f} | {r['raw_collapsed_characters']:.1f} | {r['normalized_predicted_characters']:.1f} |\n"
    text+='''
一致性相对Dual：nonblank帧增加608.7，但重复压缩增加637.7，原始折叠字符净少29.0；三个种子分别少27、29、31。教师KD则nonblank帧减少，同时重复压缩也减少，最后仍缩短。**相同的“短输出”可由不同路径统计组合产生**，不能把两者都写成教师blank分布被复制。

限制：这是一条解码恒等式，不是“重复扩散导致训练失败”的因果证明。要定位某个GT字符漏在哪一帧，需要完整logits的GT条件对齐。当前删除位置只提供Levenshtein操作对应的相邻预测字符时间gap代理，并披露编辑对齐非唯一；不能称GT字形空间位置。

### 3.3 相近均值、局部拓扑与反事实扫描

固定阈值`|mean_blank_KD-mean_blank_control|≤0.005`做同图描述；一致性三个种子有132/137/114图入组，删除净增5/11/11，最长blank比例在这些子组均增加。说明均值掩盖局部异质性；但筛选是在终点完成，存在选择偏差，未建立局部blank的因果中介关系。原始与GT长度/T线性残差Spearman都导出，不以残差控制冒充充分去混杂。

本轮b固定为`0,.1,.25,.5,.75,1,1.5,2,3,5,10`，对全部27模型的Dev/ESTR扫描，**不选最佳点、不扫描Test**。完整D/S/I/CER/Acc/长度曲线见PDF和CSV。CTC删除blank后可能把同类尖峰连在一起，长度对b不保证单调。

此前每个模型唯一b仍由固定train1024拟合，原15个目标均精确达到。Dev上15/15删除下降，同时15/15插入、替换上升；无一达到相对无KD的CER净改善0.15pp门槛。一致性D由317.3降至288.7，CER18.886→18.793，但仍略高于无KD18.785。ESTR三个种子组的总体Acc/CER未变，原Tiny KD积极结果保留。

### 3.4 对四种blank假说的判定

| 假说 | 当前判断 |
|---|---|
| A blank是KD删除的训练根因 | **证据不足**：未做训练期中介控制；均值升高版本有反例 |
| B blank是其他对齐问题的表面症状 | **合理假设**：路径重排/重复扩展可能，未证实 |
| C blank竞争影响错误组成，但不足以解释整体差距 | **解码层得到支持**：固定模型干预移动D/S/I、未恢复净收益；不能证明训练层面“仅仅”如此 |
| D blank与删除没有稳定因果关系 | **不能接受这个全称否定**：解码干预有直接效应；但不存在已证明的统一标量规律 |

## 4. 梯度诊断：有局部冲突，没有通用冲突证据

固定128张训练图，按封存清单、确定性epoch1增强、Last种子42/43/44各两次train-mode BF16随机前向。教师eval/frozen；`autograd.grad`获取实际主辅CTC、完整SUP（CTC+SGM）、KD的参数梯度；恢复BN buffers并核验完整state digest、教师digest与检查点SHA。没有optimizer实例/step、没有积累`.grad`。现有文件中的virtual KD/consistency只是对无KD终点计算候选目标，不能称这些模型训练时曾用KD。

| 终点模型 / 诊断项 | 全参数CTC余弦均值 | 负余弦次数/6 | KD/实际加权CTC梯度范数均值 |
|---|---:|---:|---:|
'''
    for r in summary['parameter_gradients']:text+=f"| {r['code']} | {r['ctc_cosine_mean']:+.3f} | {r['ctc_conflicts']}/6 | {r['kd_over_ctc_grad_norm_mean']:.3f} |\n"
    text+='''
Tiny/Base KD的梯度在多数观察中与CTC同向，仍有开发集删除增加；因此不能把全局梯度负余弦当作必要条件。范数较大提示相对强度值得控制，但同向/大范数本身都不证明有益或有害；AdamW、SGM、clip与多步轨迹尚未被这种终点探针刻画。

逐图main-logit梯度按当前贪心0/1/≥2编辑错误、教师对错分层。教师错/学生对组Base共14、Tiny15条重复观察，负余弦占78.6%/86.7%；教师正确且学生有错的组基本同向。这是局部负迁移的合理线索，但组小、同图跨种子/随机抽样相关，不可直接据此制定新门控。

输出层blank/nonblank的weight/bias分开导出范数、每元素RMS和余弦；编码器/FRM/头分层导出。全局梯度同向不排除某个输出行局部冲突。逐图logit梯度不是逐图encoder参数梯度。

历史只有部分APCRD/Aligned-Full运行记录SUP共享参数与KD探针。已另存`gradient-history.csv`，排除无KD零占位和smoke。Aligned-Full三个种子有324个记录/次，负余弦分别10/7/6，均值约0.70；这些记录不支持“长期大多数负冲突”。它们是SUP而非CTC-only、并非每批记录，不能补写到其他12个KD训练的历史。当前诊断训练图与Dev漏字不是同一批图，没有逐样本跨集合因果关联可计算。

## 5. 文献方法审计与真正未探索空间

只读连接用户Zotero Desktop，经授权设备本地API取得71条主条目与相关附件索引。40篇相关条目中39篇可读；1篇缺全文明确列出。补充8篇公开论文/原方法索引。每项记录用户要求的元数据、代码、结构、目标/公式、对齐、blank/长度、数据/复杂度/难度及适用性；详见`literature/文献方法对照.md`与CSV/JSON。库缺年份/DOI不补造，也没有向库写入或公开全文。

必须纠正的对应关系：

- **Bright-to-Dark**原文是低光文字检测的FPN→GTA→head分模块冻结与教师/学生交替更新，100/50/50轮；不是当前固定教师、HR/MR/LR课程的严格复现。[原论文](https://doi.org/10.1145/3746027.3754505)
- **KD-LTR**有归一化masked视觉焦点、字符query语义对比、beam修正soft logits三项；现有单层cosine与K4转写KD都不等价。[作者代码](https://github.com/csguoh/KD-LTR)
- **CanKD**是学生query/教师key-value非局部变换后的instance-normalized特征损失，不是E5-FD。**EKD**要求evidential/Dirichlet建模和教师训练，普通softmax置信度权重不是其复现。[CanKD](https://openaccess.thecvf.com/content/WACV2026/html/Sun_CanKD_Cross-Attention-based_Non-local_Operation_for_Feature-based_Knowledge_Distillation_WACV_2026_paper.html)，[EKD](https://openaccess.thecvf.com/content/ICCV2025/html/Xiang_Evidential_Knowledge_Distillation_ICCV_2025_paper.html)
- RLD/SKD在初始U协议做过CTC适配，非后期TextZoom原式重跑；SKD论文/作者代码差异已有文档。不能以P1的K4负结果否定这些原法。

### 优先级：不是新训练队列

1. **DCTC（AAAI2024）**：GT条件CTC梯度构造帧潜标签，自蒸馏，无额外教师。与旧DLRG字符池化不同。最适合作为“CTC自身对齐是否是问题”的原法基准，而不是立即发明新名字。[论文](https://arxiv.org/abs/2308.08806)，[作者代码](https://github.com/zzyhlyoko/DCTC)
2. **Blank selection（Hilmes等2025）**：保留非blank及其两侧邻帧，论文还对比全帧、全删、trim、阈值/随机等；此前U协议blank/text均衡和解码偏置都没实现该机制。原任务同音频时间轴，移植HR/LR须先定义有效对应，不能因为同T就直接KL。[作者论文](https://arxiv.org/abs/2506.01503)
3. **共享层CTC自蒸馏/引导spike时刻**：研究怎样改变对齐形成过程，而非只改终点输出权重；需要训练支路/guide模型，成本和归因变量都多，先不投入。[共享层CTC](https://arxiv.org/abs/2406.07909)，[guided spikes](https://www.isca-archive.org/interspeech_2019/kurata19_interspeech.html)

CanKD/ViTKD/ReviewKD、DKD/NKD、EKD等均按真实假设和CTC改写代价分列，**未把本轮所有未实现方法都变成推荐任务**。Factorized/Progressive CTC ASR及CTC iterative fitting另有相关文献线索，但本轮未取得全文/完成原式审计，不补造其公式或排进高优先级。

## 6. 因果证据链：到哪一环为止

```text
KD目标加入 → 参数优化轨迹 → 帧类别/潜路径 → 贪心折叠 → 预测长度/D/S/I → Acc/CER
  历史匹配处理       只有稀疏历史和终点梯度     缓存部分可见       已精确重建       已重计
                                     ↘ blank-logit解码干预 → 错误转移（已做）
```

已支持的范围：在具体配置/数据/Last下增加该目标，可重复改变错误组成；固定模型的解码blank干预能直接改变输出。未建立：KD通过某种特定blank/梯度中介造成性能下降、这个中介解释多少、改掉它是否恢复识别知识。终点相关、GT分层和解码校准都不能代替训练期中介干预。

## 7. 最小后续实验设计（本轮不自动执行）

### 优先：先补可观测性，不训练

对固定训练清单中的有/无KD同种子检查点，保存完整95类logits及GT条件forward-backward占用、Viterbi路径。只做一次预定推理，分别量化非blank条件字符分布、spike宽度/间隔、重复标签分离和GT遗漏。不能用Dev挑阈值；先在训练样本明确“哪些位置/何种错位”再决定干预对象。

### 必要时只做一个训练因果问题

若完整路径支持时间结构问题，选择**一个**预注册的对齐/帧选择干预，保留Reverse、Base权重、LR增强/采样、主辅SGM/CTC、30轮3900step、种子42/43/44、固定Last。至少保留无KD、现K4参照；若引入真正逐帧KD，必须承认它换了目标，不以其与K4的差异归因单一blank机制。应在同一帧目标中只切换全帧/对称选择，匹配有效帧数、训练集梯度尺度，并设相同数量的随机帧mask对照，隔离“删了监督量”与“选了有用位置”。HR/LR有效对齐方案若同时改变，须独立因子处理，不把两者绑成一次修复。

归一化若仍需研究，只在同一批**缓存教师采样目标与私有RNG**上切换逐采样长度权重/固定训练集常数，不同时新增期望长度约束、筛选、教师或调度；教师正确性只作为预设分层。实际KD/CTC梯度强度在训练集标定并完整记录，不能拿Dev调整。

验收：逐种子Acc、CER、D/S/I、预测长度同时报告；图片与种子不确定性分开；声明只有原数据/运行支持的效应。若仅D降、S/I升、CER无净收益，则报告错误转移，不再追加新Loss。最终固定方案后使用来源/训练重叠已审查且未参与选择的数据；当前Test与ESTR仅作已暴露复核。

## 8. 论文能支持什么

可以围绕**跨质量CTC序列目标与帧一致性的错误组成差异，以及标量blank校准的局限**组织实证论文。既有语音文献已研究blank selection与spike alignment，不能声称首次发现CTC blank/KD问题。可贡献的是OCR配对HR/LR、完整实现审计、重复帧拓扑反例、跨种子受控错误记账和干预的适用边界。

尚不能写：所有KD普遍失效；blank是统一训练根因；教师越大越坏；DropPath是辅助收益唯一来源；已复现Bright-to-Dark/CanKD/EKD/DCTC；ESTR证明独立低光泛化；已有校准方法显著超过监督基线。方法贡献需要新的受控有效干预，当前不具备。

**回答核心问题**：为什么未稳定超过监督，现有证据只支持自定义目标会重分配错误，并未唯一归因；删除/缩短存在至少两种路径行为；CTC blank与对齐有研究价值但因果链不完整；校准因D与S/I权衡未产生净收益；未实现的原方法仍很多，应先做CTC专属原式对照；论文可先是有边界的实证研究，不保证发表层级。

## 复现与文件

- `protocol.json`：计算前封存的训练样本与扫描范围。
- `paired-database.json` / `paired-differences.csv`：完整条件核验、逐种子变化与三种区间。
- `blank-topology.json` / `blank-image-features.csv`：路径、span、blank区间与图像统计；`deletion-gap-proxies.csv`只是代理。
- `blank-counterfactual.csv` / `figures/blank-sweep-{dev,estr}.pdf`：固定偏移全量扫描。
- `ctc-collapse-accounting.csv`：逐种子可核查的折叠恒等式。
- `gradient-jobs/*.json` / `gradient-parameters.csv` / `gradient-layers.csv` / `gradient-strata.csv` / `gradient-history.csv`：梯度与不更新证明。
- `literature/method-audit.{json,csv}` / `literature/文献方法对照.md`：48项方法/背景审计；缺全文明确标记。
- `claims.json`：结论、等级、证据与局限。

执行：在项目Docker中依次运行 `python -m reproduction.analysis.causal_audit.{pairs,blank,gradients,summarize,literature,report}`（shell需逐个模块执行）。`gradients`是无更新诊断，仍先检查空闲GPU；历史权重SHA核验通过。Zotero快照为本地输入，未公开全文；不在任何正式训练入口插入新Loss。
'''
    (OUT/'中文综合审计报告.md').write_text(text)
    plots(summary,ctable)
    save('completion.json',dict(status='complete',no_training=True,no_optimizer_update=True,
        pairs=len(pairs['pairs']),statistical_groups=len(pairs['groups']),gradient_models=15,gradient_draws=30,
        gradient_image_observations=3840,blank_image_endpoints=len(topology['per_image']),
        blank_fixed_grid_rows=len(counter['rows']),literature_entries=len(literature['rows']),
        preserved='Historical source/checkpoints/logs/predictions unchanged; gradient jobs verified checkpoint and model digests.',
        source_sha256={p.name:sha(p) for p in (ROOT/'reproduction/analysis/causal_audit').glob('*.py')}))
    print('REPORT_COMPLETE',OUT)


def plots(summary,ctable):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    rows=summary['parameter_gradients'];labels=[{'Order-Reverse':'Reverse (virtual KD)',
        'Domain-L':'Dual LR (virtual KL)'}.get(r['code'],r['code']) for r in rows]
    axes[0].barh(labels,[r['ctc_cosine_mean'] for r in rows]);axes[0].axvline(0,color='black',lw=.7)
    draws=read(OUT/'gradient-results.json')['rows']
    for i,r in enumerate(rows):
        values=[x['kd_ctc_cosine'] for x in draws if x['code']==r['code']]
        axes[0].scatter(values,[i]*len(values),s=15,color='black',alpha=.55,zorder=3)
    axes[0].set(xlim=(-1,1),xlabel='Mean cosine: KD vs weighted CTC',title='Fixed Last; 3 seeds x 2 stochastic draws')
    r={x['code']:x for x in ctable};a=r['Domain-L'];b=r['Consistency-DualLR']
    keys=['nonblank_frames','repeated_frames_removed','raw_collapsed_characters']
    axes[1].bar(np.arange(3)-.2,[a[k] for k in keys],.4,label='Dual LR')
    axes[1].bar(np.arange(3)+.2,[b[k] for k in keys],.4,label='+ consistency')
    axes[1].set_xticks(np.arange(3),['Nonblank frames','Repeated frames\nremoved','Collapsed chars'])
    axes[1].legend();axes[1].set(ylabel='Dev837 sum / seed',title='More nonblank frames can yield fewer chars')
    fig.savefig(OUT/'figures/gradient-and-collapse.pdf');fig.savefig(OUT/'figures/gradient-and-collapse.png',dpi=150);plt.close(fig)


if __name__=='__main__':main()
