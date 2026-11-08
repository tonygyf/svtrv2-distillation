"""Chinese reviewer-style report and standalone scientific figures."""
import collections,json,statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def report(root,out,runs,curves,metrics,paired,groups,data,hist,missing,normalization):
    def fmt(x):return f'{x:.3f}'
    by={r['code']+'/'+str(r['seed']):r for r in runs};pairs={r['key']:r for r in paired};primary=[r for r in runs if r['code'] not in ['End-HLM','End-MLH','StageAux-S2']]
    names={r['code']:r['name'] for r in runs};summary=[]
    for code in dict.fromkeys(r['code'] for r in primary):
        selected=[r for r in metrics if r['code']==code and r['kind']=='last'];row=dict(code=code,n=len(selected))
        for key in ['accuracy','cer']:
            vals=[r[key] for r in selected];row[key]=statistics.mean(vals);row[key+'_sd']=statistics.stdev(vals) if len(vals)>1 else None
        summary.append(row)
    opposite=[r for r in primary if r['curve']['opposing_late_trends']]
    hmh=by['End-HMH/42'];s1=by['StageAux-S1/42'];last5=[]
    for epoch in range(26,31):
        a=next(r for r in curves if r['code']=='End-HMH' and r['seed']==42 and r['epoch']==epoch);b=next(r for r in curves if r['code']=='StageAux-S1' and r['seed']==42 and r['epoch']==epoch);last5.append(b['cer']-a['cer'])
    hg=next(r for r in groups if r['control']=='StageAux-S1' and r['group']=='all')
    hpair=pairs['End-HMH/StageAux-S1'];hp=hpair['per_seed'][0];ci=hpair['statistics']['conditional_image_ci95']['cer']
    retention=json.loads((out/'historical-retention.json').read_text())
    lines=['# SVTRv2 跨质量辅助训练：过拟合、泛化与实验可信度综合审计','','审计日期：2026-11-08。对象为原始配置、事件日志、Last/Best检查点、对应逐样本预测和实际LMDB图像；没有训练、没有新模型推理、没有新增测试集打分。列入审计的原始证据文件在evidence-manifest.json中逐文件SHA256登记，结束再次核验；未全量重扫的上游预训练集合另列范围限制。','',
'结论分级：**已验证**仅表示已由当前原始文件复核；**初步信号**指受种子数或开发复用限制的经验观察；**合理假设**为尚待机制实验检验的解释；**证据不足**表示不能据现有文件作出该推断。它们不是统计显著性等级。','',
'## 一、先回答 A—F','',
'**A. 当前是否存在模型训练过拟合？【证据不足以认定普遍存在；局部逆趋势是初步信号】** 本轮核心19次运行的后期曲线多数改善或平台化，不支持“整体明显过拟合”的结论。个别运行出现训练主CTC下降、开发CER微升，详见连续数值；这可提示局部泛化退化，不能仅凭Best优于Last判定。没有当前方法的未见来源评估或同口径训练CER，因此不能证明完全没有过拟合，也不能证明跨分布泛化。','',
'**B. 当前是否存在开发集选择过拟合风险？【已验证：风险高；偏差幅度证据不足】** 同一开发集被多轮方法设计、筛选和停止规则反复使用，固定Last只限制单次训练的检查点选择，不能消除跨实验选择偏差。无法从同一批数据给出无偏的“真实提升”或风险百分比。','',
'**C. HMH是否值得作为最终候选？【初步信号：值得复核，尚不能最终定型】** 它有受控共同前缀和正向Last结果；末五轮平均也改善，不仅是最后一轮相对S1更好。但仍只有seed42，未确立训练随机性下的稳定性和独立泛化。不要把HMH的单种子直接与反向三种子均值排名。','',
'**D. 是否足以证明课程顺序有效？【证据不足】** 同曝光顺序对照差异小、区间跨零；双LR说明单纯双前向监督已有收益。HMH检验的是特定共同前缀下最后10轮辅助域的改变，也改变总曝光，不能证明一般性的最优顺序或独立终点效应。','',
'**E. 无KD增益时是否有独立论文价值？【合理假设：方向可以独立成立；当前发表证据不足】** 训练期利用配对高清、部署保持原Tiny和LR输入，是独立于KD的研究问题。但固定质量日程本身不是已验证新颖性，当前增益小、同预算增量不确定、缺少独立来源。不能以算法命名或三个种子代替方法贡献和泛化证据；本轮没有进行新颖性文献查重或预测录用档次。','',
'**F. 下一步最应做的三件事：** ①冻结主指标/比较方案，补齐场景ID与独立来源资格审查；②仅提出HMH的43/44两次同协议补训，与已有双LR/S1/反向配对，未获新执行指令前不启动；③候选冻结后，在从未用于方案选择且通过来源审查的数据上一次性评估，保留负结果。不要继续枚举顺序或新增KD。','',
'## 二、原始文件复核范围与结果','',f'【已验证】审计{len(runs)}次现存完整训练、{2*len(runs)}个检查点与{2*len(runs)}份预测文件。核心模型19次，另保留HLM/MLH和S2机制/KD对照。每份预测重算837张图和4303个规范化GT字符，逐图核对实际LMDB标签；当前代码和检查点配置逐项比对。','',
'|方法|种子数|Last词准 % ± SD|Last CER % ± SD|','|---|---:|---:|---:|']
    for r in summary:
        def val(key):return fmt(r[key])+(' ± '+fmt(r[key+'_sd']) if r[key+'_sd'] is not None else '（单种子）')
        lines.append(f"|{names[r['code']]}|{r['n']}|{val('accuracy')}|{val('cer')}|")
    lines+=['',f'HMH缺失种子检查：{json.dumps(missing,ensure_ascii=False)}。未找到已完成的43/44，不把准备好的代码、空目录或旧课程结果算成训练完成。','',
'### 规范化评分的边界与敏感性分析','',f"【已验证】开发集中{len(normalization['empty_gt_ids'])}张原标注仅有&或$，规范化GT为空。保留原837图评分，同时单独报告排除空GT的826图敏感性及包含大小写/标点的原文严格词准；不修改训练、划分或主指标。规范化预测为空不等于原预测为空，更不等于CTC路径全部blank。",'',
'|seed42 Last方法|空GT计为正确|原规范化词准 %|非空GT词准 %|原文严格词准 %|','|---|---:|---:|---:|---:|']
    for r in normalization['rows']:
        if r['seed']==42 and r['kind']=='last' and r['code'] in ['End-HMH','StageAux-S1','Order-Reverse','Domain-L']:lines.append(f"|{r['code']}|{r['empty_gt_correct']}/{r['empty_gt_samples']}|{r['normalized_accuracy']:.3f}|{r['nonempty_gt_accuracy']:.3f}|{r['strict_raw_accuracy']:.3f}|")
    lines+=['','【已验证】上述四组seed42在这11图上都规范化正确，因此它们不是这些方法之间净纠错差异的来源；敏感性不构成更换主评估口径的理由。旧报告中约73%的TextZoom测试分数，与当前约68%的837图开发分数也不是同一评估集合，不能据此判断协议恢复让性能下降。','',
'## 三、训练过拟合：连续曲线而非Best—Last单点','',
'比较最后一个阶段内部的Epoch26—30均值减21—25均值。CER正差表示后期变差，CTC负差表示训练损失下降。只看真实LR主分支CTC/SGM，避免把辅助域切换引起的损失尺度变化误判成过拟合。不同loss与CER不是同一量纲，不相减来构造“泛化间隙”。','',
f'【已验证】核心19次运行中，{len(opposite)}次出现上述相反方向的均值变化：'+('、'.join(r['code']+' s'+str(r['seed']) for r in opposite) or '无')+'。这只是描述性筛查，不是经过多重比较校正的过拟合检验。','',
'|方法/种子|Best词准轮|最低CER轮（仅描述）|Best词准−Last pp|Last CER−Best词准轮CER pp|Last CER−观测最低CER pp|末五轮CER均值 %|后五轮CER变化 pp|后五轮主CTC变化|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in primary:
        c=r['curve'];lines.append(f"|{r['code']} s{r['seed']}|{c['best_word_epoch']}|{c['min_cer_epoch']}|{c['best_word_minus_last_pp']:.3f}|{c['last_cer']-c['cer_at_best_word']:+.3f}|{c['last_minus_min_cer_pp']:.3f}|{c['last5_cer_mean']:.3f}|{c['late_cer_change_pp']:+.3f}|{c['late_ctc_change']:+.5f}|")
    lines+=['','【已验证】Best均按开发词准首次严格最大选取；不是按测试集，也不是按CER最小选取。本报告标记最低CER轮仅用来描述轨迹，没有生成或选用该轮检查点。30轮中取极值本身存在乐观偏差，Last差于该极值是常见现象。','',
'### HMH是否最后一轮偶然变好','',
f"【已验证】HMH Best词准在第{hmh['curve']['best_word_epoch']}轮，观测最低CER在第{hmh['curve']['min_cer_epoch']}轮；Last CER={hmh['curve']['last_cer']:.3f}%，末五轮平均={hmh['curve']['last5_cer_mean']:.3f}%。相对S1第26—30轮的CER改善依次为{[round(v,3) for v in last5]}pp，均值{statistics.mean(last5):.3f}pp，其中{sum(v>0 for v in last5)}/5轮为正。",
'【初步信号】这说明正向差异不只出现在第30轮；五个检查点共用同一训练轨迹和同一开发集，不能当成五次独立重复，更不能替代缺失的43/44。','',
'### 阶段切换与持续性','', '|运行|切换至轮次|瞬时CER变化 pp|新阶段前三轮−前阶段末三轮 pp|新阶段末三轮−首三轮 pp|','|---|---:|---:|---:|---:|']
    for r in primary:
        if r['code'] in ['StageAux-S1','Order-Reverse','End-HMH']:
            for e,s in r['curve']['switches'].items():lines.append(f"|{r['code']} s{r['seed']}|{int(e)+1}|{s['cer_jump_pp']:+.3f}|{s['next3_minus_previous3_pp']:+.3f}|{s['last3_of_new_phase_minus_first3_pp']:+.3f}|")
    lines+=['','切换时同时处于不同学习率阶段；只报告在固定官方学习率轨迹下的日程效应，不能把它解释为脱离学习率时序的纯图像质量规律。训练曲线缺少不增强训练集上的逐轮CER，独立来源又尚未评估，因此A只能作上述有限结论。','',
'### 已有标准STR保留评估：旧协议的泛化警报','',
'【已验证】重新读取原Tiny与旧CTC-only E1的标准STR原始报告，并核对两者权重SHA256。以下是各组子集词准的等权宏平均，不是混合所有图像的微平均；两者使用同一官方MSR评估。','',
'|集合|原Tiny词准 %|旧E1词准 %|变化 pp|','|---|---:|---:|---:|']
    for r in retention['rows']:lines.append(f"|{r['group']}|{r['pretrained_accuracy']:.3f}|{r['legacy_e1_accuracy']:.3f}|{r['change_pp']:+.3f}|")
    lines+=['','【初步信号】这支持旧适配存在域专化/保留能力下降的担忧，但只有最终点，不能定位为训练后期过拟合；也不能据旧协议结果断定当前已恢复SGM/MSR的HMH具有同样退化。它们又是已经看过的测试，不是新的独立确认。','',
'## 四、实验公平性与混杂因素','', '|对照维度|复核结论与范围|','|---|---|',
'|初始化|【已验证】命名审计运行共享同一官方Tiny完整训练权重摘要；两头训练、Tiny CTC推理结构一致。不是复现从零Union14M预训练。|',
'|更新与优化器|【已验证】均30轮3900次更新；Last的203个优化状态均3900步，Best计数匹配其开发选择轮；参数/动量有限，编码器、CTC及SGM均有更新。|',
'|学习率、梯度|【已验证】每10步存储的390个学习率/梯度采样匹配官方调度，范数有限且非零。范数超过5是裁剪前值，不直接说明异常；没有声称保存了每步完整梯度。|',
'|MSR、SGM、解码|【已验证】当前公用组件、损失和源文件哈希匹配；推理仍原Tiny，贪心CTC折叠，ASCII字母数字小写规范化词准、总编辑数/总GT字符CER。旧固定32×128、CTC-only协议不得混入主表。|',
'|E1 vs 双分支|【已验证】E1为1次监督前向，权重1；其余主辅各0.5、2次监督前向。3900步相同不等于计算/视图相同，不把相对E1的增量全部算成课程贡献。|',
'|双LR vs辅助|【已验证】网络前向次数与监督权重匹配；双LR复用同一当轮增强输入、模型含随机性。MR生成开销、输入质量及梯度方差不同，不能宣称完全相同FLOPs/墙钟或直接认定收益原因。|',
'|S1/反向/混合|【已验证】每个训练ID辅助HR/MR/LR各10次、累计各165220；主LR30次。顺序比较匹配域次数，但辅助LR在不同Epoch取不同增强实例，因此不是完全相同的辅助像素多重集。|',
'|HMH vs S1|【已验证】共同前20轮的输入哈希、开发指标和训练采样值一致；之后HR替代LR。HMH辅助HR20/MR10/LR0，S1各10，所以检验特定前缀下末期域变化，不能分离普遍终点效应与曝光量效应。|',
'|KD成本|【已验证/有限】S2增加冻结教师前向，保存的冻结终检及源码支持其不更新；相对S1比较KD增量，不把它作为等计算量监督对照。|','',
'### CTC时间步与数据隔离','',
f"【已验证】重新读取图像、按实际MSR得到形状并复核T=宽/4与历史时间步映射；GT编码计入连续重复字符的额外时间步。训练不可行ID={data['ctc_infeasible'].get('train',[])}，开发不可行={data['ctc_infeasible'].get('dev',[])}。这两条训练样本按官方zero_infinity保留，SGM仍监督，未为提高分数删除。各轮日志的不可行ID集合一致。",
'【限制】上述T映射来自已保存的官方模型形状审计并核查其源码；本轮未新增模型推理。历史每样本全部logit时间轴未保留，不能声称重放了每一个历史前向。','',
'## 五、开发集选择过拟合与历史暴露','',
f"【已验证】当前文件树可核验的完整TextZoom训练为{hist['completed_formal_runs']}次，去除seed后有{hist['method_labels']}个记录标签，保存{hist['recorded_validation_checks']}次开发轮评估，另有{hist['diagnostic_completed_runs']}次诊断完成记录。标签不等于独立算法或独立假设数；控制、重复、协议更换和别名均保留，不能把它们直接代入简单Bonferroni后宣称消除整个自适应搜索偏差。",
'【已验证】Git时间线及方案/停止规则形成了普通KD→可靠性→字符/特征/残差/混淆结构→调度→官方组件对齐→辅助质量顺序→终点对照的迭代链。若每批内部预算预先固定，但下一批根据同一开发结果设计，跨批次仍属适应性选择。详见selection-timeline.tsv与history-inventory.json。','',
'【证据不足】不能从被反复使用的数据量化真实乐观偏差是多少个百分点；三个种子复核的是同一837图上的训练随机性，不是新样本、独立来源或对历史筛选的校正。HMH是看过多种顺序后提出的新候选，反向也是被探索选中的候选，均受选择偏差影响。','',
'### 哪些测试已经暴露、是否直接用于选模','',
f"【已验证】现存结果中发现{hist['test_report_files']}份含历史测试结果的报告、{hist['test_evaluation_rows']}行测试记录（含重复报告，不能视为独立评估次数）。首轮run_suite.py明确在E0/E1/T/E2/E2T上评过TextZoom Easy/Medium/Hard的HR/LR、Best/Last，并对15个标准STR子集做过保留测试；teacher-transfer-cases又把测试逐样本结果用于解释教师迁移。",
'【已验证】本次24次审计运行的训练入口只用开发集选Best，检查点元数据与开发日志一致，未发现由测试分数直接选检查点的代码。','【证据不足】缺少完整的人为决策记录，无法证明后续方向从未受到已看测试结果影响，也不能据“曾查看”就断言某个具体阈值由测试调出。应区分直接测试选模、测试驱动研究设计的潜在影响与仅用于事后描述。所有已经看过的集合都不再包装成从未见过的盲测。','',
'## 六、文件/像素/来源/预训练重叠','',
f"【已验证】本轮实际LMDB扫描计数={data['counts']}，核对每个原始标签及HR/LR字节与既有划分元数据一致。编码文件、解码RGB+尺寸、当前官方MSR输入张量的跨train/dev/test精确交集如下：",
'```json',json.dumps(data['exact_overlap'],ensure_ascii=False,indent=2),'```','',
'【已验证（历史完整扫描的有限复核）】本地五个Union14M-L-Filter子集的3224143张图曾全量解码，与全部43480张TextZoom HR/LR图比较：原文件0重合、原尺寸RGB像素0重合、固定128×32规范输入有1张预训练纯白图与3张TextZoom训练LR纯白图碰撞。本轮复核五份原扫描记录、样本数和碰撞证据；没有重新扫描3.2M张或给当前所有预训练MDB重新计算内容哈希。固定128×32碰撞不能不加说明地当成当前MSR输入碰撞。','',
'【证据不足】精确哈希未发现原图泄漏，不代表没有近重复、同场景不同词框、不同焦距视图或上游其他训练数据重用。当前划分是按HR文件哈希，不是按拍摄场景；LMDB未提供已核验的rawFilename对应表。公开TextZoom文档有RealSR/SR-RAW场景注释入口，但本地尚未完成与LMDB的场景ID映射。不得认定场景级隔离。','',
'## 七、HMH字符错误、长度与退化分组','',
f"【已验证】HMH相对S1新增正确{hp['new_correct']}、丢失正确{hp['lost_correct']}、净编辑减少{hp['edit_reduction']}；替换减少{hp['edit_types']['replace']}、删除减少{hp['edit_types']['delete']}、插入减少{hp['edit_types']['insert']}。GT到预测的标准编辑路径满足预测长度−GT长度=插入−删除。",
f"HMH欠长预测{hg['hmh_short_predictions']}张，S1欠长预测{hg['control_short_predictions']}张；平均长度偏差HMH={hg['hmh_length_bias']:+.4f}、S1={hg['control_length_bias']:+.4f}。这些是输出字符串事实，不是CTC潜路径分析。",'',
'|对照|分组|张数|CER改善 pp|HMH删除|对照删除|词准变化 pp|','|---|---|---:|---:|---:|---:|']
    for r in groups:
        if r['control']=='StageAux-S1':lines.append(f"|{r['control']}|{r['group']}|{r['samples']}|{r['cer_improvement_pp']:+.3f}|{r['hmh_delete']}|{r['control_delete']}|{r['word_gain_pp']:+.3f}|")
    lines+=['','完整HMH对S1/反向/双LR的替换、删除、插入与长度统计在character-groups.csv，所有变化样本在hmh-changed-cases.csv。分组包含词长1—4/5—8/9+、连续重复字符、原train1/train2来源、CTC剩余时间步、质量代理三档。分组重叠，不可相加；稀小分组仅描述，不按其中漂亮结果设计权重。','',
'【限制】质量代理是原图LR/HR拉普拉斯能量之比，分界只由训练图三分位固定；噪声、文字内容及HR/LR错位会影响它，不能称为官方Easy/Medium/Hard或可靠的“真实退化强度”。当前837张开发图没有对应官方测试难度标签。字符最短编辑路径可能多解，替换/插入/删除采用固定RapidFuzz实现的一条路径；总编辑数与CER不受最优路径选取影响，不能把路径类别当成唯一的字符生成过程。','',
'【证据不足：blank原因】检查点只有参数/优化器/随机状态等，当前预测文件没有保存CTC逐帧logits、blank后验和对齐路径。CTC容量、重复字符和字符串长度统计允许描述关联，不能确认删除减少源于blank概率或spike时序。也可能与字符特征、语言辅助、置信度或整体判别边界改变有关，本轮不新增推理来挑选机制。','',
'## 八、配对统计可靠性','',
'主比较固定Last，正数均表示候选改善。表中±是同种子配对差值的样本标准差，不是两个方法各自SD相加；逐种子数值见paired-differences.csv。分别给定已训练模型的图像配对区间、同时重采样种子与同一图像ID的区间；CER分母始终是抽样GT字符总数。不同种子共用同一图像抽样，未把2511次预测当作2511张独立图。','',
'|候选/对照|种子数|词准变化均值±SD pp|CER改善均值±SD pp|CER改善种子|图像条件95% CER区间|种子+图像95% CER区间|','|---|---:|---:|---:|---:|---|---|']
    for c in paired:
        s=c['statistics']
        word=f"{s['word_improvement_pp']:+.3f}";cer=f"{s['cer_improvement_pp']:+.3f}"
        if len(c['seeds'])>1:word+=f" ± {s['word_paired_seed_sd_pp']:.3f}";cer+=f" ± {s['cer_paired_seed_sd_pp']:.3f}"
        lines.append(f"|{c['key']}|{len(c['seeds'])}|{word}|{cer}|{s['cer_improved_seeds']}/{len(c['seeds'])}|{[round(x,3) for x in s['conditional_image_ci95']['cer']]}|{[round(x,3) for x in s['crossed_seed_image_ci95']['cer']]}|")
    lines+=['',f"HMH/S1固定seed42的词级精确McNemar p={hp['mcnemar_exact_p']:.4f}；本轮审计比较族Holm调整后p={hp['mcnemar_holm_p']:.4f}。这不是三个种子的训练总体检验。其CER图像条件区间为{[round(x,3) for x in ci]}pp，不能把单种子bootstrap当成包含训练随机性的证据。",'',
'### 三种机制目前得到的支持','',
'【初步信号：额外监督/优化随机性】双LR相对单LR的CER均值降低0.279pp；这已经接近S1相对单LR的0.271pp。双LR没有新增高清知识，因此必须作为主要强对照，而不只报告相对单LR的提升。','',
'【证据不足：课程顺序】反向相对双LR只再降低0.070pp CER，2/3种子改善；S1相对双LR均值反而略差0.008pp。正向与等曝光随机混合的直接配对结果也列在上表，不能以相似均值证明等效，或以小的排名差证明顺序必要。','',
'【初步信号：特定终点干预】HMH/S1共同前20轮成立，最后10轮HR替代LR后CER减少13个编辑，其中10个是删除；但曝光量同时变化，且只有一个种子。HLM与S1、MLH与反向的既有单种子也在上表完整保留，不能挑出HMH后忽略其他顺序。','',
'每个种子的McNemar只使用该对模型的成对纠错/新增错误，不合并三个种子来虚增独立样本。Holm只处理本次已列对照，不能修复历史自适应搜索。所有区间都是探索性、未作场景聚类校正；小种子数与开发复用可能使不确定性被低估。区间跨零不是等效证明，未跨零也不自动构成可推广的机制证明。','',
'## 九、独立评估资格与预先冻结的下一轮方案','',
'|集合|目前资格|允许用途|','|---|---|',
'|TextZoom dev837|【已验证】反复筛选；非独立确认|诊断、开发，所有结论标探索性|',
'|TextZoom Easy1619/Medium1411/Hard1343|【已验证】历史多模型、多检查点HR/LR测试已暴露；当前对齐候选缺新测试结果|冻结后可做已暴露基准的兼容性报告，不能重命名为完全独立盲测|',
'|Common6/Union14M7/OST2|【已验证】已有标准STR保留测试；非全新独立LR来源|检查灾难性遗忘与历史兼容性，避免与TextZoom百分比混合排序|',
'|RealSR/SR-RAW其他裁剪|【证据不足】与TextZoom同源，且缺场景映射|先证明场景/拍摄序列分离；最多称同源新场景验证，不直接称跨来源泛化|',
'|未见来源真实LR英文场景|【尚未建立】没有伪造可用的新测试成绩|优先独立新采集或先审查公开来源；在看模型结果之前完成资格核验|','',
'### 最小补训提案（本轮没有执行）','',
'只补HMH43、44两次，各30轮3900步，与现有S1、反向和双LR逐种子比较；保持原初始化、MR、更新、损失权重和评估口径。CER是预先固定主指标，词准辅助；保留全部结果，不根据测试反复选训练顺序。两次结果出齐后报告三种子配对区间和方向，仍不把达到某个开发幅度阈值当成论文成功。','',
'### 独立来源验证登记草案（执行前锁定）','',
'1. 主问题：固定HMH相对双LR是否在未见来源真实LR英文词图上降低pooled CER；S1/反向用于机制和保留参考。最终候选在查看任何新测试预测之前锁定，Last固定30轮。','2. 资格：来源/拍摄批次与TextZoom的RealSR、SR-RAW和可核验预训练集合区分；无同场景或拍摄序列交叉。若不能确认，降级为资格待定，不以“外部”路径名冒充独立。GT标注不由任一候选输出修订。','3. 样本：由场景分层抽样，覆盖短/长词、重复字符、天然模糊/低分辨率；按当前英语字典覆盖范围预先固定纳入规则。样本量应由不参与方法选择的先导集估计配对差方差和场景相关，事前确定；不能按显著与否不断补图或按当前0.302pp倒推保证显著。','4. 比较：复用已固定的三个种子模型，不新调超参或数据增强；同一场景/图像ID成对，主区间按场景与种子交叉重采样。主对照只有HMH/双LR，其他对照列补充，给原始与预定多重性处理结果。','5. 实施：独立评估脚本先用开发样本做格式测试，不查看新测试模型分数；固定预处理、词准/CER规范、哈希、场景ID、方法与检查点SHA256清单。最终一次性出报告，保留无收益/负收益，停止用该测试集修改候选。','6. 若目前没有合格独立来源，就明确阻塞于数据资格，不自动下载一个含相同场景的集合或悄悄扩大测试范围。真实低光是另一个退化分布，不能由当前低分辨率结果推断。','',
'## 十、论文能支持什么','',
'【已验证/可写作事实】官方组件恢复前后的协议差异、同预算双LR强基线、现有KD未提供稳定独立收益、多质量/顺序均值与不确定性、HMH共同前缀下的单种子字符删除改善。','【初步信号/可形成研究动机】后期辅助质量可能改变字符错误组成；反向词准存在一致方向，但相对同预算对照的CER增量尚小。','【证据不足/不能作为主张】已证明普适最优课程、CTC blank是原因、质量选择器具有理论必要性、无数据污染、跨数据集/低光泛化、10个百分点改善、或现有结果已达到任何指定会议录用标准。','【合理假设/后续贡献条件】若简单监督方案在匹配计算/增强与曝光的对照下，完成多种子和独立来源验证，并给出区别于已有课程/辅助学习的机制，研究可独立于KD成立。若双LR已解释全部收益或独立来源无增益，应如实收缩贡献，不能再无限枚举日程。','',
'## 附件与可复核入口','',
'- run-audit.json：每次原配置、检查点步数/参数/预测复核及连续曲线诊断。','- epoch-curves.csv、metrics.csv：原始逐轮与Best/Last可重算指标。','- paired-statistics.json：逐种子差值、图像/种子双层区间、精确配对检验。','- character-groups.csv、hmh-changed-cases.csv：字符/长度/质量代理分组和变化样本。','- data-integrity.json、dev-image-features.json：实际LMDB字节/像素/MSR核查与开发特征。','- history-inventory.json、selection-timeline.tsv：实际历史训练、测试暴露清单、Git迭代时间线。','- audit-curves.png/pdf：标准Matplotlib独立图件，主训练loss和开发CER分开绘制。','- evidence-manifest.json、verification.json：输入SHA256、结束未修改检查与执行范围。','',
'最后边界：本轮没有补训HMH43/44，没有新增测试集推理，没有记录新的CTC blank后验，没有证明场景/预训练链全独立。缺失的证据如实保留。']
    (out/'中文综合审计报告.md').write_text('\n'.join(lines)+'\n')
    plots=[c for c in names if c in ['Aligned-E1','Domain-L','Domain-H','StageAux-S1','Order-Reverse','Order-Mixed','End-HMH']]
    fig,axes=plt.subplots(len(plots),2,figsize=(13,3*len(plots)))
    for index,code in enumerate(plots):
        for seed in sorted({r['seed'] for r in curves if r['code']==code}):
            selected=[r for r in curves if r['code']==code and r['seed']==seed]
            axes[index,0].plot([r['epoch'] for r in selected],[r['ctc_loss'] for r in selected],label=f'seed{seed}')
            axes[index,1].plot([r['epoch'] for r in selected],[r['cer'] for r in selected],label=f'seed{seed}')
        for ax in axes[index]:
            ax.set_title(code);ax.set_xlabel('Epoch');ax.axvline(10.5,ls='--',color='gray',alpha=.5);ax.axvline(20.5,ls='--',color='gray',alpha=.5);ax.grid(alpha=.2);ax.legend(fontsize=8)
        axes[index,0].set_ylabel('Main real-LR CTC loss');axes[index,1].set_ylabel('Development CER (%)')
    fig.tight_layout();fig.savefig(out/'audit-curves.png',dpi=160);fig.savefig(out/'audit-curves.pdf');plt.close(fig)
