"""Present frozen two-level results without changing analysis rules or training."""
import json,statistics
from pathlib import Path
from reproduction.textzoom.analyze_reliability import OUT,read,write_csv

NAMES={'ordinary_kd':'普通 KD：E2−E1','confidence_increment':'置信度增量：E3-B−E2','correctness_reference':'正确性参考：E3-A−E2'}
OP={'replace':'替换','delete':'删除','insert':'插入'}
def mean(rows,key):return statistics.mean(r[key] for r in rows)
def fmt(v,digits=3):return f'{v:.{digits}f}' if v is not None else '不可估计'

def main():
    data=read(OUT/'reliability-analysis.json');protocol=read(OUT/'locked-analysis-protocol.json');assert data['status']=='complete'
    teacher=data['teacher_dev'];observations=data['frozen_observations']
    ordinary=next(r for r in data['associations'] if r['contrast']=='ordinary_kd')
    increment=next(r for r in data['associations'] if r['contrast']=='confidence_increment')
    lines=['# 教师置信度与知识迁移：两级分析','','本轮严格使用已有置信度缓存和逐图预测：**没有训练，没有新模型推理，也没有改变权重、分箱或检查点。** 主分析为 837 张开发图与固定 Last 的三个种子；4373 张旧测试图仅作事后字符错误分解。既有整体结果已知，本方案在本轮细分计算前固定，不能称为独立预注册验证。','','## 已固定的事实及结论边界','','下表来自旧 **E2 对 E1 的测试图**，不是最新 E3 开发结果。教师正确组 4037 张，错误组 336 张。','','| Seed | 教师正确组净词纠错 | 教师错误组净词纠错 | 教师错误组 CER 变化 pp ↓ |','| --- | ---: | ---: | ---: |']
    headline=[f"教师对错区分：AUC {teacher['auc']:.3f}，结论为{teacher['conclusion']}。",f"普通 KD 的置信度—收益关联：组内秩相关均值 {ordinary['mean_rho']:.3f}，结论为{ordinary['conclusion']}；置信度加权额外收益的同类关联均值 {increment['mean_rho']:.3f}，结论为{increment['conclusion']}。",'不能把前两项支持直接当作 E3-B 每图增量机制已被证明。']
    lines[3:3]=['','## 本轮主要发现','',*headline,'']
    for r in observations['net_words_by_seed']:lines.append(f"| {r['seed']} | {r['teacher_correct_net']:+d} | {r['teacher_wrong_net']:+d} | {r['teacher_wrong_cer_change_pp']:+.3f} |")
    lines+=['','净词准为正不排除个体受损，也不排除 CER 恶化。尤其 seed43 的教师错误组 CER 恶化约 0.857 pp，不能概括为完全没有负迁移。分组性能本身也不能证明学生因软分布获得了哪些字符知识，机制仍需单独验证。','','HR 微调教师的 seed42 历史对照：正确组新增 70、丢失 80，错误组新增 2、丢失 5，共净减 13 张。它仅说明这次配置没有带来更好的迁移，不证明 HR 微调必然有害。该结果原样保留，不重训教师。','','## 一级：置信度能否区分教师对错','','只计算一个冻结教师的一份 837 图数据，不按学生种子重复计数。置信度是 E3-B 原有的按长度归一化 CTC 转写概率，不是已经校准的预测正确概率。', '',f"开发集：教师正确 {teacher['correct']}/{teacher['samples']}，词准确率 {teacher['accuracy_percent']:.3f}%；ROC-AUC **{teacher['auc']:.4f}**，95% BCa 区间 **[{teacher['auc_ci95'][0]:.4f}, {teacher['auc_ci95'][1]:.4f}]**。按固定的 AUC>0.5 区间判据：**{teacher['conclusion']}**。这属于排序区分能力，不能把 0.9 分数解释为 90% 正确概率。",'','### 预定 0.9 四象限','','| 分数组 | 样本数 | 教师正确 | 教师错误 | 组内正确率 % | 占全部图像 % |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in teacher['quadrants']:lines.append(f"| {r['confidence']} | {r['samples']} | {r['teacher_correct']} | {r['teacher_wrong']} | {fmt(r['teacher_accuracy_percent'])} | {fmt(r['fraction_of_all_percent'])} |")
    lines+=['','组内错误率以该置信分组人数为分母；错误教师中有多少高分，分母则是全部教师错误样本。二者不能混用。阈值 0.9 和下面的分箱沿用原诊断，只作展示，不用于新门控或调参。','','| 固定分箱 | 样本数 | 平均分数 | 教师正确率 % |','| --- | ---: | ---: | ---: |']
    for r in teacher['bins']:lines.append(f"| {r['bin']} | {r['samples']} | {fmt(r['mean_score'])} | {fmt(r['accuracy_percent'])} |")
    lines+=['','训练集 16522 图的相同统计在导出 JSON/CSV 中单独标注 training_descriptive，不作为独立准确性证据。','','## 二级：分层后，置信度能否预测迁移收益','','收益定义为每图“对照字符编辑数 − 候选字符编辑数”，正值表示字符错误减少。分层为对照错误数 0/1/≥2 × 真值词长 ≤4/5–7/≥8。原始层人数至少 10 才进入主关联，资格在重采样前固定；没有按结果筛层、合箱或过滤无变化样本。导出表包括全部层及排除标记。','','主统计是本文操作化的组内秩相关：每层分别取并列平均秩，中心化并除以该层人数，再汇总相关；三个种子取相关系数均值。它衡量单调关联，不是因果效应，也不是“教师知识价值”的直接真值标签。','','5000 次 BCa 重采样对每次抽到的同一批图像 ID 同时应用于三个种子，重新计算层内秩。两个主要对照各用 97.5% 区间作 Bonferroni 保守校正，参考 A 用 95%。三个点估计均正且汇总区间完全为正才标“支持”；均负且区间完全为负标“反向”；否则“证据不足”。','','| 对照 | Seed42 ρ | Seed43 ρ | Seed44 ρ | 平均 ρ | 区间水平 | 按图配对区间 | 判定 | 各种子有效图数 |','| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |']
    for r in data['associations']:
        interval='不可估计' if r['mean_rho_ci'] is None else '['+', '.join(fmt(v,4) for v in r['mean_rho_ci'])+']'
        lines.append('| '+NAMES[r['contrast']]+' | '+' | '.join(fmt(v,4) for v in r['per_seed_rho'])+f" | {fmt(r['mean_rho'],4)} | {100*r['ci_level']:.1f}% | {interval} | {r['conclusion']} | "+'/'.join(str(v) for v in r['eligible_samples_by_seed'])+' |')
    lines+=['','正向关联不等于总体平均收益为正。即使高分与更好的普通 KD 结果相关，E2 相对 E1 的整体开发集 CER 仍可能更差；下方错误分解会展示这一点。']
    lines+=['','### 两条收益链不能互相替代','','E2−E1 是普通教师知识迁移关联；E3-B−E2 是改变权重后的额外结果。后者如果主要在低分图上改善，相关方向可以与前者不同：减弱低置信样本的错误蒸馏是一种可能解释，但仅凭这份结果不能证明这个机制。我们保留预设的“反向”标签，不把看到的反向关联改写成预设正向成功，也不据此直接判定方法无效。','','“支持”仅指所定义的关联在这份开发集及三个已训练模型条件下有证据，不意味着置信度已校准、方法有因果效果，或能泛化到独立场景。两条对照的目标与基线分层不同，不能按 ρ 大小给算法排名；组内汇总正向也不代表每个层都同向。首次教师对错能力与迁移价值必须分别下结论。','','## 字符错误：替换、删除、插入','','固定 RapidFuzz `editops(GT,pred)` 的最短编辑路径：replace 为替换，delete 为漏掉真值字符，insert 为多输出字符。每个模型都核对 S+D+I 等于报告字符错误总数。若存在等价最短路径，具体类型或字符归因可能不同；总编辑数/CER 不受该归因选择影响。','','下面是**每种子平均“候选 − 对照”错误数变化**，负值代表减少；不是把三个种子当成三倍独立图像。','','| 开发对照 | 替换变化 | 删除变化 | 插入变化 | 总编辑数变化 |','| --- | ---: | ---: | ---: | ---: |']
    edit_summary=[]
    for r in data['associations']:
        selected=[v for v in data['development_errors']['changes'] if v['contrast']==r['contrast']]
        item={'contrast':r['contrast'],**{k:mean(selected,k) for k in ['substitution_change','deletion_change','insertion_change','total_edit_change']}};edit_summary.append(item)
        lines.append('| '+NAMES[r['contrast']]+' | '+' | '.join(f"{item[k]:+.3f}" for k in ['substitution_change','deletion_change','insertion_change','total_edit_change'])+' |')
    a=next(r for r in edit_summary if r['contrast']=='ordinary_kd');b=next(r for r in edit_summary if r['contrast']=='confidence_increment')
    lines+=['',f"普通 KD 每种子平均替换变化 {a['substitution_change']:+.3f}、删除（漏字）变化 {a['deletion_change']:+.3f}、总编辑变化 {a['total_edit_change']:+.3f}。E3-B 相对普通 KD，替换变化 {b['substitution_change']:+.3f}、删除变化 {b['deletion_change']:+.3f}、插入变化 {b['insertion_change']:+.3f}、总编辑变化 {b['total_edit_change']:+.3f}。不能把这些输出变化直接归因于 blank 概率或隐层对齐，因为本轮没有分析 logits 或做机制干预。",'',f"不依赖等价最短路径选择的长度关系：预测长度变化 = 插入变化 − 删除变化。普通 KD 相对 E1 的预测字符总数平均变化 {a['insertion_change']-a['deletion_change']:+.3f}；E3-B 相对 E2 为 {b['insertion_change']-b['deletion_change']:+.3f}（整批开发图的每种子平均）。这描述输出长度/漏字倾向变化，仍不证明因果来源。"]
    lines+=['','### 为什么 CER 改善不一定变成词准提高','','词准只在整词变对或整词变错时变化；一个词从三个字符错误变成一个错误，CER 已改善，词准仍计错。相反，新增一个短词错误可能抵消一个长词的整词纠正，但两者字符编辑数贡献不相等。下面将所有变化归入互斥组，并核对各组编辑数收益之和等于总收益。','','| 对照 | 词级状态 | 每种子平均图数 | 平均字符错误减少数 |','| --- | --- | ---: | ---: |']
    state_names={'still_wrong':'前后整词都错','became_correct':'整词由错变对','became_wrong':'整词由对变错','both_correct':'前后整词都对'}
    for r in data['associations']:
        selected=[v for v in data['development_errors']['word_outcomes'] if v['contrast']==r['contrast']]
        for state,name in state_names.items():lines.append(f"| {NAMES[r['contrast']]} | {name} | {statistics.mean(v['groups'][state]['samples'] for v in selected):.3f} | {statistics.mean(v['groups'][state]['edit_improvement'] for v in selected):+.3f} |")
    lines+=['','## 字符混淆：改善与恶化都保留','','按每种子平均错误计数变化排序，以下各列前 10 项用于事后定位。全量混淆在 CSV，不把这十项当预定假设或显著发现；∅ 代表插入/删除。不能据这张表声称已识别教师内部特征的因果贡献。']
    for r in data['associations']:
        rows=[v for v in data['development_errors']['confusions'] if v['contrast']==r['contrast']];improve=sorted([v for v in rows if v['change_mean']<0],key=lambda v:(v['change_mean'],v['truth'],v['prediction']))[:10];worse=sorted([v for v in rows if v['change_mean']>0],key=lambda v:(-v['change_mean'],v['truth'],v['prediction']))[:10]
        lines+=['',f"### {NAMES[r['contrast']]}",'','| 方向 | 类型 | 真值→预测 | 每种子平均变化 |','| --- | --- | --- | ---: |']
        for name,subset in [('减少',improve),('增加',worse)]:
            for v in subset:lines.append(f"| {name} | {OP[v['operation']]} | {v['truth']}→{v['prediction']} | {v['change_mean']:+.3f} |")
    lines+=['','## 旧测试集：仅事后错误分解','','以下只复核已有 E2−E1 三种子预测，不新增测试推理，没有测试置信度可报告，不用本表调阈值、重选权重或挑方法。','','| Seed | 替换变化 | 删除变化 | 插入变化 | 总错误数变化 |','| --- | ---: | ---: | ---: | ---: |']
    for r in data['legacy_test_posthoc_errors']['changes']:lines.append(f"| {r['seed']} | {r['substitution_change']:+d} | {r['deletion_change']:+d} | {r['insertion_change']:+d} | {r['total_edit_change']:+d} |")
    lines+=['','## 未解决的限制','','- 开发集已用于模型比较，因此这是冻结方案下的探索性分析，不能代替独立测试。','- Bootstrap 以图像 ID 配对，不能修正尚未确认的同场景依赖；区间可能低估场景层面的不确定性。','- 区间条件于当前三个模型；三个种子同向不代表已精确估计所有训练随机性的总体分布。','- 粗分层只控制已观测的部分难度，不能排除图像质量、词频及其他混杂。','- 关联标签不等于机制证明；没有新增算法、训练、推理、阈值或校准器。','','## 导出与方法参考','','- [固定分析协议](locked-analysis-protocol.json) 与 [冻结原观察](frozen-observations.json)','- [完整分析 JSON](reliability-analysis.json)','- [条件关联 CSV](conditional-associations.csv)、[全部分层 CSV](strata.csv)、[置信分箱收益 CSV](benefit-bins.csv)','- [错误类型 CSV](edit-types.csv)、[完整混淆 CSV](confusion-changes.csv)','- [SciPy 秩相关说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)：本文主量是另行明确的组内中心化秩相关，不直接套其 p 值。','- [SciPy 配对 Bootstrap 与 BCa](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)：按同一索引重采样保留配对；版本和本轮参数已写入协议。']
    (OUT/'教师置信度与字符纠错分析.md').write_text('\n'.join(lines)+'\n')
    for filename,key in [('teacher-bins.csv','bins'),('teacher-quadrants.csv','quadrants')]:
        write_csv(filename,[{'scope':scope,**r} for scope,teacher_key in [('development','teacher_dev'),('training_descriptive','teacher_train_descriptive')] for r in data[teacher_key][key]])
    write_csv('edit-type-summary.csv',edit_summary)
    print('Wrote frozen reliability report and derived exports')
if __name__=='__main__':main()
