"""Chinese empirical report and standalone scientific figures from frozen evidence."""
import csv
import gzip
import json
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from reproduction.analysis.error_attribution import OUT, DEV, ESTR, PAIRS, KD, mean, normalize, write_csv
from reproduction.textzoom.e3_pilot import read, save

NAMES={'Aligned-E1':'E1','Domain-L':'Double LR','Order-Reverse':'Reverse','End-HMH':'HMH','StageAux-S1':'S1',
       'KD-Reverse-Base':'Reverse + Base KD','KD-Reverse-Tiny':'Reverse + Tiny KD',
       'KD-HMH-Base':'HMH + Base KD','KD-S1-Base':'S1 + Base KD'}


def export_figure(fig, name):
    for suffix in ['png','pdf']:
        fig.savefig(OUT/(name+'.'+suffix),dpi=180,bbox_inches='tight')
    plt.close(fig)


def main():
    d=read(OUT/'attribution.json')
    disagreements=[]
    for dataset,view in [('dev','hr'),('estr','native')]:
        teachers={}
        for size in ['tiny','base']:
            with gzip.open(OUT/f'{dataset}-Teacher-{size}-seedNone-{view}.jsonl.gz','rt') as f:
                teachers[size]={r['sample_id']:r for r in map(json.loads,f)}
        for key,a in teachers['tiny'].items():
            b=teachers['base'][key];gt=normalize(a['ground_truth'])
            ac,bc=normalize(a['prediction'])==gt,normalize(b['prediction'])==gt
            if ac!=bc:
                disagreements.append(dict(dataset=dataset,sample_id=key,ground_truth=a['ground_truth'],
                    tiny_prediction=a['prediction'],base_prediction=b['prediction'],tiny_correct=ac,base_correct=bc,
                    tiny_confidence=a['confidence'],base_confidence=b['confidence']))
    write_csv('teacher-disagreements.csv',disagreements)
    dev=[r for r in d['comparisons'] if r['dataset']=='dev' and (r['candidate'],r['control']) in PAIRS[:4]]
    base=[r for r in dev if r['candidate'].endswith('Base')]
    assert len(dev)==12 and len(base)==9
    fig,axes=plt.subplots(1,3,figsize=(18,6),layout='constrained')
    colors=['#c47d2b','#26828b','#9966aa','#548948']
    codes=['Order-Reverse','KD-Reverse-Base','KD-Reverse-Tiny']
    bottom=np.zeros(3)
    for field,color in zip(['substitutions','deletions','insertions'],['#899bbb','#d37958','#91b48a']):
        values=[mean([r[field] for r in d['metrics'] if r['dataset']=='dev' and r['code']==c]) for c in codes]
        axes[0].bar(np.arange(3),values,bottom=bottom,label=field,color=color)
        bottom+=values
    axes[0].set_xticks(np.arange(3),[NAMES[c].replace(' + ','\n+ ') for c in codes]);axes[0].set_ylabel('Errors, mean across 3 seeds')
    axes[0].set_title('Dev837: error composition');axes[0].legend(fontsize=9)
    for i,row in enumerate(dev):
        value=row['deletions_increase'];lo=row['deletion_increase_min_all_optimal_paths'];hi=row['deletion_increase_max_all_optimal_paths']
        axes[1].errorbar(i,value,yerr=[[value-lo],[hi-value]],fmt='o',capsize=3,color=colors[KD.index(row['candidate'])])
    axes[1].axhline(0,color='gray',lw=.7)
    axes[1].set_xticks(np.arange(12),[NAMES[r['candidate']].replace(' + ','\n')+'\ns'+str(r['seed']) for r in dev],rotation=55,ha='right',fontsize=8)
    axes[1].set_title('Deletion increase vs own no-KD course\nBars: extrema over optimal edit paths (not CI)')
    for code,color in zip(KD,colors):
        rows=[r for r in dev if r['candidate']==code]
        axes[2].scatter([100*r['blank_mean_delta'] for r in rows],[r['predicted_characters_delta'] for r in rows],color=color,label=NAMES[code])
        for r in rows:axes[2].annotate(str(r['seed']),(100*r['blank_mean_delta'],r['predicted_characters_delta']),fontsize=8,xytext=(4,3),textcoords='offset points')
    axes[2].axhline(0,color='gray',lw=.7);axes[2].set_xlabel('Paired mean blank posterior increase (pp)')
    axes[2].set_ylabel('Predicted normalized characters: KD minus control');axes[2].set_title('Endpoint association, not causal attribution');axes[2].legend(fontsize=8)
    fig.suptitle('Fixed Last30, same native MSR, seeds 42/43/44; no new training')
    export_figure(fig,'diagnostic-summary')
    for dataset in ['dev','estr']:
        rows=list(csv.DictReader((OUT/(dataset+'-cross-method-matrix.csv')).open()))
        methods=list(dict.fromkeys(k.split('/')[0] for k in rows[0] if k.endswith('/correct')))
        aggregate={}
        for row in rows:
            item=aggregate.setdefault(row['sample_id'],dict(gt=row['ground_truth'],counts={c:0 for c in methods}))
            for code in methods:item['counts'][code]+=row[code+'/correct']=='True'
        if dataset=='dev':
            selected=set()
            for r in d['consistent_examples']:
                if r['dataset']==dataset:selected.update(r['corrected_all_three_seeds']+r['harmed_all_three_seeds'])
            keys=sorted(selected)
        else:keys=sorted(aggregate)
        values=np.array([[aggregate[k]['counts'][c] for c in methods] for k in keys])
        fig,ax=plt.subplots(figsize=(13,max(7,len(keys)*.23)),layout='constrained')
        im=ax.imshow(values,aspect='auto',vmin=0,vmax=3,cmap='RdYlGn')
        ax.set_xticks(np.arange(len(methods)),[NAMES[c] for c in methods],rotation=35,ha='right')
        ax.set_yticks(np.arange(len(keys)),[k+': '+aggregate[k]['gt'] for k in keys],fontsize=7)
        for i in range(len(keys)):
            for j in range(len(methods)):ax.text(j,i,str(values[i,j]),ha='center',va='center',fontsize=7)
        fig.colorbar(im,ax=ax,ticks=[0,1,2,3],label='Correct predictions among 3 seeds (same image)')
        ax.set_title('Dev837: all cross-seed-consistent gain/harm examples (post-hoc selection)' if dataset=='dev' else 'ESTR: every one of the 60 exposed images')
        export_figure(fig,dataset+'-cross-method-matrix')
    lines=['# 跨质量辅助训练与序列蒸馏：统一错误归因审计','',
        '日期：2026-11-13。主结论限定于当前SVTRv2 Tiny、TextZoom协议及这一套固定K4序列KD，不外推所有蒸馏。',
        '', '## 结论先行','',
        '**可以将论文主线转为可复核的经验分析，但当前仍是单任务、单学生架构的案例研究。** 本轮没有新增训练；补采固定端点的后验，研究已训练模型究竟改变了哪些行为。',
        '', '1. **已验证：输出缩短/删除增加是这套KD的共同现象，而非Base教师独有。** Base的9/9、Tiny的3/3有/无KD配对均成立。',
        '2. **已验证：12/12次删除增加在所有最优编辑路径下仍成立。** 不是RapidFuzz恰好选了某条路径的产物。具体字符位置仍可能有路径歧义。',
        '3. **已验证：12/12次Dev837配对的平均blank后验升高；合理假设：训练目标可能改变输出保守性。** 端点关联不能证明blank是因，更不能证明CTC自身有缺陷。',
        '4. **已验证：Base教师HR识别更准、输出并不比Tiny更短，但未显示稳定、全面的学生优势。** Dev上Base KD词准略高于Tiny KD、CER略差，ESTR上也未领先；不能将缺字归因为“Base本来就更爱输出短词”。',
        '5. **已验证的目标函数性质：采样转写长度归一化会倾斜教师序列分布。** 它是否解释学生缺字仍属待干预验证的假设，不能写成已证实的训练因果。',
        '6. **证据不足：ESTR上的微小收益不能证明数据域与KD有确定的交互作用。** Tiny KD与HMH+Base都在三个种子纠正同一张l029，不是Tiny独占的困难类型。',
        '', '## 覆盖、可复现性与评估资格','',
        '- Dev837：9种方法×3种子，共27个固定Last检查点；ESTR60：7种方法×3种子，共21份固定Last结果。两集合分别分析，不混合计分。',
        '- 对上述48份学生评估做只读FP32推理，原始预测字符串逐条完全复现。另补采官方Tiny/Base在Dev的HR/LR及ESTR原图上的输出。',
        '- 全部模型eval、无梯度，不更新权重；没有重选检查点或修改训练算法。MSR、分组批次、词表及greedy CTC与原评估一致。',
        '- Dev837已被反复用于开发；ESTR此前已暴露分数、仅60张、场景ID缺失、预训练来源重叠未排除。均不能充当新的盲测证据。',
        '- 3种子共享同一批图，不能把2511/180次预测当成独立图像样本。所有归因分组均为事后描述。',
        '', '## 一、精确的有/无KD配对变化','',
        '词准和CER改善正值表示变好；长度变化是总预测英数字符数之差。blank变化单位为百分点，按图内有效时间步均值再按图平均。没有padding帧混入。','',
        '| 方法 / 自身无KD课程 | 种子 | 词准变化pp | CER改善pp | 字符总数变化 | 删除增加 | 所有最优路径的删除增加范围 | blank变化pp |',
        '|---|---:|---:|---:|---:|---:|---|---:|']
    for r in dev:
        lines.append(f"| {r['candidate']} / {r['control']} | {r['seed']} | {r['word_gain_pp']:+.3f} | {r['cer_improvement_pp']:+.3f} | {r['predicted_characters_delta']:+d} | {r['deletions_increase']:+d} | [{r['deletion_increase_min_all_optimal_paths']:+d}, {r['deletion_increase_max_all_optimal_paths']:+d}] | {100*r['blank_mean_delta']:+.3f} |")
    lines+=['','替换/插入减少可以抵消删除增加，因而CER近似不变并不意味着行为没变。字符总长度缩短是直接的字符串事实，不依赖编辑对齐。',
        '', '![错误组成、删除稳健性与blank关联](diagnostic-summary.png)',
        '', '## 二、教师更准为何没有教出更好的学生','',
        '| 集合 / 输入 | 教师 | 词准% | 预测英数字符总长 − GT | 高置信错误数（≥0.9） | 错误样本平均置信度 |',
        '|---|---|---:|---:|---:|---:|']
    for r in d['teacher_summary']:
        wrong='无错误' if r['wrong_mean_confidence'] is None else f"{r['wrong_mean_confidence']:.3f}"
        lines.append(f"| {r['dataset']} / {r['view']} | {r['size']} | {r['accuracy']:.3f} | {r['predicted_length_delta']:+d} | {r['high_confidence_wrong']} | {wrong} |")
    lines+=['', 'Dev HR对照：两者都对738张、Base独对25张、Tiny独对6张、两者都错68张。因此Base确实更强；但“教师更强”与“其监督更适合当前学生”不能等同。',
        '', '反向课程中，Base教师错误的74张图上，KD新增/丢失正确词分别为seed42 0/4、seed43 1/3、seed44 1/2；Tiny错误的93张图上分别为0/5、2/4、0/7。这是当前协议下的一致负迁移分组信号，不是对所有教师错误样本的普遍规律。',
        '', '教师正确组同样会发生新增和丢失正确，不能仅凭教师整词正确就认定有益。`confidence-benefit.csv`另列原始相关与按对照错误数、词长的固定分层相关；样本不足的层不计算。没有用这些相关去调整权重，也没有以无区间的相关值宣称可靠性可预测收益。反向+Base三个种子的净丢失20个正确词中，13个来自教师正确组、7个来自教师错误组（重复种子观测数）。因此只分析教师错例不足以解释全部损失。Base错误图平均置信度约0.618，Tiny约0.619；当前指标没有证明Base更过度自信。',
        '', '## 三、目标函数审计：不是逐帧KL，也不是未经加权的序列交叉熵','',
        '源码依据：`reproduction/textzoom/train.py`的`ctc()`与`sequence_kd()`，以及`base_curriculum/train.py`的损失组合。当前教师采样CTC路径，折叠成转写后计算学生CTC NLL，因此本轮没有逐帧硬对齐。',
        '', '逐图KD实际为：', '',
        r'$$\ell_i=-\frac{1}{K}\sum_{k=1}^K\frac{\log P_S(Y_{ik}\mid LR_i)}{\max(1,|Y_{ik}|)},\quad Y_{ik}\sim P_T(\cdot\mid HR_i),\ K=4.$$','',
        '这里长度是原CTC词表中的转写长度（含可识别符号），不是事后英数归一化后的长度。外层再以教师自身转写置信度归一化加权。',
        '', '对单个固定输入，在无限采样、可自由选择学生序列分布、目标序列均可表示的理想化条件下，其最优目标分布是：','',
        r'$$Z_i=\mathbb E_{Y\sim P_T}[1/\max(1,|Y|)],\qquad q_T(y)=\frac{P_T(y)/\max(1,|y|)}{Z_i}.$$','',
        '证明：把期望写为带权交叉熵，再对学生概率和为1加拉格朗日约束，最优学生概率正比于教师概率乘长度倒数。等概率的1字符与2字符候选会由1:1变成2:1。这个性质可证明，不依赖学生训练结果。',
        '', r'完整分解是 $\ell_i=Z_i H(q_{T,i},P_{S,i})$：除了图内候选分布倾斜，还保留图间尺度因子$Z_i$。外层只按教师置信度$c_i$归一化，没有去掉$Z_i$；用归一化交叉熵表示时，图的系数正比于$c_iZ_i$。这不等于短图实际梯度必然更大，序列NLL及其梯度本身也随内容、长度和置信度改变。',
        '', '这属于目标函数辨析，不以加权交叉熵理论作为首创，也不未经干预就将长度归一化判定为程序错误。',
        '', '但“分布对短转写有相对倾斜”不等于“贪心输出一定变短”，也不等于已解释训练中的全部删除。教师分布本身很尖锐、有限K=4、参数约束、真实标签监督、SGM和梯度裁剪均会改变最终效果。',
        '', '额外只读诊断对每图采256条FP32教师路径，Dev HR的平均采样长度在逆长度加权后，Tiny由5.338降至5.318，Base由5.329降至5.313。变化不大，尚不足以证明其量级能解释最终性能下降。这也不是原训练BF16/K4的历史随机抽样重放。',
        '', '历史追溯：长度归一化从2026-11-05的061baca提交起就存在，早于本轮Base分支。旧TextZoom入口的监督CTC也使用GT长度归一化；恢复官方组件后，监督CTC改回官方目标并加入SGM，而KD沿用了旧函数。因此不能把这一性质归因于Base教师，也不能把不同复现协议的成绩直接合并。这是目标与训练配方的历史差异，不是本轮修改了损失。',
        '', '另一个已确认的尺度差异：官方主LR的CTC项名义系数为0.5×0.1=0.05，辅助分支同理，且CTC自身不按目标长度归一化；KD峰值系数为1且按采样目标长度归一化。两者的数字系数不可直接比较梯度强度。当前端点推理没有测量历史两项损失的独立梯度，不能宣称梯度冲突或KD过强已经被证明。',
        '', '## 四、不同图片究竟被谁纠正、被谁破坏','',
        '以下集合均相对同种子的Reverse；HMH/S1叠加KD与Reverse比较同时改变课程，不能作为KD独立贡献。其自身课程对照见前表。','',
        '| 方法 | Dev三个种子均纠正的独立图数 | Dev三个种子均破坏的独立图数 | ESTR三个种子均纠正的ID |',
        '|---|---:|---:|---|']
    for code in KD:
        a=next(r for r in d['consistent_examples'] if r['dataset']=='dev' and r['code']==code)
        b=next(r for r in d['consistent_examples'] if r['dataset']=='estr' and r['code']==code)
        lines.append(f"| {code} | {len(a['corrected_all_three_seeds'])} | {len(a['harmed_all_three_seeds'])} | {', '.join(b['corrected_all_three_seeds']) or '无'} |")
    lines+=['', 'Dev在seed42/43/44上，四种KD共同纠正5/4/4张、共同破坏9/5/8张。存在共同的得失，也有各自差集；这不等于已经能在推理时识别该用谁。',
        '', 'ESTR的l029：Tiny和Base原始模型都能读出`mep`，无KD Reverse三个种子均读成`TEP`；Tiny KD和HMH+Base均在三种子纠正它，Reverse+Base只在seed44纠正。因此不能称为Tiny独有的知识。',
        '', 'ESTR的l025：Base原始模型能读出`OFICINA`，但所有被比较的学生均仍然答错。强教师知道答案不等于该知识已成功迁移。未更改原标签或排除该图。',
        '', '![Dev跨种子一致纠错/破坏图的跨方法矩阵](dev-cross-method-matrix.png)',
        '', '![ESTR全部60图的跨方法矩阵](estr-cross-method-matrix.png)',
        '', '热图每格为同一图片三个种子中的正确次数，不是三个独立样本。Dev图展示全部跨种子一致得失的事后例子，不能代表全Dev的随机样本；完整837图矩阵另附CSV。',
        '', '## 五、长度、字符与评分敏感性','',
        '- Dev长度分组固定为1–4、5–7、8+，纯符号归一化空串单列。按对照原有编辑错误0、1、2+再分层，以分别记录可纠错空间与新增错误风险。',
        '- 反向+Base三个种子合计：8+长词增加42次删除，1–4短词增加15次；完整词丢失却主要在短词（新增/丢失11/29），不是所有坏结果都由长词漏字造成。三个种子是重复观测，不能把合计数当独立样本。',
        '- `deletion-character-contrasts.csv`列出字母、首/中/尾位置及重复字符的删除变化。它们基于一条最优路径，仅作排查线索；不据事后最高频字母发明机制。',
        '- Dev837包含11张纯符号标签，英数归一化后GT为空。保留原837张主评分，不悄悄删除；其长度比不定义，记为空值。Reverse排除这11张后的词准三种子均值为68.402%，原主指标为68.817%；严格保留大小写/符号的均值为66.667%。',
        '- 删除这11张只是敏感性重算，不是更换正式指标。它们不能解释KD整体输出缩短，但提示论文必须明确“英数归一化词准”的含义。',
        '- ESTR的blank也在12/12有/无KD对照中升高，但删除不一致增加。这是反对“blank均值升高就必然导致漏字”的直接提醒。',
        '', '## 六、论文可以说明什么，尚不能说明什么','',
        '可成立的研究问题：在强预训练CTC识别器的低分辨率适配中，跨质量辅助监督与序列KD如何重新分配替换、删除、插入错误？教师能力、序列目标归一化和训练课程分别有什么作用边界？',
        '', '当前可支撑：严格配对的负结果；教师精度与学生收益脱钩的具体案例；跨课程重复的长度/删除/blank行为；最优编辑路径稳健性审计；评分协议敏感性；可复用逐图证据。',
        '', '当前不可支撑：所有蒸馏无效、Base有害、普适最优课程、blank造成缺字、长度归一化已解释全部失败、ESTR证明跨域成功，或新监督选择器一定能从互补中获益。',
        '', '“更大教师未必更好”本身已有研究，不应当作首创。Cho与Hariharan的[ICCV 2019论文](https://openaccess.thecvf.com/content_ICCV_2019/html/Cho_On_the_Efficacy_of_Knowledge_Distillation_ICCV_2019_paper.html)已系统研究教师容量；[Kim与Rush的EMNLP 2016论文](https://aclanthology.org/D16-1139/)也已研究序列级蒸馏。你的可能贡献应落在受控低分辨率CTC设置下的行为证据、实现目标与错误类型之间的可检验联系。本轮只是定向文献核查，不是完整的新颖性检索。',
        '', '## 七、下一步仅三件事（本轮不自动训练）','',
        '1. 固定本次分析协议和原始证据，以“CTC序列KD的长度目标与错误迁移”组织经验论文草稿，不再追逐旧Dev最佳分。',
        '2. 若要把相关升级为因果证据，做一次预注册的目标归一化干预：保留原课程/教师/初始化/曝光/预算，比较原逆采样长度加权与去除该加权的对照；用训练数据预定的尺度匹配控制KD强度，三种子配对报告。这是机制检验，不开发新的命名算法。',
        '3. 在不参与选择、来源可追溯且规模足够的另一份评估数据上验证固定发现；若希望外推到CTC识别器类别，还需第二学生架构。未完成时应明确题目是SVTRv2案例研究。',
        '', '## 证据索引','',
        '- `probe-protocol.json`：固定检查点、原输入SHA256、只读推理与分层定义。',
        '- `paired-attribution.csv`：词准/CER/长度/S-D-I/所有最优路径范围/blank变化。',
        '- `model-metrics.csv`：逐模型绝对指标、评分敏感性和长度比。',
        '- `dev-cross-method-matrix.csv`、`estr-cross-method-matrix.csv`：完整逐图、逐种子、逐方法预测。',
        '- `difficulty-strata.csv`、`deletion-character-contrasts.csv`、`blank-transition-groups.csv`：分组行为证据。',
        '- `teacher-summary.csv`、`confidence-benefit.csv`：教师能力/置信度与收益分开报告。',
        '- `teacher-disagreements.csv`：逐图列出Tiny/Base正确性不同的31张Dev图与2张ESTR图、原始预测和序列置信度。',
        '- `per-image-evidence.jsonl.gz`：完整编辑分解和端点后验；同目录各`*jsonl.gz`保存原始只读探针输出。',
        '', '本轮没有更改正式训练源码、权重、原始日志或预测，也没有启动新训练。']
    (OUT/'中文错误归因与经验论文评估.md').write_text('\n'.join(lines)+'\n')
    findings=dict(status='complete',dev_base_deletion_increase_pairs=sum(r['deletions_increase']>0 for r in base),
        dev_all_kd_pairs=len(dev),all_optimal_paths_positive_pairs=sum(r['deletion_increase_min_all_optimal_paths']>0 for r in dev),
        blank_increase_pairs=sum(r['blank_mean_delta']>0 for r in dev),
        mean_pairs=[dict(candidate=code,control=control,
            **{k:mean([r[k] for r in dev if r['candidate']==code]) for k in ['word_gain_pp','cer_improvement_pp','deletions_increase','predicted_characters_delta','blank_mean_delta']}) for code,control in PAIRS[:4]],
        limits=d['limits'],claim='Observed shared KD length behavior; objective tilt established analytically; causal training explanation unproven.')
    save(OUT/'findings.json',findings)
    print(json.dumps(findings,ensure_ascii=False))


if __name__=='__main__':main()
