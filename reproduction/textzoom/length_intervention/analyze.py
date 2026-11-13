"""Fixed three-seed normalization intervention: paired behavior and gradient audit."""
import csv
import gzip
import json
import statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.data import normalize
from reproduction.textzoom.paired_comparison import intervals
from reproduction.analysis.error_attribution import edit_detail,delta_rows
from reproduction.textzoom.length_intervention.run import OUT,RUN,SEEDS,CODE,guard,events

PARENTS={'Order-Reverse':'textzoom-order','KD-Reverse-Base':'textzoom-base-curriculum',CODE:'textzoom-length-intervention'}
NAMES={'Order-Reverse':'A Reverse / no KD','KD-Reverse-Base':'B historical KD',CODE:'C raw NLL + fixed scale'}


def directory(code,seed):return ROOT/f'reproduction/runs/{PARENTS[code]}/{code}-seed{seed}'


def cases(code,seed,kind='last'):
    result={}
    for r in map(json.loads,(directory(code,seed)/f'{kind}-dev-predictions.jsonl').read_text().splitlines()):
        gt,pred=normalize(r['ground_truth']),normalize(r['prediction'])
        detail=edit_detail(gt,pred)
        assert r['edits']==sum(detail[k] for k in ['substitutions','deletions','insertions']) and r['correct']==(gt==pred)
        result[r['sample_id']]=dict(r,gt_length=len(gt),pred_length=len(pred),length_ratio=len(pred)/len(gt) if gt else None,
                                  absolute_length_error=abs(len(pred)-len(gt)),**detail)
    assert len(result)==837
    return result


def extra_intervals(array):
    values=np.asarray(array,dtype=float);s,n,k=values.shape
    rng=np.random.default_rng(20261113);samples=[]
    for start in range(0,10000,100):
        ids=rng.integers(n,size=(100,n));seeds=rng.integers(s,size=(100,s))
        samples.append(values[seeds[:,:,None],ids[:,None,:]].mean((1,2)))
    ci=np.quantile(np.concatenate(samples),[.025,.975],axis=0)
    return {name:dict(mean=float(values[:,:,i].mean()),ci95=ci[:,i].tolist()) for i,name in enumerate(['deletion_reduction_per_image','length_mae_improvement','predicted_length_delta_per_image'])}


def main():
    guard();calibration=read(OUT/'calibration.json');maps={};rows=[];gradient_rows=[];audits=[]
    for code in PARENTS:
        for seed in SEEDS:
            path=directory(code,seed);cfg=read(path/'config.json');ev=events(path/'events.jsonl')
            val=[r for r in ev if r['event']=='validation'];assert len(val)==30
            data=cases(code,seed);maps[code,seed]=data;values=list(data.values());chars=sum(r['gt_length'] for r in values)
            assert chars==4303
            row=dict(code=code,seed=seed,kind='last',samples=837,characters=chars,
                accuracy=100*sum(r['correct'] for r in values)/837,cer=100*sum(r['edits'] for r in values)/chars,
                predicted_characters=sum(r['pred_length'] for r in values),gt_characters=chars,
                global_length_bias=sum(r['pred_length'] for r in values)-chars,
                length_mae=statistics.mean(r['absolute_length_error'] for r in values),
                **{key:sum(r[key] for r in values) for key in ['deletions','substitutions','insertions']})
            assert abs(row['accuracy']/100-val[-1]['metrics']['accuracy'])<1e-12
            assert sum(r['edits'] for r in values)==val[-1]['metrics']['character_errors']
            rows.append(row)
            if code!=CODE:continue
            old=directory('KD-Reverse-Base',seed);ocfg=read(old/'config.json');oev=events(old/'events.jsonl')
            for key in ['student_initial_sha256','teacher_initial_sha256','official_loss','official_optimizer','official_scheduler','effective_peak_lr','mr_fraction','batch_size','epochs','train_samples','dev_samples','primary_supervised_weight','auxiliary_supervised_weight']:
                assert cfg[key]==ocfg[key],key
            assert cfg['normalization']=='raw-scaled' and cfg['kd_constant_scale']==calibration['scale'] and cfg['calibration_sha256']==sha(OUT/'calibration.json')
            a=[r for r in ev if r['event']=='transfer_epoch'];b=[r for r in oev if r['event']=='transfer_epoch']
            for key in ['samples','sample_order_sha256','augmented_input_sha256','auxiliary_input_sha256','infeasible_ids','auxiliary_domain_counts']:
                assert [r[key] for r in a]==[r[key] for r in b],key
            assert [r['lr'] for r in ev if r['event']=='train']==[r['lr'] for r in oev if r['event']=='train']
            gradients=[r for r in ev if r['event']=='gradient_diagnostic'];assert len(gradients)==30
            assert all(r['scaled_kd_grad_norm']>0 and r['raw_kd_grad_norm']>0 for r in gradients)
            gradient_rows.extend(dict(seed=seed,**r) for r in gradients)
            done=read(path/'completed.json');assert done['epochs']==30 and done['global_step']==3900 and done['teacher_unchanged'] and done['student_updated']
            audits.append(dict(seed=seed,status='passed',teacher_frozen=True,student_updated=True,shared_input_order_augmentation_auxiliary_lr_exact=True,
                gradient_snapshots=len(gradients),infeasible_ids_equal_to_B=True,exposures=done['exposures']))
    summary=[]
    for code in PARENTS:
        chosen=[r for r in rows if r['code']==code];r=dict(code=code,n=3)
        for key in ['accuracy','cer','deletions','substitutions','insertions','predicted_characters','global_length_bias','length_mae']:
            r[key+'_mean']=statistics.mean(x[key] for x in chosen);r[key+'_std']=statistics.stdev(x[key] for x in chosen)
        summary.append(r)
    comparisons=[];error_rows=[]
    for candidate,control in [(CODE,'KD-Reverse-Base'),(CODE,'Order-Reverse'),('KD-Reverse-Base','Order-Reverse')]:
        per_seed=[];edits=[];words=[];extra=[]
        for seed in SEEDS:
            a,b=maps[candidate,seed],maps[control,seed];keys=sorted(a)
            r=dict(seed=seed,**delta_rows(a,b))
            r['length_mae_improvement']=statistics.mean(b[k]['absolute_length_error']-a[k]['absolute_length_error'] for k in keys)
            per_seed.append(r);lengths=np.array([a[k]['gt_length'] for k in keys])
            edits.append([b[k]['edits']-a[k]['edits'] for k in keys]);words.append([int(a[k]['correct'])-int(b[k]['correct']) for k in keys])
            extra.append([[b[k]['deletions']-a[k]['deletions'],b[k]['absolute_length_error']-a[k]['absolute_length_error'],a[k]['pred_length']-b[k]['pred_length']] for k in keys])
            for k in keys:
                if a[k]['correct'] and b[k]['correct']:continue
                error_rows.append(dict(candidate=candidate,control=control,seed=seed,sample_id=k,ground_truth=a[k]['ground_truth'],candidate_prediction=a[k]['prediction'],control_prediction=b[k]['prediction'],candidate_edits=a[k]['edits'],control_edits=b[k]['edits'],candidate_correct=a[k]['correct'],control_correct=b[k]['correct']))
        comparisons.append(dict(candidate=candidate,control=control,per_seed=per_seed,statistics=intervals(np.array(edits),np.array(words),lengths),behavior_uncertainty=extra_intervals(extra)))
    primary=comparisons[0];stats=primary['statistics'];per=primary['per_seed']
    deletion=statistics.mean(r['deletions_increase'] for r in per)<0 and sum(r['deletions_increase']<0 for r in per)>=2
    length=statistics.mean(r['length_mae_improvement'] for r in per)>=0
    performance=stats['cer_improvement_pp']>0 and stats['cer_improved_seeds']>=2 and stats['word_improvement_pp']>=0
    decision='初步支持预设行为模式' if deletion and length and performance else '错误类型转移，未形成整体收益' if deletion and not performance else '未支持原长度归一化是主要原因'
    result=dict(status='complete',dataset='TextZoom/reused-Dev837',checkpoint='fixed Last30',summary=summary,rows=rows,comparisons=comparisons,
        decision=dict(label=decision,deletion_improved=deletion,length_mae_not_worse=length,performance_improved=performance,
            cer_crossed_interval_excludes_zero=stats['crossed_seed_image_ci95']['cer'][0]>0),calibration=calibration,
        limits=['Only initial training-subset gradient RMS matched; later cumulative KD strength is not held equal.',
                'Confidence still uses greedy-transcript length normalization; only sampled-target NLL normalization changed.',
                'Old/new gradients logged at C states; historical B gradient history was not recorded or reconstructed.',
                'Three seeds share reused Dev837; no untouched test/ESTR inference; no new tuning.'])
    save(OUT/'comparison.json',result);save(OUT/'audit.json',dict(status='passed',runs=audits,historical_inputs_unchanged=True))
    for name,data in [('metrics.csv',rows),('paired-differences.csv',[dict(candidate=c['candidate'],control=c['control'],**r) for c in comparisons for r in c['per_seed']]),('gradient-snapshots.csv',gradient_rows)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n");w.writeheader();w.writerows(data)
    with gzip.open(OUT/'paired-error-cases.jsonl.gz','wt') as f:
        for r in error_rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained');x=np.arange(3)
    for ax,key,title in zip(axes,['accuracy','cer','deletions'],['Word accuracy (%)','CER (%)','Deletion errors']):
        ax.bar(x,[r[key+'_mean'] for r in summary],yerr=[r[key+'_std'] for r in summary],capsize=4,color=['#488a85','#c78c50','#6c79ad'])
        ax.set_xticks(x,['A no KD','B old KD','C raw + scale']);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Fixed Last30, 3 paired seeds; error bars = seed SD')
    for suffix in ['png','pdf']:fig.savefig(OUT/('comparison.'+suffix),dpi=180)
    plt.close(fig)
    lines=['# 序列KD长度归一化：代码来源与三种子受控干预','',
        '本轮只新增C的seed42/43/44；A=Reverse无KD、B=Reverse+原Base KD均复用历史三种子。30轮3900步，原Tiny/MSR/SGM/优化器/数据顺序/增强/MR/冻结Base教师保持一致。未测ESTR或官方测试集。','',
        '## 来源与准确分母','',
        '具体实现由2026-11-05的Codex助手写入，证据见同目录“损失来源核查.md”和loss-provenance.json。KD分母为每条随机采样转写长度；置信度使用贪心转写长度。两项不是同一个归一化。',
        '', '## 干预与尺度控制','',
        f"C使用原始CTC转写NLL乘常数α={calibration['scale']:.9f}，完全去掉每条采样目标长度除法。外层教师置信度及其归一化保持原样。",
        'α只由固定初始化上1024张训练图、8个完整逻辑批次的旧/新KD共享参数梯度RMS比确定；无优化器更新、无Dev/测试选择，三种子共用一个常数。',
        '这个控制只匹配初始训练子集的梯度RMS，不保证后续整个训练的累计KD梯度强度相同。因此它检验“去掉长度加权并做固定初始尺度校准”的整体干预，不能进一步分离图内分布倾斜、图间权重与后续强度漂移的贡献。',
        '', '## 固定Last主结果','',
        '| 方法 | 词准% ± SD | CER% ± SD | 删除 ± SD | 预测字符数 | 长度MAE |','|---|---:|---:|---:|---:|---:|']
    for r in summary:lines.append(f"| {NAMES[r['code']]} | {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f} | {r['cer_mean']:.3f} ± {r['cer_std']:.3f} | {r['deletions_mean']:.2f} ± {r['deletions_std']:.2f} | {r['predicted_characters_mean']:.2f} | {r['length_mae_mean']:.4f} |")
    lines+=['','![固定Last主结果](comparison.png)','','## C对B逐种子变化（正CER改善为好）','','| 种子 | 词准变化pp | CER改善pp | 删除变化 | 替换变化 | 插入变化 | 预测字符变化 | 长度MAE改善 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in per:lines.append(f"| {r['seed']} | {r['word_gain_pp']:+.3f} | {r['cer_improvement_pp']:+.3f} | {r['deletions_increase']:+d} | {r['substitutions_increase']:+d} | {r['insertions_increase']:+d} | {r['predicted_characters_delta']:+d} | {r['length_mae_improvement']:+.4f} |")
    lines+=['',f"预先登记的行为判据结论：**{decision}**。",f"C对B平均词准变化{stats['word_improvement_pp']:+.3f}pp、CER改善{stats['cer_improvement_pp']:+.3f}pp；CER交叉种子/图像bootstrap95%区间{stats['crossed_seed_image_ci95']['cer']}。",'',
        '## 梯度记录与归因限制','',
        '每轮第一个逻辑训练批次记录主LR CTC、完整主辅监督、旧KD及新KD的共享编码器+CTC梯度范数、余弦和实际KD系数。旧/新KD对比采用相同当前C模型和相同采样转写；它不是历史B在每轮的梯度轨迹。SGM专有头不在共享梯度向量中，但仍按原规则正常训练。','',
        'norm快照见gradient-snapshots.csv；全程训练Loss、学习率、总梯度裁剪范数及验证曲线保存在每个新run的events.jsonl。没有据曲线追加轮次或调整α。',
        '', '## 验收与保存','',
        '- 原归一化路径三步的模型、优化器、调度器及CPU/CUDA随机状态与原始训练入口精确一致。',
        '- 新旧正式训练的初始化、原始样本顺序、增强图哈希、辅助输入哈希、LR和CTC不可行ID逐轮相同；教师冻结，学生参数更新。',
        '- 保存Last、按Dev词准选取的Best、30轮曲线、两种检查点的逐样本预测；主结论只用Last。',
        '- 保留11张归一化后GT为空的符号样本，主评分沿用既有协议；837图不是2511张独立样本。',
        '- 原始训练源码、已有权重、日志和预测均保持不变。结论不能外推所有KD，也没有独立泛化证明。']
    (OUT/'中文干预报告.md').write_text('\n'.join(lines)+'\n')
    guard();print('RESULT',json.dumps(result['decision'],ensure_ascii=False),flush=True)


if __name__=='__main__':main()
