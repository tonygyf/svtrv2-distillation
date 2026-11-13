"""Legacy-preserving CTC moment KD: fixed three-seed paired behavior audit."""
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
from reproduction.textzoom.moment_kd.run import OUT,RUN,SEEDS,CODE,guard,events

PARENTS={'Order-Reverse':'textzoom-order','KD-Reverse-Base':'textzoom-base-curriculum','Norm-Reverse-Base':'textzoom-length-intervention',CODE:'textzoom-moment-kd'}
NAMES={'Order-Reverse':'A Reverse / no KD','KD-Reverse-Base':'B historical KD','Norm-Reverse-Base':'C raw NLL + fixed scale',CODE:'D legacy KD + length moment'}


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
            assert cfg['loss_mode']=='moment' and cfg['kd_beta']==calibration['beta'] and cfg['kd_gamma']==calibration['gamma'] and cfg['calibration_sha256']==sha(OUT/'calibration.json')
            a=[r for r in ev if r['event']=='transfer_epoch'];b=[r for r in oev if r['event']=='transfer_epoch']
            for key in ['samples','sample_order_sha256','augmented_input_sha256','auxiliary_input_sha256','infeasible_ids','auxiliary_domain_counts']:
                assert [r[key] for r in a]==[r[key] for r in b],key
            assert [r['lr'] for r in ev if r['event']=='train']==[r['lr'] for r in oev if r['event']=='train']
            gradients=[r for r in ev if r['event']=='gradient_diagnostic'];assert len(gradients)==30
            assert all(r['combined_kd_grad_norm']>0 and r['moment_grad_norm']>0 for r in gradients)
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
    for candidate,control in [(CODE,'KD-Reverse-Base'),(CODE,'Order-Reverse'),(CODE,'Norm-Reverse-Base')]:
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
    passes=stats['cer_improvement_pp']>=.3 and stats['cer_improved_seeds']>=2 and stats['word_improvement_pp']>=0
    against_reverse=comparisons[1]['statistics']
    beats_reverse=against_reverse['cer_improvement_pp']>0 and against_reverse['word_improvement_pp']>0
    decision='达到预设探索门槛' if passes else '未达到预设探索门槛；保留旧KD，不继续自动调参'
    result=dict(status='complete',dataset='TextZoom/reused-Dev837',checkpoint='fixed Last30',summary=summary,rows=rows,comparisons=comparisons,
        decision=dict(label=decision,passes=passes,beats_reverse_both_means=beats_reverse,deletion_improved=deletion,length_mae_not_worse=length,performance_improved=performance,
            cer_crossed_interval_excludes_zero=stats['crossed_seed_image_ci95']['cer'][0]>0),calibration=calibration,
        limits=['Only initial training-subset gradient RMS matched; later cumulative strength can diverge.',
                'Keeps the old sampled-length normalization and confidence weights; adds one length-moment channel.',
                'Moment is an expectation, not an exact hard decoded length constraint or proven blank mechanism.',
                'Three seeds share reused Dev837; separate ESTR60 scores are exposed descriptive transfer only.'])
    save(OUT/'comparison.json',result);save(OUT/'audit.json',dict(status='passed',runs=audits,historical_inputs_unchanged=True))
    for name,data in [('metrics.csv',rows),('paired-differences.csv',[dict(candidate=c['candidate'],control=c['control'],**r) for c in comparisons for r in c['per_seed']]),('gradient-snapshots.csv',gradient_rows)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n");w.writeheader();w.writerows(data)
    with gzip.open(OUT/'paired-error-cases.jsonl.gz','wt') as f:
        for r in error_rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained');x=np.arange(len(summary))
    for ax,key,title in zip(axes,['accuracy','cer','deletions'],['Word accuracy (%)','CER (%)','Deletion errors']):
        ax.bar(x,[r[key+'_mean'] for r in summary],yerr=[r[key+'_std'] for r in summary],capsize=4,color=['#488a85','#c78c50','#6c79ad','#8a6597'])
        ax.set_xticks(x,['A no KD','B old KD','C raw + scale','D old + moment']);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Fixed Last30, 3 paired seeds; error bars = seed SD')
    for suffix in ['png','pdf']:fig.savefig(OUT/('comparison.'+suffix),dpi=180)
    plt.close(fig)
    lines=['# 保留原序列KD的CTC期望长度蒸馏：固定三种子结果','',
        '目的：保留旧KD在ESTR上的积极观察，增加一个不依赖时间步对应的整体长度知识通道。只新增D的三个种子；A无KD、B原Base KD、C去采样长度归一化均复用固定Last。','',
        '## 损失与尺度','',
        'm(P)=sum_t sum_{k>0} p_t(k)(1-p_{t-1}(k))，首帧前驱为0。这是CTC独立路径假设下折叠后输出字符数的精确期望，重复字符与blank均计入。HR/LR各自计算，无逐帧匹配。',
        'L_KD=beta*(L_old + gamma*sum_i c_i SmoothL1(m_student,m_teacher)/sum_i c_i)。教师目标detach，原K4随机转写、转写长度除法、置信度c、预热和主辅监督保持原样。',
        f"固定gamma={calibration['gamma']:.9f}，beta={calibration['beta']:.9f}；仅1024张训练图8批次校准，使两项初始共享参数梯度RMS相等、组合初始RMS与旧KD相等。不是全程累计强度匹配；无Dev或ESTR调权重。",
        '', '## 固定Last30 · Dev837','',
        '| 方法 | 词准% ± SD | CER% ± SD | 删除 ± SD | 预测字符数 | 长度MAE |','|---|---:|---:|---:|---:|---:|']
    for r in summary:lines.append(f"| {NAMES[r['code']]} | {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f} | {r['cer_mean']:.3f} ± {r['cer_std']:.3f} | {r['deletions_mean']:.2f} ± {r['deletions_std']:.2f} | {r['predicted_characters_mean']:.2f} | {r['length_mae_mean']:.4f} |")
    lines+=['','![固定Last比较](comparison.png)','','## D对B同种子差值','','| 种子 | 词准变化pp | CER改善pp | 删除变化 | 替换变化 | 插入变化 | 预测字符变化 | 长度MAE改善 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in per:lines.append(f"| {r['seed']} | {r['word_gain_pp']:+.3f} | {r['cer_improvement_pp']:+.3f} | {r['deletions_increase']:+d} | {r['substitutions_increase']:+d} | {r['insertions_increase']:+d} | {r['predicted_characters_delta']:+d} | {r['length_mae_improvement']:+.4f} |")
    lines+=['',f"预设判定：**{decision}**。CER均值改善至少0.3pp、至少2/3种子改善、词准均值不降才通过；不按结果追加变体。",f"D对B：词准{stats['word_improvement_pp']:+.3f}pp，CER改善{stats['cer_improvement_pp']:+.3f}pp；CER交叉种子/图像95%区间{stats['crossed_seed_image_ci95']['cer']}。",f"D对无KD Reverse：词准{against_reverse['word_improvement_pp']:+.3f}pp，CER改善{against_reverse['cer_improvement_pp']:+.3f}pp。均值同时改善={beats_reverse}。",'',
        '## 审计与解释边界','',
        '- 三步原路径的模型、优化器、调度器及CPU/CUDA随机状态精确重现旧训练；预期长度公式与小规模CTC全路径枚举的数值和梯度一致。',
        '- 初始化、样本顺序、增强与辅助输入哈希、学习率、MSR、SGM、CTC不可行ID逐轮与B相同；教师冻结，学生更新。',
        '- 三个种子各3900次更新；保存Last/Best、30轮曲线、逐样本预测。主结论固定Last，不选择测试集检查点。',
        '- 每轮首批记录主CTC/完整监督/旧KD/长度项/组合KD梯度范数和方向；是同一D模型上的分项观测，不是B训练轨迹。',
        '- Dev837反复用于开发，含11张归一化后GT为空样本；保留原协议。ESTR60单独补测固定Last，只报告，不作为继续调参依据。',
        '- 原KD不能被全盘否定；新项即使通过也不能宣称普适优越或证明blank导致漏字。预期长度接近并不保证贪心转写正确。']
    (OUT/'中文新损失报告.md').write_text('\n'.join(lines)+'\n')
    guard();print('RESULT',json.dumps(result['decision'],ensure_ascii=False),flush=True)


if __name__=='__main__':main()
