"""Same-seed AQ replication analysis, keeping the original seed42 stage immutable."""
import csv,json,statistics
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from reproduction.textzoom import comprehensive_audit as audit
from reproduction.textzoom import explore70_analysis as checked
from reproduction.textzoom.aq_repeat import ROOT,OUT,JOBS,ORIGINAL,folder,check_sources,status
from reproduction.textzoom.endpoint_suite import folder_for
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.aligned.components import official_components,optimizer_for
from reproduction.textzoom.paired_comparison import intervals

CODES=['Aligned-E1','Domain-L','StageAux-S1','Order-Reverse','Order-Mixed','End-HMH','AQ-Rank','AQ-Shuffle']
NAMES=checked.NAMES

def export(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)

def pause_mapping(statistics):
    # One net word is ~0.04pp over three seeds; ignore only floating-point tie noise.
    return statistics['cer_improved_seeds']!=3 or statistics['word_improvement_pp']<-1e-12

def main():
    check_sources();assert all((folder(c,s)/'completed.json').exists() for c,s in JOBS);status('auditing')
    model,_,_,cfg=official_components();opt,scheduler=optimizer_for(model,cfg,30,130);lrs={}
    for step in range(1,3901):opt.step();scheduler.step();lrs[step]=opt.param_groups[0]['lr']
    # Redirect only new audit output; the frozen trainer and original reports stay untouched.
    original_output=checked.OUT;checked.OUT=OUT
    try:
        audits=[]
        for c,s in JOBS:
            p=folder(c,s);expected=read(folder(c,42)/'config.json')|dict(seed=s,output=str(p));assert read(p/'config.json')==expected
            audits.append(checked.audit_new(c,s,model,cfg,lrs))
    finally:checked.OUT=original_output
    dev=audit.read(ROOT/'reproduction/results/textzoom/comprehensive-audit-20261108/dev-image-features.json');metrics=[];cases={}
    for c in CODES:
        for s in [42,43,44]:
            p=folder(c,s) if c.startswith(('AQ-','End-')) else folder_for(c,s);audit.record(p/'events.jsonl')
            val=[r for r in checked.events(p) if r['event']=='validation']
            for kind,r in [('last',val[-1]),('best',max(val,key=lambda x:x['metrics']['accuracy']))]:
                cp,stat=audit.prediction_cases(p,kind,r['metrics'],dev);cases[c,s,kind]=cp
                metrics.append(dict(code=c,seed=s,kind=kind,epoch=r['epoch'],accuracy=stat['accuracy'],cer=stat['cer'],correct=stat['correct'],edits=stat['edits']))
                if (c,s) in JOBS:
                    save(OUT/f'{c}-seed{s}-{kind}.json',dict(experiment=NAMES[c]+f' seed{s}',seed=s,checkpoint_kind=kind,checkpoint=str(p/(kind+'.pth')),
                        input_protocol='official MSR nativeLR ratio; official SGM paired auxiliary training',normalization='lower_alnum',predictions_file=str(p/f'{kind}-dev-predictions.jsonl'),
                        rows=[dict(dataset='TextZoom/开发集837',condition='lr',**r['metrics'],correct=stat['correct'])],selection='Paired replication; exploratory reused Dev837, fixed Last primary'))
    summary={}
    for kind in ['last','best']:
        summary[kind]=[]
        for c in CODES:
            rows=[r for r in metrics if r['code']==c and r['kind']==kind];item=dict(code=c,n=len(rows),seeds=[r['seed'] for r in rows])
            for key in ['accuracy','cer']:
                vals=[r[key] for r in rows];item[key+'_mean']=statistics.mean(vals);item[key+'_std']=statistics.stdev(vals)
            summary[kind].append(item)
    comparisons=[];paired=[];decomposition=[];training_groups=[]
    for candidate,control in [('AQ-Rank','AQ-Shuffle'),('AQ-Rank','Domain-L'),('AQ-Shuffle','Domain-L')]:
        per=[];edits=[];words=[]
        for seed in [42,43,44]:
            a,b=cases[candidate,seed,'last'],cases[control,seed,'last'];ids=sorted(a);assert a.keys()==b.keys()
            lengths=np.array([a[k]['length'] for k in ids]);de=np.array([b[k]['edits']-a[k]['edits'] for k in ids]);dw=np.array([int(a[k]['correct'])-int(b[k]['correct']) for k in ids]);edits.append(de);words.append(dw)
            new=int((dw==1).sum());lost=int((dw==-1).sum())
            row=dict(seed=seed,word_gain_pp=float(100*dw.mean()),cer_improvement_pp=float(100*de.sum()/lengths.sum()),new_correct=new,lost_correct=lost,
                edit_types={k:sum(b[s]['edit_types'][k]-a[s]['edit_types'][k] for s in ids) for k in ['replace','delete','insert']},mcnemar_exact_p=float(binomtest(new,new+lost,.5).pvalue) if new+lost else 1.)
            per.append(row);paired.append(dict(comparison=candidate+'/'+control,**{k:v for k,v in row.items() if k!='edit_types'},**{k+'_reduction':v for k,v in row['edit_types'].items()}))
            if candidate=='AQ-Rank' and control=='AQ-Shuffle':
                for tag in ['both_correct','corrected','regressed','both_wrong']:
                    subset=[k for k in ids if ('both_correct' if a[k]['correct'] and b[k]['correct'] else 'corrected' if a[k]['correct'] else 'regressed' if b[k]['correct'] else 'both_wrong')==tag]
                    decomposition.append(dict(seed=seed,group=tag,samples=len(subset),net_correct_words=sum(int(a[k]['correct'])-int(b[k]['correct']) for k in subset),edit_reduction=sum(b[k]['edits']-a[k]['edits'] for k in subset)))
                assert sum(r['samples'] for r in decomposition if r['seed']==seed)==837
                assert sum(r['edit_reduction'] for r in decomposition if r['seed']==seed)==int(de.sum())
                assert sum(r['net_correct_words'] for r in decomposition if r['seed']==seed)==int(dw.sum())
        stats=intervals(np.array(edits),np.array(words),lengths,resamples=10000,seed=20261108)
        stats['word_improved_seeds']=int(sum(r['word_gain_pp']>0 for r in per))
        stats['word_paired_sd_pp']=statistics.stdev(r['word_gain_pp'] for r in per);stats['cer_paired_sd_pp']=statistics.stdev(r['cer_improvement_pp'] for r in per)
        comparisons.append(dict(key=candidate+'/'+control,seeds=[42,43,44],per_seed=per,statistics=stats))
    for seed in [42,43,44]:
        x,y=[checked.events(folder(c,seed)) for c in ['AQ-Rank','AQ-Shuffle']]
        assert [r for r in x if r['event']=='train' and r['epoch']==1]==[r for r in y if r['event']=='train' and r['epoch']==1]
        assert [r['metrics'] for r in x if r['event']=='validation'][0]==[r['metrics'] for r in y if r['event']=='validation'][0]
        a,b=[np.load(folder(c,seed)/'quality-trace.npz')['assignments'] for c in ['AQ-Rank','AQ-Shuffle']]
        assert all(np.array_equal(np.bincount(i,minlength=3),np.bincount(j,minlength=3)) for i,j in zip(a,b))
        x,y=[np.load(folder(c,seed)/'quality-trace.npz')['scores'] for c in ['AQ-Rank','AQ-Shuffle']];np.testing.assert_allclose(x[0],y[0],equal_nan=True)
        initial=checked.assign_quality(x[0],seed,2,'rank')
        for label,k in [('initial_hard',0),('initial_medium',1),('initial_easy',2)]:
            mask=initial==k;training_groups.append(dict(seed=seed,group=label,samples=int(mask.sum()),rank_epoch30_training_NLL=float(np.nanmean(x[-1,mask])),shuffle_epoch30_training_NLL=float(np.nanmean(y[-1,mask])),rank_HR_fraction=float((a[1:,mask]==0).mean()),shuffle_HR_fraction=float((b[1:,mask]==0).mean())))
    main=comparisons[0]['statistics'];pause=pause_mapping(main)
    conclusion=f"同种子三次配对：自适应相对等曝光打乱词准变化{main['word_improvement_pp']:+.3f}pp，CER改善{main['cer_improvement_pp']:+.3f}pp，CER改善{main['cer_improved_seeds']}/3种子，词准改善{main['word_improved_seeds']}/3种子。"
    conclusion+=' 按复核前协议，暂停当前“最难→HR”映射的继续开发。' if pause else ' 保留为待独立验证候选，方向一致不是统计显著或泛化证明。'
    conclusion+=' 旧Dev837仍是探索集，本轮不自动追加算法或训练。'
    result=dict(rows=metrics,summary=summary,comparisons=comparisons,conclusion=conclusion,decision=dict(pause_mapping=pause,preregistered_rule=read(OUT/'protocol.json')['decision']),audits=audits,word_edit_decomposition=decomposition,training_groups=training_groups,
        diagnosis='reproduction/results/textzoom/aq-diagnosis/diagnosis.json',original_stage_unchanged=True)
    save(OUT/'comparison.json',result);export('metrics.csv',metrics);export('paired-differences.csv',paired)
    export('word-edit-decomposition.csv',decomposition);export('training-groups.csv',training_groups)
    lines=['# 难度自适应辅助监督：三种子配对复核','',conclusion,'',
        '本轮复用seed42，仅新增Rank/Shuffle各43、44，共4次。算法、源码、初始化、数据、MR、MSR/SGM、主辅0.5/0.5、30轮3900步均不变。教师不存在，部署保持原Tiny。','',
        '## 固定Last结果','','|方法|词准均值±SD %|CER均值±SD %|','|---|---:|---:|']
    for r in summary['last']:lines.append(f"|{NAMES[r['code']]}|{r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}|{r['cer_mean']:.3f} ± {r['cer_std']:.3f}|")
    lines+=['','## 主对照逐种子差值','','正数为自适应改善。','', '|种子|词准变化 pp|CER改善 pp|新增正确|丢失正确|替换减少|删除减少|插入减少|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in comparisons[0]['per_seed']:
        t=r['edit_types'];lines.append(f"|{r['seed']}|{r['word_gain_pp']:+.3f}|{r['cer_improvement_pp']:+.3f}|{r['new_correct']}|{r['lost_correct']}|{t['replace']}|{t['delete']}|{t['insert']}|")
    lines+=['','## 配对不确定性','','|候选/对照|词准变化均值±SD pp|CER改善均值±SD pp|词准种子/图像95%区间|CER种子/图像95%区间|','|---|---:|---:|---|---|']
    for r in comparisons:
        s=r['statistics'];lines.append(f"|{r['key']}|{s['word_improvement_pp']:+.3f} ± {s['word_paired_sd_pp']:.3f}|{s['cer_improvement_pp']:+.3f} ± {s['cer_paired_sd_pp']:.3f}|{[round(v,3) for v in s['crossed_seed_image_ci95']['word']]}|{[round(v,3) for v in s['crossed_seed_image_ci95']['cer']]}|")
    lines+=['','图像条件区间、仅种子t区间和每种子精确McNemar结果均在comparison.json。交叉bootstrap共用图像ID，不把2511次预测当成2511张图；仅3个种子、无场景聚类、历史开发选择偏差仍限制解释。未校正的探索区间不是确认性显著检验。','',
        '## 整词得失与部分字符纠错','','|种子|组别|图数|净正确词|减少编辑数|','|---|---|---:|---:|---:|']
    for r in decomposition:lines.append(f"|{r['seed']}|{r['group']}|{r['samples']}|{r['net_correct_words']}|{r['edit_reduction']}|")
    lines+=['','## 共同初始困难组的训练表现','','|种子|自适应HR曝光占比|自适应末轮训练NLL|打乱末轮训练NLL|','|---|---:|---:|---:|']
    for r in training_groups:
        if r['group']=='initial_hard':lines.append(f"|{r['seed']}|{100*r['rank_HR_fraction']:.1f}%|{r['rank_epoch30_training_NLL']:.4f}|{r['shuffle_epoch30_training_NLL']:.4f}|")
    lines+=['','这是共同首轮训练分数划分的训练样本描述，不是开发表现或逐样本反事实质量效用。完整三组见training-groups.csv。','',
        '## 机制诊断的边界','',
        'seed42的15个净编辑改善中14个来自两模型都没整词认对的261图；训练难度分配实现已验证，但共同初始困难组的LR训练NLL并未优于随机对照。难度最高→HR是一条被检验的规则，不是已证明最优的质量选择。训练16522图与开发837图不重合，不能把训练分配直接附到开发图片。','',
        '主表不使用“当前对照最终错得多”的样本组作为因果证据。逐字符替换/删除/插入可能有最短路径歧义，总编辑数与整词得失更稳健；没有blank后验或对齐路径，不能宣称CTC blank机制。详细原始分组和变化样本见aq-diagnosis目录。','',
        '## 执行与下一步','',
        '四次新增运行通过配置只差seed/output、同种子LR顺序/增强、SGM/CTC更新、3900优化器步、LR和有限梯度、CTC可行性核验。三个种子的两个策略首轮日志/验证相同，随后才按策略分化；所有分配可由上一轮训练分数重放。','',
        '本轮完成预登记复核后停止，不据新结果创造第五种算法。若暂停标志为真，保留完整负结果和双LR/反向参考；若为假，也须先完成独立来源资格和方案锁定才允许新测试评分。ESTR60继续保持未评分，数据场景及预训练资格未完全核清。']
    (OUT/'中文三种子复核.md').write_text('\n'.join(lines)+'\n')
    for p,r in audit.INPUTS.items():assert sha(ROOT/p)==r['sha256'],p
    save(OUT/'evidence-manifest.json',dict(files=audit.INPUTS,all_rechecked_unchanged=True));check_sources();status('complete')
    print(conclusion,flush=True)
    for r in summary['last']:
        if r['code'].startswith('AQ-'):print(r,flush=True)

if __name__=='__main__':main()
