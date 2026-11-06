"""Fixed Last APCRD ablations, paired uncertainty and error redistribution."""
import csv
import gzip
import hashlib
import json
import statistics
import torch
from collections import Counter
from pathlib import Path
from rapidfuzz.distance import Levenshtein
from reproduction.textzoom.paired_comparison import paired_arrays,intervals,normalize,local,read,save
from reproduction.textzoom.e3_pilot import sha

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reproduction/results/textzoom/apcrd-attribution'
CODES=['APCRD-E1','APCRD-E3B','APCRD-Schedule','APCRD-Cap','APCRD-Full']
LABELS=dict(zip(CODES,['E1统一入口','E3-B统一入口','仅渐进调度','调度+范数限制','完整APCRD']))
CONTRASTS=[('APCRD-Schedule','APCRD-E3B'),('APCRD-Cap','APCRD-Schedule'),('APCRD-Full','APCRD-Cap'),('APCRD-Full','APCRD-Schedule'),('APCRD-Full','APCRD-E1'),('APCRD-Full','APCRD-E3B')]

def cases(report):
    p=local(report);meta=read(p);rows={}
    for source in p.parent.glob(meta['predictions_glob']):
        for row in map(json.loads,source.read_text().splitlines()):
            key=row['sample_id'];assert key not in rows
            gt,pred=normalize(row['ground_truth']),normalize(row['prediction'])
            ops=Levenshtein.editops(gt,pred);counts=Counter(op.tag for op in ops)
            rows[key]={'gt':gt,'pred':pred,'edits':len(ops),'correct':gt==pred,'replace':counts['replace'],'insert':counts['insert'],'delete':counts['delete']}
    assert len(rows)==837
    return rows

def error_comparison(a,b,seed,teacher=None):
    assert a.keys()==b.keys() and all(a[k]['gt']==b[k]['gt'] for k in a)
    groups={};strata={};teacher_groups={};confusion=Counter();examples=[]
    for key in sorted(a):
        x,y=a[key],b[key];delta=y['edits']-x['edits']
        tag=('new_correct' if x['correct'] else 'lost_correct') if x['correct']!=y['correct'] else ('both_correct' if x['correct'] else 'both_wrong')
        group=groups.setdefault(tag,{'images':0,'edits_saved':0,'baseline_edits':0,'candidate_edits':0})
        group['images']+=1;group['edits_saved']+=delta;group['baseline_edits']+=y['edits'];group['candidate_edits']+=x['edits']
        if teacher is not None:
            t=teacher[key];assert normalize(t['ground_truth'])==x['gt']
            reliability=('correct' if t['teacher_correct'] else 'wrong')+('/confidence>=0.9' if t['teacher_confidence']>=.9 else '/confidence<0.9')
            cell=teacher_groups.setdefault(reliability,{'images':0,'characters':0,'edits_saved':0,'new_correct':0,'lost_correct':0})
            cell['images']+=1;cell['characters']+=len(x['gt']);cell['edits_saved']+=delta;cell['new_correct']+=tag=='new_correct';cell['lost_correct']+=tag=='lost_correct'
        length='0-4' if len(x['gt'])<=4 else '5-8' if len(x['gt'])<=8 else '9+'
        difficulty='correct' if y['edits']==0 else 'one_edit' if y['edits']==1 else 'multiple_edits'
        bucket=strata.setdefault(length+'/'+difficulty,{'images':0,'characters':0,'edits_saved':0,'new_correct':0,'lost_correct':0})
        bucket['images']+=1;bucket['characters']+=len(x['gt']);bucket['edits_saved']+=delta;bucket['new_correct']+=tag=='new_correct';bucket['lost_correct']+=tag=='lost_correct'
        for sign,row in [(1,y),(-1,x)]:
            for op in Levenshtein.editops(row['gt'],row['pred']):
                src=row['gt'][op.src_pos] if op.tag!='insert' else '∅';dst=row['pred'][op.dest_pos] if op.tag!='delete' else '∅'
                confusion[(op.tag,src,dst)]+=sign
        if x['pred']!=y['pred']:examples.append({'seed':seed,'sample_id':key,'gt':x['gt'],'baseline_prediction':y['pred'],'candidate_prediction':x['pred'],'edits_saved':delta,'group':tag})
    counts={k:sum(v[k] for v in b.values())-sum(v[k] for v in a.values()) for k in ['replace','insert','delete']}
    return {'seed':seed,'word_groups':groups,'strata':strata,'teacher_groups':teacher_groups,'edit_operation_reductions':counts,'confusion_reductions':[{'operation':k[0],'gt':k[1],'predicted':k[2],'reduction':v} for k,v in sorted(confusion.items(),key=lambda x:-abs(x[1])) if v]},examples

def main():
    data=read(OUT/'summary.json');runs=data['runs'];assert len(runs)==15
    seeds=[42,43,44];lookup={(r['code'],r['seed']):r for r in runs};aggregate=[];comparisons=[];errors=[];examples=[]
    for code in CODES:
        group=[lookup[code,s] for s in seeds];row={'code':code,'label':LABELS[code],'n':3,'seeds':seeds}
        for metric in ['accuracy','cer']:
            values=[r['last_'+metric+'_percent'] for r in group];row[metric+'_mean']=statistics.mean(values);row[metric+'_std']=statistics.stdev(values)
        aggregate.append(row)
    teacher={r['sample_id']:r for r in map(json.loads,(ROOT/'reproduction/runs/textzoom-e3/diagnostics/dev-reliability.jsonl').read_text().splitlines())};assert len(teacher)==837
    for candidate,baseline in CONTRASTS:
        comparison={'candidate':candidate,'baseline':baseline,'seeds':seeds,**intervals(*paired_arrays([lookup[candidate,s]['reports']['last'] for s in seeds],[lookup[baseline,s]['reports']['last'] for s in seeds]))}
        comparisons.append(comparison);details=[]
        for seed in seeds:
            entry,sample=error_comparison(cases(lookup[candidate,seed]['reports']['last']),cases(lookup[baseline,seed]['reports']['last']),seed,teacher)
            details.append(entry)
            if candidate=='APCRD-Full' and baseline in ['APCRD-E1','APCRD-E3B']:
                examples.extend(dict(r,candidate=candidate,baseline=baseline) for r in sample)
        errors.append({'candidate':candidate,'baseline':baseline,'per_seed':details})
    historic=read(ROOT/'reproduction/results/textzoom/fd-five/summary.json')['runs'];historic_lookup={(r['code'],r['seed']):r for r in historic}
    reproduction=[]
    for code,old in [('APCRD-E1','E1'),('APCRD-E3B','E3-B')]:
        for seed in seeds:
            new=lookup[code,seed];prior=historic_lookup[old,seed]
            left=torch.load(local(new['folder'])/'last.pth',map_location='cpu',weights_only=False);right=torch.load(local(prior['folder'])/'last.pth',map_location='cpu',weights_only=False)
            weights_exact=all(torch.equal(v,right['state_dict'][k]) for k,v in left['state_dict'].items())
            optimizer_exact=all(torch.equal(v,right['optimizer']['state'][k][name]) if torch.is_tensor(v) else v==right['optimizer']['state'][k][name] for k,row in left['optimizer']['state'].items() for name,v in row.items())
            reproduction.append({'code':code,'seed':seed,'accuracy_change_pp':new['last_accuracy_percent']-prior['last_accuracy_percent'],'cer_change_pp':new['last_cer_percent']-prior['last_cer_percent'],'final_weights_exact':weights_exact,'optimizer_state_exact':optimizer_exact})
            del left,right
    consistency=[]
    for seed in seeds:
        base=lookup['APCRD-E1',seed];basefolder=local(base['folder']);bevents=[json.loads(x) for x in (basefolder/'events.jsonl').read_text().splitlines()]
        bval=[r for r in bevents if r['event']=='validation'];btrain={r['step']:r['ctc_loss'] for r in bevents if r['event']=='train' and r['step']<=650};brng=[r['cuda_rng_sha256'] for r in bevents if r['event']=='phase'];bsnap=read(basefolder/'completed.json')['boundary_hashes']['5']
        for code in CODES[1:]:
            run=lookup[code,seed];folder=local(run['folder']);events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
            assert run['data_order_sha256']==base['data_order_sha256'] and run['initial_sha256']==base['initial_sha256']
            rng=[r['cuda_rng_sha256'] for r in events if r['event']=='phase'];assert rng==brng,'Student dropout RNG differs'
            entry={'seed':seed,'code':code,'same_all_30_epoch_data_order':True,'same_all_30_epoch_cuda_rng':True,'same_initialization':True}
            if code not in ['APCRD-E3B']:
                train={r['step']:r['ctc_loss'] for r in events if r['event']=='train' and r['step']<=650};dif=[k for k in train if train[k]!=btrain[k]];val=[r for r in events if r['event']=='validation']
                entry.update(first_logged_warmup_ctc_difference_step=dif[0] if dif else None,warmup_dev_accuracy_exact=all(a['metrics']['accuracy']==b['metrics']['accuracy'] for a,b in zip(val[:5],bval[:5])),warmup_epoch5_weights_exact=read(folder/'completed.json')['boundary_hashes']['5']==bsnap)
            consistency.append(entry)
    phase_endpoints=[];gradient_summary=[]
    for code in CODES:
        validations=[];hold=[]
        for seed in seeds:
            records=[json.loads(x) for x in (local(lookup[code,seed]['folder'])/'events.jsonl').read_text().splitlines()]
            validations.append({r['epoch']:r['metrics'] for r in records if r['event']=='validation'})
            hold.extend(r for r in records if r['event']=='train' and 16<=r['epoch']<=25)
        for epoch in [5,15,25,30]:
            phase_endpoints.append({'code':code,'epoch':epoch,'n':3,'cer_mean':100*statistics.mean(r[epoch]['cer'] for r in validations),'accuracy_mean':100*statistics.mean(r[epoch]['accuracy'] for r in validations)})
        gradient_summary.append({'code':code,'scope':'epochs16-25, same 10-step logging interval, descriptive','ctc_grad_norm':statistics.mean(r['ctc_grad_norm'] for r in hold),'kd_grad_norm':statistics.mean(r['kd_grad_norm'] for r in hold),'effective_kd_scale':statistics.mean(r['effective_kd_scale'] for r in hold),'conflict_fraction':statistics.mean(r['gradient_conflict'] for r in hold),'cap_active_fraction':statistics.mean(r['gradient_balance']<1 for r in hold)})
    result={'status':'complete','aggregate':aggregate,'comparisons':comparisons,'historical_baseline_reproduction':reproduction,'consistency':consistency,'phase_endpoints':phase_endpoints,'gradient_summary':gradient_summary,'seeds':seeds,'formal_new_runs':15,'test_evaluated':False,'limitations':['All comparisons reuse the same837 development images. No independent generalization or novelty claim.','Three seeds and six exploratory contrasts, without multiplicity correction, are descriptive.','CUDA CTC backward lacks a strict deterministic implementation; exact numerical repeatability is audited separately.','Schedule changes include the five-epoch warmup and late decay; they are one prespecified schedule, not four separate causal modules.','Edit-operation counts use one optimal Levenshtein alignment; ambiguous alignments need not be linguistically unique.']}
    save(OUT/'analysis.json',result);save(OUT/'error-analysis.json',{'comparisons':errors})
    with (OUT/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,list(aggregate[0]),lineterminator='\n');writer.writeheader();writer.writerows(aggregate)
    with (OUT/'error-cases.jsonl').open('w') as f:
        for row in examples:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    lines=['# APCRD统一入口三种子归因比较','','固定种子42/43/44，五策略各30轮3900步；全部Student真实LR，冻结原始Tiny教师HR。对照使用本轮统一入口，不直接用历史单次结果归因。','','|方法|词准均值±SD %|CER均值±SD %|','|---|---:|---:|']
    for r in aggregate:lines.append(f"|{r['label']}|{r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}|{r['cer_mean']:.3f} ± {r['cer_std']:.3f}|")
    lines+=['','|候选 对比 对照|CER改善 pp|词准改善 pp|CER改善种子数|跨种子/图像95% CER区间|','|---|---:|---:|---:|---|']
    for r in comparisons:lines.append(f"|{LABELS[r['candidate']]} vs {LABELS[r['baseline']]}|{r['cer_improvement_pp']:+.3f}|{r['word_improvement_pp']:+.3f}|{r['cer_improved_seeds']}/3|{r['crossed_seed_image_ci95']['cer']}|")
    lines+=['','|方法|Epoch5 CER|Epoch15 CER|Epoch25 CER|Epoch30 CER|','|---|---:|---:|---:|---:|']
    for code in CODES:
        values=[next(r['cer_mean'] for r in phase_endpoints if r['code']==code and r['epoch']==epoch) for epoch in [5,15,25,30]]
        lines.append('|'+LABELS[code]+'|'+'|'.join(f'{v:.3f}' for v in values)+'|')
    lines+=['','阶段端点只描述训练轨迹，不用于事后选checkpoint，也不能把LR与训练时长的变化排除后单独归因。梯度范数、冲突比例及范数限制激活比例见analysis.json的gradient_summary。']
    lines+=['','正值表示改善；Last为固定预算主结果，Best仅按开发词准选择并单独保留。没有根据测试调参，没有条件追加赢家种子。','', '逐样本新增/丢失正确、仍错误样本的字符损失、词长与原始错误数分层、教师正确性×置信度≥0.9固定分组、替换/插入/删除及混淆变化见 error-analysis.json；原始纠错样本见 error-cases.jsonl。','历史E1/E3-B重现差异和预热逐比特一致性见 analysis.json。确定性诊断不等于已经证明历史step540分叉的唯一原因。','',*['- '+s for s in result['limitations']]]
    (OUT/'APCRD三种子归因结果.md').write_text('\n'.join(lines)+'\n')
    files=[p for r in runs for p in [local(r['folder'])/n for n in ['config.json','events.jsonl','completed.json']]]+list(OUT.glob('*-dev-predictions.jsonl'))
    evidence={str(p.relative_to(ROOT)):p.read_text() for p in files};archive=OUT/'exact-evidence.json.gz';archive.write_bytes(gzip.compress(json.dumps(evidence,ensure_ascii=False).encode(),mtime=0));save(OUT/'evidence-manifest.json',{'archive_sha256':sha(archive),'files':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in evidence.items()}})
    print('ATTRIBUTION_ANALYSIS',aggregate,flush=True)

if __name__=='__main__':main()
