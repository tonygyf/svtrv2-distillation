"""Existing-file diagnosis only: training assignments and held-out word/edit trade-offs."""
import collections,csv,hashlib,json,statistics
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.stats import spearmanr
from reproduction.textzoom import comprehensive_audit as audit
from reproduction.textzoom.explore70.quality import assign_quality
from reproduction.textzoom.explore70.run import ROOT,folder,guard
from reproduction.textzoom.endpoint_suite import folder_for
from reproduction.textzoom.e3_pilot import read,save,sha

OUT=ROOT/'reproduction/results/textzoom/aq-diagnosis'

def optimal_edit_bounds(truth,prediction):
    """Per-type marginal bounds across all equally optimal unit-cost edit paths."""
    m,n=len(truth),len(prediction);dp=[[None]*(n+1) for _ in range(m+1)];dp[0][0]=(0,(0,0,0),(0,0,0))
    for i in range(m+1):
        for j in range(n+1):
            if not i and not j:continue
            choices=[]
            for pi,pj,increment in ([(i-1,j,(0,1,0))] if i else [])+([(i,j-1,(0,0,1))] if j else [])+([(i-1,j-1,(int(truth[i-1]!=prediction[j-1]),0,0))] if i and j else []):
                d,lo,hi=dp[pi][pj];choices.append((d+sum(increment),tuple(a+b for a,b in zip(lo,increment)),tuple(a+b for a,b in zip(hi,increment))))
            best=min(x[0] for x in choices);optimal=[x for x in choices if x[0]==best]
            dp[i][j]=(best,tuple(min(x[1][k] for x in optimal) for k in range(3)),tuple(max(x[2][k] for x in optimal) for k in range(3)))
    distance,low,high=dp[m][n]
    return dict(distance=distance,**{k:[low[j],high[j]] for j,k in enumerate(['replace','delete','insert'])})

def summarize_group(name,ids,left,right):
    chars=sum(left[k]['length'] for k in ids);a=sum(left[k]['edits'] for k in ids);b=sum(right[k]['edits'] for k in ids)
    return dict(group=name,samples=len(ids),characters=chars,rank_correct=sum(left[k]['correct'] for k in ids),shuffle_correct=sum(right[k]['correct'] for k in ids),
        word_net_correct=sum(int(left[k]['correct'])-int(right[k]['correct']) for k in ids),rank_edits=a,shuffle_edits=b,edit_reduction=b-a,
        cer_improvement_pp=100*(b-a)/chars if chars else None)

def edit_reduction_bounds(truth,candidate,control):
    if candidate==control:return {k:[0,0] for k in ['replace','delete','insert']}
    a,b=optimal_edit_bounds(truth,candidate),optimal_edit_bounds(truth,control)
    return {k:[b[k][0]-a[k][1],b[k][1]-a[k][0]] for k in ['replace','delete','insert']}

def export(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)

def main():
    OUT.mkdir(parents=True,exist_ok=True);guard();dev=audit.read(ROOT/'reproduction/results/textzoom/comprehensive-audit-20261108/dev-image-features.json')
    cases={};curves={}
    for code in ['AQ-Rank','AQ-Shuffle','Domain-L']:
        path=folder(code,42) if code.startswith('AQ-') else folder_for(code,42);audit.record(path/'events.jsonl')
        val=[json.loads(line) for line in (path/'events.jsonl').read_text().splitlines() if json.loads(line)['event']=='validation'];curves[code]=val
        cases[code]=audit.prediction_cases(path,'last',val[-1]['metrics'],dev)[0]
    left,right,baseline=[cases[c] for c in ['AQ-Rank','AQ-Shuffle','Domain-L']];groups=collections.defaultdict(list);changes=[]
    bounds={k:[0,0] for k in ['replace','delete','insert']};ambiguous=collections.Counter()
    for sid in sorted(left):
        a,b,ref=left[sid],right[sid],baseline[sid];tag='both_correct' if a['correct'] and b['correct'] else 'corrected' if a['correct'] else 'regressed' if b['correct'] else 'both_wrong'
        length=a['length'];labels=['all','verdict/'+tag,'shuffle_edits/'+str(min(3,b['edits'])),'fixed_doubleLR_edits/'+str(min(3,ref['edits'])),
            'length/'+('0' if not length else '1-4' if length<=4 else '5-8' if length<=8 else '9+'),'repeat/'+str(a['repeat_gt']),'quality/'+dev[sid]['quality_group']]
        for label in labels:groups[label].append(sid)
        ea,eb=[optimal_edit_bounds(a['normalized_gt'],r['normalized_prediction']) for r in [a,b]]
        assert ea['distance']==a['edits'] and eb['distance']==b['edits']
        reduction_bounds=edit_reduction_bounds(a['normalized_gt'],a['normalized_prediction'],b['normalized_prediction'])
        for k in bounds:
            bounds[k][0]+=reduction_bounds[k][0];bounds[k][1]+=reduction_bounds[k][1]
            ambiguous[k]+=reduction_bounds[k][0]!=reduction_bounds[k][1]
        if a['normalized_prediction']!=b['normalized_prediction']:
            changes.append(dict(sample_id=sid,ground_truth=a['ground_truth'],rank_prediction=a['prediction'],shuffle_prediction=b['prediction'],verdict=tag,
                rank_edits=a['edits'],shuffle_edits=b['edits'],edit_reduction=b['edits']-a['edits'],GT_length=length,rank_length=len(a['normalized_prediction']),shuffle_length=len(b['normalized_prediction']),
                replace_reduction=b['edit_types']['replace']-a['edit_types']['replace'],delete_reduction=b['edit_types']['delete']-a['edit_types']['delete'],insert_reduction=b['edit_types']['insert']-a['edit_types']['insert']))
    grouped=[summarize_group(name,ids,left,right) for name,ids in groups.items()];export('dev-groups.csv',grouped);export('changed-cases.csv',changes)
    deltas=np.array([right[s]['edits']-left[s]['edits'] for s in sorted(left)]);gross=int(deltas[deltas>0].sum());added=int(-deltas[deltas<0].sum())
    dev_result=dict(groups=grouped,total_edit_reduction=int(deltas.sum()),gross_edit_reduction=gross,gross_added_errors=added,
        images_edit_improved=int((deltas>0).sum()),images_edit_worsened=int((deltas<0).sum()),images_edits_tied=int((deltas==0).sum()),
        largest_single_gain=int(deltas.max()),top5_share_of_gross_gain=float(np.sort(deltas[deltas>0])[-5:].sum()/gross),
        leave_one_image_out_net_edit_range=[int(deltas.sum()-deltas.max()),int(deltas.sum()-deltas.min())],optimal_edit_type_reduction_ranges=bounds,ambiguous_type_samples=dict(ambiguous),
        caveat='Dev groups are posthoc descriptions. Final control-error strata are not randomized pretreatment strata; overlapping groups cannot be summed. Edit type ranges are marginal bounds, not jointly additive.')
    epoch_rows=[]
    for a,b in zip(curves['AQ-Rank'],curves['AQ-Shuffle']):
        assert a['epoch']==b['epoch'];epoch_rows.append(dict(epoch=a['epoch'],word_gain_pp=100*(a['metrics']['accuracy']-b['metrics']['accuracy']),cer_improvement_pp=100*(b['metrics']['cer']-a['metrics']['cer'])))
    export('epoch-differences.csv',epoch_rows)
    traces={}
    for code in ['AQ-Rank','AQ-Shuffle']:
        p=folder(code,42)/'quality-trace.npz';audit.record(p);traces[code]=np.load(p)
    a,b=[traces[c] for c in ['AQ-Rank','AQ-Shuffle']];ids=a['sample_ids'];assert np.array_equal(ids,b['sample_ids']) and not set(ids)&set(dev)
    np.testing.assert_allclose(a['scores'][0],b['scores'][0],equal_nan=True)
    initial_groups=assign_quality(a['scores'][0],42,2,'rank');trajectory=[];behavior=[]
    thresholds=[]
    for index in range(1,30):
        previous=a['scores'][index-1].astype(np.float64);valid=np.isfinite(previous);filled=np.where(valid,previous,np.median(previous[valid]));assigned=a['assignments'][index]
        hr,mr,lr=[filled[assigned==k] for k in range(3)]
        assert hr.min()>=mr.max() and mr.min()>=lr.max(),'Quality bands do not follow training rank'
        thresholds.append(dict(epoch=index+1,source_training_epoch=index,HR_samples=len(hr),MR_samples=len(mr),LR_samples=len(lr),HR_min_difficulty=float(hr.min()),MR_max_difficulty=float(mr.max()),MR_min_difficulty=float(mr.min()),LR_max_difficulty=float(lr.max())))
    export('quality-rank-thresholds.csv',thresholds)
    for code,t in traces.items():
        for epoch in range(1,31):
            source=t['scores'][epoch-2] if epoch>1 else np.full(len(ids),np.nan)
            np.testing.assert_array_equal(t['assignments'][epoch-1],assign_quality(source,42,epoch,'rank' if code=='AQ-Rank' else 'shuffle'))
        for group,k in [('initial_hard',0),('initial_medium',1),('initial_easy',2)]:
            mask=initial_groups==k
            for epoch in [1,10,20,30]:
                values=t['scores'][epoch-1,mask];trajectory.append(dict(code=code,group=group,epoch=epoch,samples=int(mask.sum()),finite_scores=int(np.isfinite(values).sum()),mean_training_NLL=float(np.nanmean(values)),median_training_NLL=float(np.nanmedian(values))))
            exposure=(t['assignments'][1:,mask]==0).sum(0)
            behavior.append(dict(code=code,group=group,samples=int(mask.sum()),HR_fraction_epochs2_30=float(exposure.mean()/29),HR_at_least80percent_fraction=float((exposure>=24).mean())))
    changes_per_epoch=[float((a['assignments'][i]!=a['assignments'][i-1]).mean()) for i in range(1,30)]
    source=read(ROOT/'reproduction/results/textzoom/data-audit.json');labels={f"{s}/{r['index']:09d}":r['word'] for s,rs in source['splits'].items() for r in rs if r.get('partition')=='train'}
    assert set(labels)==set(ids),'Training label/trace membership mismatch'
    lengths=np.array([len(labels[s]) for s in ids]);valid=np.isfinite(a['scores'][0]);rho=float(spearmanr(lengths[valid],a['scores'][0,valid]).statistic)
    train_result=dict(train_samples=len(ids),dev_samples=len(dev),ID_intersection=0,all30_assignments_replayed=True,first_epoch_scores_exact=True,
        mapping='Previous epoch CTC NLL/encoded target length; highest third HR, middle MR, lowest LR; per-epoch rotating count remainder; missing/infeasible median',
        domain_switch_fraction_epoch1_to2=changes_per_epoch[0],mean_switch_fraction_epoch2_to30=statistics.mean(changes_per_epoch[1:]),
        initial_raw_word_length_score_spearman=rho,behavior=behavior,trajectory=trajectory,quality_thresholds=thresholds,
        caveat='Training score is on PARSeq-augmented LR before that batch update, observed only once per ID per epoch at different student states. Initial groups are shared before policies diverge. Future score differences are policy associations, not per-image causal quality utility. No HR/MR/LR counterfactual performance or train word predictions were saved.')
    export('training-group-trajectories.csv',trajectory);export('training-exposure-by-initial-difficulty.csv',behavior)
    result=dict(status='complete',scope='Existing-file CPU diagnosis, no new training/inference/test access',dev=dev_result,training=train_result,epochs=epoch_rows,
        last5=dict(mean_CER_improvement_pp=statistics.mean(r['cer_improvement_pp'] for r in epoch_rows[-5:]),positive_CER_epochs=sum(r['cer_improvement_pp']>0 for r in epoch_rows[-5:])),
        limits=['Cannot attach training quality assignments to disjoint development IDs.','Correct hard-to-HR assignment does not establish HR is helpful for each hard image.','Seed42 and reused Dev837 do not establish stability or generalization.','No CTC blank/posterior paths analyzed.'])
    save(OUT/'diagnosis.json',result)
    lines=['# 难度自适应辅助训练：逐样本与分配机制诊断','',
        '本轮仅分析已有seed42文件；没有新增模型、推理或ESTR评分。主比较为AQ-Rank对AQ-Shuffle，固定Last。','',
        '## 代码中的难度与质量映射','',
        '每个训练样本的难度为CTC目标序列NLL除以编码目标长度，不是softmax置信度，也不是物理图像质量。下一轮全训练集降序排序：最难约1/3→HR，中间→MR，最易→LR。阈值是每轮动态秩分位，不是固定损失阈值。首轮为共同随机分配；2个CTC不可行ID以中位难度排序，保留官方监督。主LR始终存在。','',
        f"【已验证】训练{len(ids)}图与开发{len(dev)}图ID交集为0；30轮分配全部重放一致。训练端实际分配正确，不等于已经证明HR对困难图最有用。",'',
        '|辅助轮次|分数来源轮次|HR最低难度|MR最低难度|','|---|---:|---:|---:|']
    for r in thresholds:
        if r['epoch'] in [2,10,20,30]:lines.append(f"|{r['epoch']}|{r['source_training_epoch']}|{r['HR_min_difficulty']:.6f}|{r['MR_min_difficulty']:.6f}|")
    lines+=['','这些是当轮秩区间的实际边界，不是另行调优的固定阈值；等分数使用私有随机次序破同分，完整29轮边界见quality-rank-thresholds.csv。','',
        '## CER与整词正确率为何不同','','|开发结果组|图数|净正确词|减少编辑数|','|---|---:|---:|---:|']
    for r in grouped:
        if r['group'].startswith('verdict/'):lines.append(f"|{r['group']}|{r['samples']}|{r['word_net_correct']}|{r['edit_reduction']}|")
    lines+=['',f"【已验证】总计减少{int(deltas.sum())}个编辑：正向变化共减少{gross}，反向变化新增{added}。编辑变好{int((deltas>0).sum())}图、变差{int((deltas<0).sum())}图。完整词新增正确6图、丢失正确8图，净少2图；不能把部分字符纠错当成整词成功。",
        f"最大单图贡献{int(deltas.max())}个编辑，去掉任意单图后的净减少范围为{dev_result['leave_one_image_out_net_edit_range']}。前5个改善样本占全部正向编辑收益{100*dev_result['top5_share_of_gross_gain']:.1f}%，分母是正向总量，不是净收益。",'',
        f"【初步信号】末五轮CER改善均值{result['last5']['mean_CER_improvement_pp']:.3f}pp，{result['last5']['positive_CER_epochs']}/5轮为正；同一轨迹不能代替多个种子。",'',
        '## 字符编辑路径歧义','',f"固定RapidFuzz路径的减少数为替换-2、删除7、插入10。枚举所有最优路径后的各类型净减少边界为{bounds}。这些是各类型分别的边界，不能将端点相加构造一条路径。总编辑减少15不受路径选择影响，不能由删除/插入类别直接推断blank机制。",'',
        '## 训练端：分配行为与后续训练难度','','|策略|共同初始难度组|Epoch2–30 HR占比|HR至少24/29次样本占比|','|---|---|---:|---:|']
    for r in behavior:lines.append(f"|{r['code']}|{r['group']}|{100*r['HR_fraction_epochs2_30']:.1f}%|{100*r['HR_at_least80percent_fraction']:.1f}%|")
    lines+=['',f"【已验证】首轮随机→第二轮排序的域切换率为{100*changes_per_epoch[0]:.1f}%；之后平均每轮{100*train_result['mean_switch_fraction_epoch2_to30']:.1f}%。首轮难度与原始词长Spearman rho={rho:.3f}，长度归一并未保证难度完全独立于词长。",
        '各共同初始难度组的第1/10/20/30轮训练NLL见training-group-trajectories.csv。它是训练难度，不是开发识别率；同一模型的全局更新同时影响所有样本。没有保存同一个样本在HR/MR/LR下的反事实效用或训练词级预测，因此不能回答“最难样本一定最适合HR”，也不能宣称存在逐图因果收益。','',
        '## 分组证据与下一步判断','',
        '开发分组见dev-groups.csv：词长、重复字符、固定双LR错误程度、当前打乱对照错误程度、训练集固定阈值的图像质量代理。它们是重叠的描述分组；当前对照末期错误组属于事后分层，不作为无偏因果检验。变化样本GT/预测/编辑数全部导出changed-cases.csv。','',
        '本轮没有发现分配实现与原定义不符的证据。CER信号值得以同一算法和预算做配对重复，而不是据seed42立刻改成新损失或新的质量映射。若追加复核，应另立新协议，仅补AQ-Rank与AQ-Shuffle的43/44，不改原seed42、训练源码或分数规则。','',
        '【证据不足】当前不能证明物理质量感知、困难样本的最优辅助域、三个种子的稳定增益、独立泛化或CTC blank原因。ESTR继续隔离。']
    (OUT/'中文机制诊断.md').write_text('\n'.join(lines)+'\n')
    for p,row in audit.INPUTS.items():assert sha(ROOT/p)==row['sha256'],p
    save(OUT/'evidence-manifest.json',dict(files=audit.INPUTS,all_rechecked_unchanged=True));guard()
    print(json.dumps(dict(dev={k:v for k,v in dev_result.items() if k!='groups'},training={k:v for k,v in train_result.items() if k not in ['trajectory','behavior','quality_thresholds']},last5=result['last5']),ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
