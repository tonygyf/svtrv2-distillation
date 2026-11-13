"""One pilot and existing evidence; no new inference, training or threshold fit."""
import csv
import gzip
import json
from collections import Counter
from rapidfuzz.distance import Levenshtein
import numpy as np
from reproduction.analysis.error_attribution import cases as historical_cases,probes,edit_detail,delta_rows
from reproduction.textzoom.data import normalize
from reproduction.textzoom.e3_pilot import read,save
from reproduction.textzoom.conditional_kd.run import ROOT,OUT,RUN,CODE,guard,events


def csv_file(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)


def existing_evidence():
    grouped=[];characters=[];all_errors=[]
    for dataset in ['dev','estr']:
        for size in ['Base','Tiny']:
            code='KD-Reverse-'+size
            teacher=probes(dataset,'Teacher-'+size.lower(),None,'hr' if dataset=='dev' else 'native')
            for seed in [42,43,44]:
                a,b=historical_cases(dataset,code,seed),historical_cases(dataset,'Order-Reverse',seed)
                def teacher_group(k):
                    p,g=normalize(teacher[k]['prediction']),a[k]['gt']
                    return 'correct' if p==g else 'wrong-shorter' if len(p)<len(g) else 'wrong-longer' if len(p)>len(g) else 'wrong-equal-length'
                for name,select in [('GT length',lambda k:a[k]['length_bin']),('teacher output',teacher_group)]:
                    for value in sorted({select(k) for k in a}):
                        keys=[k for k in a if select(k)==value]
                        grouped.append(dict(dataset=dataset,code=code,seed=seed,stratum=name,value=value,
                            **delta_rows({k:a[k] for k in keys},{k:b[k] for k in keys})))
                ca,cb=Counter(),Counter()
                for k in a:
                    for counter,r in [(ca,a[k]),(cb,b[k])]:
                        for event in r['deletion_events']:
                            for kind,key in [('character',event['character']),('position',event['position']),('repeated',str(event['repeated']))]:counter[kind,key]+=1
                for kind,key in sorted(ca.keys()|cb.keys()):
                    characters.append(dict(dataset=dataset,code=code,seed=seed,kind=kind,value=key,kd_deletions=ca[kind,key],reverse_deletions=cb[kind,key],deletion_change=ca[kind,key]-cb[kind,key]))
                error_counts=[]
                for values in [a,b]:
                    counts=Counter()
                    for r in values.values():
                        for op in Levenshtein.editops(r['gt'],r['pred']):
                            gt=r['gt'][op.src_pos] if op.tag!='insert' else ''
                            pred=r['pred'][op.dest_pos] if op.tag!='delete' else ''
                            position='first' if op.src_pos==0 else 'last' if op.src_pos>=len(r['gt'])-1 else 'middle'
                            counts[op.tag,gt,pred,position]+=1
                    error_counts.append(counts)
                for key in sorted(error_counts[0].keys()|error_counts[1].keys()):
                    kind,gt,pred,position=key
                    all_errors.append(dict(dataset=dataset,code=code,seed=seed,kind=kind,gt_character=gt,predicted_character=pred,position=position,
                        kd_count=error_counts[0][key],reverse_count=error_counts[1][key],change=error_counts[0][key]-error_counts[1][key]))
    save(OUT/'existing-evidence.json',dict(status='complete',no_new_inference=True,groups=grouped,
        limits='Posthoc description on exposed datasets; group effects do not identify a causal or online selection rule; character positions use one optimal edit alignment.'))
    csv_file('existing-length-teacher-groups.csv',grouped);csv_file('existing-character-deletions.csv',characters);csv_file('existing-character-errors.csv',all_errors)


def candidate_cases():
    result={}
    for r in map(json.loads,(RUN/'last-dev-predictions.jsonl').read_text().splitlines()):
        gt,pred=normalize(r['ground_truth']),normalize(r['prediction'])
        detail=edit_detail(gt,pred)
        assert r['correct']==(gt==pred) and r['edits']==sum(detail[k] for k in ['substitutions','deletions','insertions'])
        result[r['sample_id']]=dict(r,gt=gt,pred=pred,gt_length=len(gt),pred_length=len(pred),length_ratio=len(pred)/len(gt) if gt else None,**detail)
    assert len(result)==837
    return result


def main():
    guard()
    if not (OUT/'existing-character-errors.csv').exists():existing_evidence()
    cfg=read(RUN/'config.json');ev=events(RUN/'events.jsonl');epochs=[r for r in ev if r['event']=='transfer_epoch']
    old=ROOT/'reproduction/runs/textzoom-base-curriculum/KD-Reverse-Base-seed42'
    oldcfg=read(old/'config.json');oldev=events(old/'events.jsonl')
    for key in ['student_initial_sha256','teacher_initial_sha256','official_loss','official_optimizer','official_scheduler','effective_peak_lr','mr_fraction','batch_size','epochs','train_samples','dev_samples','primary_supervised_weight','auxiliary_supervised_weight']:
        assert cfg[key]==oldcfg[key],key
    for key in ['samples','sample_order_sha256','augmented_input_sha256','auxiliary_input_sha256','infeasible_ids','auxiliary_domain_counts']:
        assert [r[key] for r in epochs]==[r[key] for r in oldev if r['event']=='transfer_epoch'],key
    assert [r['lr'] for r in ev if r['event']=='train']==[r['lr'] for r in oldev if r['event']=='train']
    assert len(epochs)==30
    data={CODE:candidate_cases(),'Order-Reverse':historical_cases('dev','Order-Reverse',42),'KD-Reverse-Base':historical_cases('dev','KD-Reverse-Base',42)}
    metrics=[]
    for code,values in data.items():
        samples=len(values);chars=sum(r['gt_length'] for r in values.values());assert chars==4303
        metrics.append(dict(code=code,seed=42,accuracy=100*sum(r['correct'] for r in values.values())/samples,cer=100*sum(r['edits'] for r in values.values())/chars,
            predicted_characters=sum(r['pred_length'] for r in values.values()),**{k:sum(r[k] for r in values.values()) for k in ['substitutions','deletions','insertions']}))
    pairs=[];error_rows=[];rng=np.random.default_rng(20261113)
    for control in ['Order-Reverse','KD-Reverse-Base']:
        a,b=data[CODE],data[control];keys=sorted(a)
        edits=np.array([b[k]['edits']-a[k]['edits'] for k in keys]);words=np.array([int(a[k]['correct'])-int(b[k]['correct']) for k in keys]);lengths=np.array([a[k]['gt_length'] for k in keys])
        samples=[]
        for _ in range(100):
            indices=rng.integers(len(keys),size=(100,len(keys)))
            samples.append(np.stack([100*edits[indices].sum(1)/lengths[indices].sum(1),100*words[indices].mean(1)],axis=1))
        ci=np.quantile(np.concatenate(samples),[.025,.975],axis=0)
        pairs.append(dict(control=control,**delta_rows(a,b),conditional_image_ci95=dict(cer=ci[:,0].tolist(),word=ci[:,1].tolist())))
        for k in keys:
            if a[k]['correct'] and b[k]['correct']:continue
            error_rows.append(dict(control=control,sample_id=k,ground_truth=a[k]['ground_truth'],candidate_prediction=a[k]['prediction'],control_prediction=b[k]['prediction'],candidate_edits=a[k]['edits'],control_edits=b[k]['edits']))
    promising=pairs[0]['cer_improvement_pp']>=.3 and pairs[0]['word_gain_pp']>=0
    result=dict(status='complete',dataset='TextZoom/reused-Dev837',seed=42,checkpoint='Last30',metrics=metrics,pairs=pairs,
        decision='达到单种子探索门槛' if promising else '未达到单种子探索门槛',promising=promising,
        epochs=[{k:r[k] for k in ['epoch','accepted_fraction','active_fraction','student_correct_fraction','student_edit_mean','kd_loss','historical_kd_loss','effective_confidence_fraction']} for r in epochs],
        audit=dict(initialization_inputs_auxiliary_order_learning_rate_equal_to_history=True,teacher_frozen=True,student_updated=True),
        limits=['One seed; image interval conditions on fitted models, no training-seed uncertainty.','No new ESTR or official test evaluation.','Gate lowers KD budget; no matched-strength random-gate ablation, no causality or novelty claim.'])
    save(OUT/'comparison.json',result);csv_file('metrics.csv',metrics);csv_file('selection-curve.csv',result['epochs'])
    with gzip.open(OUT/'error-cases.jsonl.gz','wt') as f:
        for r in error_rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    lines=['# 条件式转写知识迁移：一次完整开发实验','',
        '响应“少做验证、向前开发”：只做一个新机制、一个seed42完整训练，不补矩阵、不调阈值、不重跑历史对照，也不补测已暴露ESTR。原期望长度损失停止扩展。','',
        '## 这次真正改变什么','',
        '不再用整图置信度或CTC概率优势猜测收益。对原K4教师采样转写逐条计算其到训练标签的token编辑距离，只有比当前学生贪心转写严格更好才参与旧KD。学生已答对时不接受该KD，但所有图仍保留原主辅CTC/SGM监督。',
        '保留原采样、NLL/采样长度、置信度、K4分母、逻辑批次置信度分母与预热。被拒绝目标不重新归一化，因此KD强度会降低；即使改善也不能单独归因于筛选机制。没有新长度项、新结构或Dev阈值。','',
        '## 固定第30轮Last','',
        '| 方法 | 词准% | CER% | 删除 | 替换 | 插入 | 预测字符数 |','|---|---:|---:|---:|---:|---:|---:|']
    for r in metrics:lines.append(f"| {r['code']} | {r['accuracy']:.3f} | {r['cer']:.3f} | {r['deletions']} | {r['substitutions']} | {r['insertions']} | {r['predicted_characters']} |")
    lines+=['',f"**{result['decision']}**：相对同种子无KD Reverse，CER至少改善0.3pp且词准不降才认为值得继续；不根据中途Best改方案。",'',
        '| 对照 | 词准变化pp | CER改善pp | 删除变化 | CER配对图像95%区间 |','|---|---:|---:|---:|---|']
    for r in pairs:lines.append(f"| {r['control']} | {r['word_gain_pp']:+.3f} | {r['cer_improvement_pp']:+.3f} | {r['deletions_increase']:+d} | {r['conditional_image_ci95']['cer']} |")
    lines+=['','## 是否真的进行了条件迁移','','| 轮次 | 接受的教师转写% | 有至少一条可用转写的图% | 学生训练词准% | 有效置信度质量% |','|---|---:|---:|---:|---:|']
    for r in epochs:
        if r['epoch'] in [1,10,20,30]:lines.append(f"| {r['epoch']} | {100*r['accepted_fraction']:.2f} | {100*r['active_fraction']:.2f} | {100*r['student_correct_fraction']:.2f} | {100*r['effective_confidence_fraction']:.2f} |")
    last=epochs[-1]
    lines+=['',f"第30轮接受{100*last['accepted_fraction']:.2f}%候选，但筛选KD损失值为{last['kd_loss']:.4f}，同一当前学生状态上的未筛选观测值为{last['historical_kd_loss']:.4f}，约保留{100*last['kd_loss']/last['historical_kd_loss']:.1f}%损失值。候选数量比例不等于保留的损失质量，更不等于梯度预算；不据此再扩展规则。",'',
        '## 已有预测直接复用的归因','',
        'existing-length-teacher-groups.csv同时提供Base/Tiny、三个种子、Dev/ESTR，按GT长度及教师正确/错误短转写/错误等长/错误长转写分组。existing-character-deletions.csv提供删除字符、首中末位置、重复字符变化；existing-character-errors.csv提供替换字符对、插入和删除的逐字符/位置变化。只使用已有预测，无GPU重推理。',
        '这些是事后描述，不能用“某组收益更大”直接证明在线门控有效。字符位置采用一条最优编辑路径，有对齐歧义。不得把用真实标签形成的事后分组作为推理期可用信息。','',
        '### 长文本并非唯一受损组','',
        '| 教师 | GT长度 | 每种子图片数 | KD相对Reverse CER改善pp（均值） | 删除增加（均值） |','|---|---|---:|---:|---:|']
    groups=read(OUT/'existing-evidence.json')['groups']
    for size in ['Base','Tiny']:
        for value in ['1-4','5-7','8+']:
            subset=[r for r in groups if r['dataset']=='dev' and r['code']=='KD-Reverse-'+size and r['stratum']=='GT length' and r['value']==value]
            lines.append(f"| {size} | {value} | {subset[0]['samples']} | {np.mean([r['cer_improvement_pp'] for r in subset]):+.3f} | {np.mean([r['deletions_increase'] for r in subset]):+.2f} |")
    lines+=['','8+字符组在两种教师下均退步，但1–4字符组也退步，不能只对长文本下结论。5–7字符组有CER改善，说明同一KD并非对所有文字都无效。',
        '教师Base正确组763张：三个种子共新增正确29次、丢失42次（同图重复观测，不是独立样本），删除平均增加21.67；Tiny正确组则CER略改善、词准仍有得失。因此“教师答对”与“学生完整词获益”必须分开。','',
        '## 保持的边界','',
        '- 同一官方Tiny/MSR/SGM、冻结Base HR教师、Reverse、30轮3900步。初始化、样本、主辅输入哈希、学习率与旧Base KD逐轮一致；教师不更新，学生正常更新。',
        '- 基本单元检查验证原模式的数值、梯度和采样随机状态完全一致；前3个正式训练步内检查选中KD的真实编码器梯度，不额外运行一轮实验。',
        '- 历史正式权重、原始源码、日志与预测不覆盖；保存新Last/Best与预测，但主结论只用Last。',
        '- 单种子开发结果不是稳定性或独立泛化证据；本轮不自动补种子、搜索新规则或追加ESTR分数。']
    (OUT/'中文开发报告.md').write_text('\n'.join(lines)+'\n');guard()
    print(json.dumps(dict(decision=result['decision'],metrics=metrics,pairs=pairs),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
