"""Five-seed paired DropPath factorial, fixed Last; historical runs stay untouched."""
import csv,json,statistics
import numpy as np
import torch
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save
from reproduction.textzoom.data import normalize
from reproduction.textzoom.paired_comparison import intervals
from reproduction.textzoom.aligned.components import official_components
from reproduction.textzoom.drop_path.run import OUT,RUN,SEEDS,name,guard
from reproduction.textzoom.base_curriculum.run import events
from reproduction.analysis.error_attribution import edit_detail,delta_rows


def folder(branch,mode,seed):
    if mode=='default' and seed in [42,43,44]:
        parent,code=('textzoom-aligned','Aligned-E1') if branch=='e1' else ('textzoom-domain','Domain-L')
        return ROOT/f'reproduction/runs/{parent}/{code}-seed{seed}'
    return RUN/f'{name(branch,mode)}-seed{seed}'


def cases(path):
    result={}
    for row in map(json.loads,(path/'last-dev-predictions.jsonl').read_text().splitlines()):
        gt,pred=normalize(row['ground_truth']),normalize(row['prediction']);details=edit_detail(gt,pred)
        assert row['correct']==(gt==pred) and row['edits']==sum(details[k] for k in ['deletions','substitutions','insertions'])
        result[row['sample_id']]=dict(row,gt_length=len(gt),pred_length=len(pred),length_ratio=len(pred)/len(gt) if gt else None,**details)
    assert len(result)==837 and sum(r['gt_length'] for r in result.values())==4303
    return result


def main():
    guard();data={};rows=[];audits=[]
    for seed in SEEDS:
        for mode in ['default','zero']:
            for branch in ['e1','dual']:
                p=folder(branch,mode,seed);cfg=read(p/'config.json');done=read(p/'completed.json');ev=events(p/'events.jsonl')
                assert done['epochs']==30 and done['global_step']==3900 and done['student_updated']
                assert len([r for r in ev if r['event']=='validation'])==30
                value=cases(p);data[branch,mode,seed]=value
                rows.append(dict(branch=branch,drop_path=mode,seed=seed,accuracy=100*sum(r['correct'] for r in value.values())/837,
                    cer=100*sum(r['edits'] for r in value.values())/4303,
                    **{k:sum(r[k] for r in value.values()) for k in ['deletions','substitutions','insertions']}))
        ref=folder('e1','default',seed);refcfg=read(ref/'config.json');refev=[r for r in events(ref/'events.jsonl') if r['event']=='transfer_epoch']
        for mode in ['default','zero']:
            for branch in ['e1','dual']:
                p=folder(branch,mode,seed);cfg=read(p/'config.json');ev=events(p/'events.jsonl');ep=[r for r in ev if r['event']=='transfer_epoch']
                for key in ['student_initial_sha256','official_loss','official_optimizer','official_scheduler','effective_peak_lr','batch_size','epochs','train_samples','dev_samples']:
                    assert cfg[key]==refcfg[key],(seed,mode,branch,key)
                for key in ['samples','sample_order_sha256','augmented_input_sha256','infeasible_ids']:
                    assert [r[key] for r in ep]==[r[key] for r in refev],(seed,mode,branch,key)
                reftrain=[r['lr'] for r in events(ref/'events.jsonl') if r['event']=='train'];train=[r['lr'] for r in ev if r['event']=='train']
                assert train==reftrain,(seed,mode,branch,'lr')
                audits.append(dict(seed=seed,branch=branch,drop_path=mode,data_order_and_lr_equal=True,initialization_equal=True))
    summary=[]
    for mode in ['default','zero']:
        for branch in ['e1','dual']:
            subset=[r for r in rows if r['branch']==branch and r['drop_path']==mode]
            summary.append(dict(branch=branch,drop_path=mode,n=5,**{f'{key}_{label}':fn(r[key] for r in subset) for key in ['accuracy','cer','deletions'] for label,fn in [('mean',statistics.mean),('std',statistics.stdev)]}))
    comparisons=[]
    for mode in ['default','zero']:
        per=[];edits=[];words=[]
        for seed in SEEDS:
            a,b=data['dual',mode,seed],data['e1',mode,seed];keys=sorted(a)
            per.append(dict(seed=seed,**delta_rows(a,b)))
            lengths=np.array([a[k]['gt_length'] for k in keys]);edits.append([b[k]['edits']-a[k]['edits'] for k in keys]);words.append([int(a[k]['correct'])-int(b[k]['correct']) for k in keys])
        comparisons.append(dict(drop_path=mode,per_seed=per,statistics=intervals(np.array(edits),np.array(words),lengths)))
    d,z=[c['statistics'] for c in comparisons]
    default_positive=d['word_improvement_pp']>=.3 or d['cer_improvement_pp']>=.15
    zero_near=abs(z['word_improvement_pp'])<=.15
    consistent=default_positive and zero_near
    result=dict(status='complete',dataset='TextZoom/reused-Dev837',checkpoint='Last30',rows=rows,summary=summary,comparisons=comparisons,audits=audits,
        decision=dict(default_positive=default_positive,zero_word_within_015=zero_near,consistent_with_mechanism=consistent,
          label='符合预设模式，仍不能排除BN' if consistent else '不符合预设模式：停止一致性训练' if not default_positive else '未达到预设模式，证据不足'),
        limits=['BN running statistics change twice in Dual in both columns; pattern is not a causal isolation of DropPath.',
          'Five seeds share the same repeatedly used 837 Dev images; intervals are exploratory.',
          'No test or ESTR evaluation; no result-driven variant expansion.'])
    save(OUT/'comparison.json',result)
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    allpairs=[dict(drop_path=c['drop_path'],**r) for c in comparisons for r in c['per_seed']]
    with (OUT/'paired.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allpairs[0]),lineterminator='\n');w.writeheader();w.writerows(allpairs)
    model,_,_,_=official_components();parameter_names=set(dict(model.named_parameters()));del model
    drift=[]
    for seed in SEEDS:
        x=torch.load(folder('e1','zero',seed)/'last.pth',map_location='cpu',weights_only=False)['state_dict']
        y=torch.load(folder('dual','zero',seed)/'last.pth',map_location='cpu',weights_only=False)['state_dict']
        assert x.keys()==y.keys() and parameter_names.issubset(x)
        pmax=max(float((x[k]-y[k]).abs().max()) for k in parameter_names)
        buffers={k:float((x[k].float()-y[k].float()).abs().max()) for k in x if 'running_' in k or 'num_batches_tracked' in k}
        drift.append(dict(seed=seed,parameter_max_abs=pmax,bn_buffer_differences=buffers))
        del x,y
    save(OUT/'dp-zero-state-comparison.json',dict(rows=drift,note='Same seeds and inputs; full checkpoints saved at epoch30, BN running stats affect evaluation.'))
    lines=['# DropPath 与重复LR前向：五种子受控比较','',
        '固定30轮Last，已有默认42/43/44复用；新增默认123/2024及关闭DropPath的五种子E1/Dual，共14次训练。课程、KD与测试集未参与新训练。','',
        '三步预检关闭DropPath后可训练参数和梯度最大差均为0，BN运行统计不同；正式对照继续保留各自训练时的BN行为。','',
        '| 设置 | 分支 | 词准% ± SD | CER% ± SD | 删除 ± SD |','|---|---|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['drop_path']} | {r['branch']} | {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f} | {r['cer_mean']:.3f} ± {r['cer_std']:.3f} | {r['deletions_mean']:.2f} ± {r['deletions_std']:.2f} |")
    lines+=['','| 列内比较 Dual − E1 | 词准变化pp | CER改善pp | CER改善种子 | 交叉种子/图像95%区间 |','|---|---:|---:|---:|---|']
    for c in comparisons:
        s=c['statistics'];lines.append(f"| {c['drop_path']} | {s['word_improvement_pp']:+.3f} | {s['cer_improvement_pp']:+.3f} | {s['cer_improved_seeds']}/5 | {s['crossed_seed_image_ci95']['cer']} |")
    lines+=['',f"预设判定：**{result['decision']['label']}**。",'',
        '关闭列的逐种子最终参数和BN统计差异见dp-zero-state-comparison.json。两层BN位于DropPath之前，momentum为0.1；对同一组输入连续更新两次，对批次统计的有效权重为1-(1-0.1)^2=0.19。即使结果符合预设模式，也不能单凭本矩阵断定收益完全来自DropPath随机采样。',
        '五种子仍共享已反复使用的Dev837；单看图像bootstrap不等于独立训练或独立数据集确认。代码、日志和Last/Best检查点保留，没有根据测试集选择。']
    (OUT/'中文五种子报告.md').write_text('\n'.join(lines)+'\n');guard();print(json.dumps(result['decision'],ensure_ascii=False),flush=True)


if __name__=='__main__':main()
