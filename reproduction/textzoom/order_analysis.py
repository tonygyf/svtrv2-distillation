"""CPU audits and fixed-seed interpretation of quality-order controls."""
import csv,json,math
import numpy as np
import torch
from reproduction.textzoom.order_controls.run import OUT,RUN,COURSES,guard,read,save,ROOT
from reproduction.textzoom.order_controls.train import code_for
from reproduction.textzoom.order_controls.quality import balanced_schedule
from reproduction.textzoom.aligned.components import official_components,optimizer_for,OfficialPairs
from reproduction.textzoom.staged_repeat_audit import predictions
from reproduction.textzoom.paired_comparison import intervals


def audit(course):
    code=code_for(course);folder=RUN/f'{code}-seed42';cfg=read(folder/'config.json');done=read(folder/'completed.json')
    assert cfg['seed']==42 and cfg['mr_fraction']==.1875 and cfg['primary_supervised_weight']==cfg['auxiliary_supervised_weight']==.5
    assert done['global_step']==3900 and done['epochs']==30 and not done['smoke'] and done['teacher_unchanged'] is None
    assert done['primary_real_lr_samples']==495660 and done['supervised_views']==991320 and done['inference_parameters']==5128255
    assert done['primary_weighted_steps']==done['auxiliary_weighted_steps']==1950
    assert all(__import__('hashlib').sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in cfg['source_sha256'].items())
    rows=[json.loads(s) for s in (folder/'events.jsonl').read_text().splitlines()];ep=[r for r in rows if r['event']=='transfer_epoch'];val=[r for r in rows if r['event']=='validation'];tr=[r for r in rows if r['event']=='train']
    assert len(ep)==len(val)==30 and len(tr)==390 and all(r['kd_loss']==0 and r['kd_coefficient']==0 for r in tr)
    reference=ROOT/'reproduction/runs/textzoom-staged-aux/StageAux-S1-seed42';reference_cfg=read(reference/'config.json')
    assert cfg['student_initial_sha256']==reference_cfg['student_initial_sha256']
    assert all(cfg[k]==reference_cfg[k] for k in ['official_loss','official_optimizer','official_scheduler','effective_peak_lr','data_audit_sha256','mr_calibration_sha256'])
    old=[json.loads(s) for s in (reference/'events.jsonl').read_text().splitlines()];oe=[r for r in old if r['event']=='transfer_epoch']
    assert [(r['sample_order_sha256'],r['augmented_input_sha256']) for r in ep]==[(r['sample_order_sha256'],r['augmented_input_sha256']) for r in oe]
    bad={r['sample_id'] for r in read(ROOT/'reproduction/results/textzoom/staged-aux-repeat/data-and-ctc-audit.json')['infeasible']['train']}
    assert all(set(r['infeasible_ids'])==bad and r['primary_real_lr_samples']==16522 and r['primary_weight_sum']==r['auxiliary_weight_sum']==8261 for r in ep)
    totals={k:sum(r['auxiliary_domain_counts'][k] for r in ep) for k in ['HR','MR','LR']}
    assert totals==(dict(HR=0,MR=495660,LR=0) if course=='mr' else dict(HR=165220,MR=165220,LR=165220))
    if course=='reverse':
        assert [r['auxiliary_domain'] for r in ep]==['LR']*10+['MR']*10+['HR']*10
        assert all(r['auxiliary_input_sha256']==r['augmented_input_sha256'] for r in ep[:10])
        lrref=ROOT/'reproduction/runs/textzoom-domain/Domain-L-seed42/events.jsonl';lv=[r for r in map(json.loads,lrref.read_text().splitlines()) if r['event']=='validation']
        assert [r['metrics'] for r in val[:10]]==[r['metrics'] for r in lv[:10]]
    if course=='mixed':
        ids=[f"{s}/{r['index']:09d}" for s,r in OfficialPairs('train').items];lookup,table=balanced_schedule(ids,42)
        assert __import__('hashlib').sha256(table.tobytes()).hexdigest()==cfg['assignment_sha256']
        assert all(np.all((table==i).sum(1)==10) for i in range(3))
    model,_,_,modelcfg=official_components();optimizer,scheduler=optimizer_for(model,modelcfg,30,130);lrs={}
    for step in range(1,3901):optimizer.step();scheduler.step();lrs[step]=optimizer.param_groups[0]['lr']
    assert all(abs(r['lr']-lrs[r['step']])<1e-14 and math.isfinite(r['grad_norm']) and r['grad_norm']>0 for r in tr)
    last=torch.load(folder/'last.pth',map_location='cpu',weights_only=False);states=last['optimizer']['state']
    assert len(states)==203 and all(float(v['step'])==3900 for v in states.values()) and all(torch.isfinite(v).all() for v in last['state_dict'].values())
    assert last['state_dict'].keys()==model.state_dict().keys() and done['student_updated']
    best_index=max(range(30),key=lambda i:val[i]['metrics']['accuracy']);best=torch.load(folder/'best.pth',map_location='cpu',weights_only=False);assert best['epoch']==best_index+1
    dev={f"{s}/{r['index']:09d}":r for s,r in OfficialPairs('dev').items}
    pl=predictions(folder,'last',val[-1]['metrics'],dev);pb=predictions(folder,'best',val[best_index]['metrics'],dev)
    save(OUT/f'audit-{code}.json',dict(status='passed',main_inputs_equal_S1=True,source_config_and_budgets_checked=True,gradients_and_learning_rate_checked=True,ctc_infeasible_ids=sorted(bad),auxiliary_domain_exposures=totals,exact_per_image_HR10_MR10_LR10=course=='mixed',last=pl,best=pb,best_epoch=best_index+1,test_inference=False))


def main():
    guard()
    for course in COURSES:audit(course)
    mapping={'StageAux-S1':ROOT/'reproduction/runs/textzoom-staged-aux/StageAux-S1-seed42','Domain-H':ROOT/'reproduction/runs/textzoom-domain/Domain-H-seed42','Domain-L':ROOT/'reproduction/runs/textzoom-domain/Domain-L-seed42','Aligned-E1':ROOT/'reproduction/runs/textzoom-aligned/Aligned-E1-seed42'}
    mapping.update({code_for(c):RUN/f'{code_for(c)}-seed42' for c in COURSES});rows=[];cases={}
    for code,folder in mapping.items():
        vals=[r for r in map(json.loads,(folder/'events.jsonl').read_text().splitlines()) if r['event']=='validation']
        for kind,index in [('last',29),('best',max(range(30),key=lambda i:vals[i]['metrics']['accuracy']))]:
            m=vals[index]['metrics'];rows.append(dict(code=code,kind=kind,seed=42,epoch=index+1,accuracy=100*m['accuracy'],cer=100*m['cer']))
        cases[code]={r['sample_id']:r for r in map(json.loads,(folder/'last-dev-predictions.jsonl').read_text().splitlines())}
    comparisons=[]
    for control in ['Order-Reverse','Order-MR','Order-Mixed','Domain-L','Domain-H','Aligned-E1']:
        a,b=cases['StageAux-S1'],cases[control];keys=sorted(a);assert a.keys()==b.keys() and all(a[k]['ground_truth']==b[k]['ground_truth'] for k in keys)
        from reproduction.textzoom.data import normalize
        lengths=np.array([len(normalize(a[k]['ground_truth'])) for k in keys]);edits=np.array([[b[k]['edits']-a[k]['edits'] for k in keys]]);words=np.array([[int(a[k]['correct'])-int(b[k]['correct']) for k in keys]])
        stats=intervals(edits,words,lengths,resamples=5000,seed=20261108)
        comparisons.append(dict(candidate='StageAux-S1',control=control,statistics=stats,new_correct=int((words==1).sum()),lost_correct=int((words==-1).sum())))
    by={c['control']:c['statistics'] for c in comparisons};mixed=by['Order-Mixed'];reverse=by['Order-Reverse']
    order_signal=mixed['cer_improvement_pp']>0 and reverse['cer_improvement_pp']>0
    decision=dict(order_consistent_single_seed=order_signal,adaptive_controller_started=False,next_step='S1的seed42 CER低于Mixed和Reverse；优先补等组成Mixed的43/44种子，与已有S1配对，之后才讨论训练反馈控制器。' if order_signal else 'S1的seed42 CER未同时低于Mixed和Reverse；暂不开发自适应课程，先解释组成/双LR对照。',limits='One seed on reused development. No publication/novelty claim; reverse and mixed match per-image exposure but single-seed differences do not establish causality.')
    save(OUT/'analysis.json',dict(status='complete',rows=rows,comparisons=comparisons,decision=decision,scope='seed42 fixedLast only for main comparisons; Best separate; no test inference'))
    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    lines=['# S1课程顺序与质量组成对照 · seed42','','三次新增训练；S1/H/L/E1同种子复用。所有Last为固定30轮3900步，真实LR主分支和0.5/0.5权重不变。','', '|方法|词准确率 %|CER %|','|---|---:|---:|']
    for r in rows:
        if r['kind']=='last':lines.append(f"|{r['code']}|{r['accuracy']:.3f}|{r['cer']:.3f}|")
    lines+=['','## S1相对对照增量','', '|对照|词准变化 pp|CER改善 pp|新增正确|丢失正确|','|---|---:|---:|---:|---:|']
    for c in comparisons:
        s=c['statistics'];lines.append(f"|{c['control']}|{s['word_improvement_pp']:+.3f}|{s['cer_improvement_pp']:+.3f}|{c['new_correct']}|{c['lost_correct']}|")
    lines+=['',decision['next_step'],'','Mixed每个训练ID恰好HR/MR/LR各10次，Reverse同样每域10次；MR30和L30用于质量组成/同网络前向次数对照。主LR顺序和增强哈希与S1全30轮一致。输入插值开销可能不同，不能宣称完全相同墙钟成本。','逐图三种质量次数相同，不代表辅助像素多重集完全相同：辅助LR沿用当轮主LR的既定PARSeq增强；各课程在不同Epoch选择LR，因此具体增强实例可能不同。主LR像素流与S1全程严格一致，若要进一步分离辅助增强时序，需另设固定辅助实例对照。','本轮只有seed42，图像bootstrap区间条件于已训练模型，不包含种子不确定性；不得把单种子顺序筛选当成稳定收益。Best只按开发词准选取，单独保留。没有新增测试集推理，没有启动自适应模块。']
    (OUT/'中文报告.md').write_text('\n'.join(lines)+'\n');guard();print('ORDER_ANALYSIS',decision,flush=True)
if __name__=='__main__':main()
