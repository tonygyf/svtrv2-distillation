"""Two fixed seed42 experiments with primary real LR in every optimizer update."""
import fcntl,json,subprocess,sys,time
import torch
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save
from reproduction.textzoom.staged_aux.train import code_for
OUT=ROOT/'reproduction/results/textzoom/staged-aux';RUN=ROOT/'reproduction/runs/textzoom-staged-aux'

def execute(kd,diagnostic=None,stage_epoch=None,reference=False):
    code=code_for('staged',kd);folder=RUN/('diagnostics/'+diagnostic if diagnostic else f'{code}-seed42')
    args=[sys.executable,'-u','-m','reproduction.textzoom.domain_transfer.train' if reference else 'reproduction.textzoom.staged_aux.train','--seed','42','--output',str(folder)]
    if reference:args+=['--auxiliary','hr']
    if kd:args+=['--kd']
    if diagnostic:args+=['--smoke-steps','3']
    if stage_epoch:args+=['--stage-epoch',str(stage_epoch)]
    with (ROOT/'logs'/f'staged-aux-{folder.name}.log').open('a') as log:
        process=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        while process.poll() is None:
            if not diagnostic:status('training',code)
            time.sleep(2 if diagnostic else 10)
    if process.returncode:raise RuntimeError(f'{folder.name} failed; see logs/staged-aux-{folder.name}.log')
    return folder

def tensors_equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(tensors_equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(tensors_equal(x,y) for x,y in zip(a,b))
    return a==b

def preflight():
    subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_staged_aux','-v'],check=True)
    proof=[]
    for kd in [False,True]:
        old=execute(kd,diagnostic='reference-'+str(kd),reference=True)
        new=execute(kd,diagnostic='phase1-'+str(kd))
        a=torch.load(old/'last.pth',map_location='cpu',weights_only=False);b=torch.load(new/'last.pth',map_location='cpu',weights_only=False)
        assert all(tensors_equal(a[k],b[k]) for k in ['state_dict','optimizer','scheduler','rng_torch','rng_cuda']),'HR-stage trajectory diverged from H/HK'
        proof.append(dict(kd=kd,phase1_exactly_equals_historical_H_or_HK=True));del a,b
    for epoch in [11,21]:
        folder=execute(True,diagnostic='phase'+str(epoch),stage_epoch=epoch)
        done=read(folder/'completed.json');assert done['teacher_unchanged'] and done['student_updated'] and done['inference_parameters']==5128255
        rows=[json.loads(s) for s in (folder/'events.jsonl').read_text().splitlines()];tr=[x for x in rows if x['event']=='train']
        assert len(tr)==3 and all(x['kd_loss']>0 and x['auxiliary_supervised_loss']>0 for x in tr)
        assert all(x['auxiliary_domain']==('MR' if epoch==11 else 'LR') for x in tr)
        proof.append(dict(phase_epoch=epoch,active_auxiliary_supervision_and_KD=True))
    save(OUT/'preflight.json',dict(status='passed',unit_tests=2,checks=proof,test_inference=False))

def status(state,current=None,error=None):
    jobs=[]
    for kd in [False,True]:
        code=code_for('staged',kd);folder=RUN/f'{code}-seed42';rows=[]
        if (folder/'events.jsonl').exists():
            for s in (folder/'events.jsonl').read_text().splitlines():
                try:rows.append(json.loads(s))
                except json.JSONDecodeError:pass
        vals=[r for r in rows if r['event']=='validation'];last=rows[-1] if rows else {};done=read(folder/'completed.json') if (folder/'completed.json').exists() else None
        jobs.append(dict(code=code,seed=42,status='complete' if done else 'training' if current==code else 'pending',epoch=last.get('epoch',0),step=last.get('step',0),last=done['last'] if done else vals[-1]['metrics'] if vals else None,completion=done))
    refs=read(ROOT/'reproduction/results/textzoom/source-alignment/suite.json')['jobs']+read(ROOT/'reproduction/results/textzoom/domain-transfer/suite.json')['jobs']
    refs=[r for r in refs if r['seed']==42 and r['code'] in ['Aligned-E1','Domain-H','Domain-HK']]
    save(OUT/'suite.json',dict(status=state,current=current,seed=42,error=error,jobs=jobs,references=refs,updated=time.time(),mr_calibration=read(OUT/'mr-calibration.json'),scope='seed42 exploratory comparison; no tests; fixed Last primary'))

def audit_and_report():
    data=read(OUT/'suite.json');results=[]
    for kd in [False,True]:
        code=code_for('staged',kd);folder=RUN/f'{code}-seed42';done=read(folder/'completed.json');cfg=read(folder/'config.json')
        assert done['global_step']==3900 and done['exposures']==495660 and done['primary_real_lr_samples']==495660
        assert done['primary_weighted_steps']==done['auxiliary_weighted_steps']==1950 and done['supervised_views']==991320 and done['inference_parameters']==5128255
        assert done['student_updated'] and (not kd or done['teacher_unchanged'])
        rows=[json.loads(s) for s in (folder/'events.jsonl').read_text().splitlines()];epochs=[r for r in rows if r['event']=='transfer_epoch'];val=[r for r in rows if r['event']=='validation'];assert len(epochs)==len(val)==30
        refcode='Domain-HK' if kd else 'Domain-H';ref=ROOT/f'reproduction/runs/textzoom-domain/{refcode}-seed42'
        refrows=[json.loads(s) for s in (ref/'events.jsonl').read_text().splitlines()];re=[r for r in refrows if r['event']=='transfer_epoch'];rv=[r for r in refrows if r['event']=='validation']
        assert cfg['student_initial_sha256']==read(ref/'config.json')['student_initial_sha256']
        assert all(r['primary_real_lr_samples']==16522 and r['primary_weight_sum']==r['auxiliary_weight_sum']==8261 for r in epochs)
        assert [(r['sample_order_sha256'],r['augmented_input_sha256']) for r in epochs]==[(r['sample_order_sha256'],r['augmented_input_sha256']) for r in re]
        assert [r['auxiliary_domain'] for r in epochs]==['HR']*10+['MR']*10+['LR']*10
        assert [r['metrics'] for r in val[:10]]==[r['metrics'] for r in rv[:10]],'HR-stage validation differs from same-condition reference'
        assert all(r['auxiliary_input_sha256']==r['augmented_input_sha256'] for r in epochs[20:])
        train=[r for r in rows if r['event']=='train'];rt=[r for r in refrows if r['event']=='train']
        assert [(r['step'],r['kd_coefficient']) for r in train]==[(r['step'],r['kd_coefficient']) for r in rt]
        # Epoch means are weighted by image count; final logical batch is smaller.
        nominal=sum(min(1.,(i+1)/130) for i in range(3900)) if kd else 0.
        assert nominal==(3835.5 if kd else 0.)
        results.append(dict(code=code,main_LR_all_3900_steps=True,matched_initialization_order_augmentation=True,first10epochs_equal_constant_H_reference=True,auxiliary_weighted_steps=1950,inference_parameters=5128255))
    save(OUT/'completion-audit.json',dict(status='passed',checks=results,test_inference=False))
    by={r['code']:r['last'] for r in data['references']+data['jobs']};comparisons=[]
    for candidate,control in [('StageAux-S1','Domain-H'),('StageAux-S2','StageAux-S1'),('StageAux-S2','Domain-HK'),('StageAux-S1','Aligned-E1'),('StageAux-S2','Aligned-E1')]:
        a,b=by[candidate],by[control];comparisons.append(dict(candidate=candidate,control=control,word_gain_pp=100*(a['accuracy']-b['accuracy']),cer_improvement_pp=100*(b['cer']-a['cer'])))
    save(OUT/'analysis.json',dict(seed=42,scope='single-seed development; exploratory; no independent test',comparisons=comparisons))
    lines=['# 全程LR＋三阶段辅助课程 · seed42','','固定Last，仅开发集；单种子不用于稳定性结论。','', '|方法|词准 %|CER %|','|---|---:|---:|']
    for name,m in by.items():lines.append(f"|{name}|{m['accuracy']*100:.3f}|{m['cer']*100:.3f}|")
    lines+=['','## 同种子增量','']
    for c in comparisons:lines.append(f"- {c['candidate']} 对 {c['control']}：词准{c['word_gain_pp']:+.3f}pp，CER改善{c['cer_improvement_pp']:+.3f}pp。")
    lines+=['','每一步都有真实LR主分支；每阶段10轮，辅助权重始终0.5，主分支权重0.5，双前向与H一致。S2固定HR教师，仅向LR主分支蒸馏；KD累计名义系数与HK一致。','MR从固定训练子集按教师CTC难度选择，没有用开发/测试选MR；均值中间难度不保证每张图的难度顺序。','这轮改变的是辅助输入质量随时间的分配；不能单独分离HR/MR/LR组成比例与出现顺序的贡献。若有收益，需要同组成随机顺序对照和多种子验证。']
    (OUT/'结果.md').write_text('\n'.join(lines)+'\n')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            status('checking')
            if not (OUT/'preflight.json').exists():preflight()
            for kd in [False,True]:execute(kd)
            status('auditing');audit_and_report();status('complete')
        except Exception as e:status('failed',error=str(e));raise
if __name__=='__main__':main()
