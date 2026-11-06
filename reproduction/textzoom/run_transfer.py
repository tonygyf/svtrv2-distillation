"""Run APCRD seed42 on one GPU; extend only after fixed-Last dual-baseline success."""
import csv
import fcntl
import json
import statistics
import subprocess
import sys
import time
import torch
from reproduction.common import ROOT, ctc_model
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.textzoom.evaluate import evaluate
from reproduction.textzoom.run_staged_transfer import equivalent
from reproduction.textzoom.paired_comparison import paired_arrays, intervals

OUT=ROOT/'reproduction/results/textzoom/apcrd'
RUN=ROOT/'reproduction/runs/textzoom-transfer'


def local(path):
    return ROOT/str(path).removeprefix('/workspace/').removeprefix(str(ROOT)+'/')


def command(policy,seed,folder,smoke=False,stage='warmup'):
    args=[sys.executable,'-u','-m','reproduction.textzoom.train_transfer','--policy',policy,'--seed',str(seed),
          '--epochs','1' if smoke else '30','--output',str(folder)]
    if smoke:args+=['--smoke-steps','3','--smoke-stage',stage]
    with (ROOT/'logs'/f'{folder.name}-transfer.log').open('a') as log:
        subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


def dry_run():
    subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_transfer_control','-v'],check=True)
    diag=RUN/'diagnostics';baseline=ROOT/'reproduction/runs/textzoom-supervised-schedules/diagnostics/E1-original/last.pth'
    for policy in ['supervised','e3b','progressive','adaptive']:
        folder=diag/policy
        if not (folder/'completed.json').exists():command(policy,42,folder,True)
        reference=ROOT/'reproduction/runs/textzoom-dlrg/diagnostics/E3B-baseline/last.pth' if policy=='e3b' else baseline
        equivalent(reference,folder/'last.pth')
    active=diag/'adaptive-active'
    if not (active/'completed.json').exists():command('adaptive',42,active,True,'transfer')
    events=[json.loads(x) for x in (active/'events.jsonl').read_text().splitlines()]
    values=[x for x in events if x['event']=='train']
    assert len(values)==3 and all(x['kd_coefficient']==1 for x in values)
    assert any(x['kd_update_norm']>0 for x in values)
    assert all(x['gradient_cosine_after']>=-1e-5 and x['kd_update_norm']<=x['ctc_grad_norm']+1e-5 for x in values)
    a=torch.load(active/'last.pth',map_location='cpu',weights_only=False)['state_dict']
    b=torch.load(baseline,map_location='cpu',weights_only=False)['state_dict']
    assert any(not torch.equal(value,b[key]) for key,value in a.items())
    save(OUT/'dry-run.json',{'status':'passed','unit_tests':5,'four_policy_real_short_runs':True,
        'supervised_exact_E1':True,'e3b_exact_original_E3B':True,'progressive_and_adaptive_warmup_exact_E1':True,
        'active_KD_changes_student':True,'active_projection_and_norm_bound_passed':True,'no_CTC_second_derivative':True})


def collect(seed):
    folder=RUN/f'APCRD-v1-seed{seed}'
    done=read(folder/'completed.json');state=torch.load(folder/'last.pth',map_location='cpu',weights_only=False)
    assert done['global_step']==3900 and done['exposures']==495660 and done['student_updated'] and done['teacher_unchanged']
    assert done['optimizer_tensors']==len(state['optimizer']['state'])==174 and all(int(x['step'])==3900 for x in state['optimizer']['state'].values())
    assert state['student_monitor']['count']==3900 and all(torch.isfinite(v).all() for v in state['state_dict'].values())
    assert state['config']['student_initial_sha256']==read(ROOT/'reproduction/runs/textzoom/E1-lrft/config.json')['student_initial_sha256']
    assert all(sha(ROOT/'reproduction/textzoom'/p)==h for p,h in state['config']['source_sha256'].items())
    assert set(done['boundary_hashes'])=={'5','15','25','30'}
    for epoch in [5,15,25,30]:assert (folder/f'stage-end-epoch{epoch}.pth').exists()
    del state
    events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
    train=[x for x in events if x['event']=='train'];validation=[x for x in events if x['event']=='validation'];epochs=[x for x in events if x['event']=='transfer_epoch']
    assert len(train)==390 and len(validation)==len(epochs)==30
    assert all(x['gradient_measurements']==130 and x['samples']==16522 for x in epochs)
    assert all(sum(x['teacher_weight_histogram'])==16522 for x in epochs)
    assert all(x['gradient_cosine_after']>=-1e-5 and x['kd_update_norm']<=x['ctc_grad_norm']+1e-4 for x in train)
    assert train[0]['kd_coefficient']==train[64]['kd_coefficient']==train[-1]['kd_coefficient']==0
    reports={}
    for kind in ['last','best']:
        checkpoint=folder/(kind+'.pth');report=OUT/f'APCRD-v1-seed{seed}-{kind}.json'
        if report.exists():assert read(report)['checkpoint_sha256']==sha(checkpoint)
        else:
            model,_,decoder=ctc_model('tiny',checkpoint);model=model.cuda().eval();pred=OUT/f'APCRD-v1-seed{seed}-{kind}-dev-predictions.jsonl'
            row=evaluate(model,decoder,'dev','lr',pred);del model;torch.cuda.empty_cache()
            save(report,{'experiment':f'APCRD-v1 渐进自适应迁移 · seed{seed}','research_family':'APCRD-v1','seed':seed,
                'checkpoint_kind':kind,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'input_protocol':'RGB bicubic 32x128 [-1,1]',
                'evaluation_split':'development_only','rows':[row],'predictions_glob':pred.name})
        reports[kind]=str(report)
    best=max(validation,key=lambda x:x['metrics']['accuracy'])
    last=read(local(reports['last']))['rows'][0]
    assert last['cer']==validation[-1]['metrics']['cer']
    assert read(local(reports['best']))['rows'][0]['accuracy']==best['metrics']['accuracy']
    result={'code':'APCRD-v1','seed':seed,'folder':str(folder),'reports':reports,'last_accuracy_percent':100*last['accuracy'],
        'last_cer_percent':100*last['cer'],'best_epoch':best['epoch'],'last5_cer_percent':100*statistics.mean(x['metrics']['cer'] for x in validation[-5:]),
        'source_hashes_match':True,'teacher_frozen':True,'optimizer_tensors':174,'steps':3900,'phase_checkpoints_retained':True}
    save(OUT/f'APCRD-v1-seed{seed}-audit.json',result)
    return result


def summarize(data):
    seeds=[r['seed'] for r in data['runs']];lookup={(r['code'],r['seed']):r for r in data['controls']+data['runs']};rows=[]
    for code in ['E1','E3-B','APCRD-v1']:
        row={'code':code,'n':len(seeds),'seeds':seeds}
        for key in ['last_accuracy_percent','last_cer_percent']:
            values=[lookup[code,s][key] for s in seeds]
            row[key+'_mean']=statistics.mean(values);row[key+'_std']=statistics.stdev(values) if len(values)>1 else None
        rows.append(row)
    comparisons=[]
    for baseline in ['E1','E3-B']:
        comparisons.append({'candidate':'APCRD-v1','baseline':baseline,**intervals(*paired_arrays(
            [lookup['APCRD-v1',s]['reports']['last'] for s in seeds],[lookup[baseline,s]['reports']['last'] for s in seeds]))})
    result={'status':'complete','aggregate':rows,'comparisons':comparisons,'seeds':seeds,'formal_new_runs':len(seeds),
        'seed42_expansion_gate_passed':data['seed42_expansion_gate_passed'],'test_evaluated':False,
        'scope':'fixed Last, matched seeds, reused development set; selected repetitions after seed42 success are not independent confirmation'}
    save(OUT/'analysis.json',result)
    with (OUT/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    lines=['# APCRD-v1：全程LR的渐进自适应迁移','','Teacher全程冻结、输入HR；Student全程真实LR。真实标签CTC及原E3-B置信度序列KD保持不变。',
        '5轮监督预热、10轮平滑引入KD、10轮迁移、5轮减弱KD。自适应更新只投影与CTC冲突的KD梯度，之后将KD梯度范数限制到CTC范数以内；Student训练状态监测不读取开发/测试反馈。',
        '这是已知梯度投影思想的CTC优先应用，不是新颖性结论，也不是Bright-to-Dark双层优化的复现。它不保证AdamW有限步更新后监督损失或开发指标单调改善。','','|方法|种子数|Last词准 %|Last CER %|','|---|---:|---:|---:|']
    for r in rows:
        word=f"{r['last_accuracy_percent_mean']:.3f}";cer=f"{r['last_cer_percent_mean']:.3f}"
        if r['n']>1:word+=f" ± {r['last_accuracy_percent_std']:.3f}";cer+=f" ± {r['last_cer_percent_std']:.3f}"
        lines.append(f"|{r['code']}|{r['n']}|{word}|{cer}|")
    lines+=['','只在seed42固定Last的词准和CER均优于E1与E3-B时补43/44；没有根据Best或测试结果扩大实验。',
        'seed42扩展条件：'+str(data['seed42_expansion_gate_passed']),
        '源码、同一初始化、Teacher冻结、174个参数张量3900步、30轮梯度/权重分布及Best/Last开发重评估已核对。',
        '逐图与种子配对区间见analysis.json。开发集被反复使用；单种子或条件性补种子均不能构成独立泛化结论。']
    (OUT/'APCRD结果报告.md').write_text('\n'.join(lines)+'\n')
    print('APCRD_RESULT',rows,flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        files=['train_transfer.py','transfer_control.py','run_transfer.py','train.py','reliability.py']
        protocol={'method':'APCRD-v1','policy':'adaptive','initial_seed':42,'conditional_extra_seeds':[43,44],
            'expansion_rule':'seed42 fixedLast word accuracy > both E1/E3B AND CER < both E1/E3B',
            'epochs':30,'steps':3900,'phase_epochs':[5,10,10,5],'student_input':'actual LR every step','teacher':'official Tiny frozen, HR every step',
            'loss':'original E3-B confidence-weighted K4 MC CTC transcript CE + GT CTC',
            'control':'project KD against negative CTC dot product; cap projected KD norm at CTC norm; schedule maximum1',
            'optimizer':'AdamW1e-4 wd.05 cosine3900 bf16 clip5; no stage resets','primary':'fixedLast dev CER and word accuracy; no new test inference',
            'source_sha256':{n:sha(ROOT/'reproduction/textzoom'/n) for n in files},
            'tests_sha256':sha(ROOT/'reproduction/tests/test_transfer_control.py'),'data_sha256':sha(ROOT/'reproduction/results/textzoom/data-audit.json'),
            'initial_checkpoint_sha256':sha(ROOT/'weights/tiny/best.pth')}
        if (OUT/'locked-protocol.json').exists():assert read(OUT/'locked-protocol.json')==protocol,'Frozen APCRD implementation changed'
        else:save(OUT/'locked-protocol.json',protocol)
        controls=[r for r in read(ROOT/'reproduction/results/textzoom/fd-five/summary.json')['runs'] if r['code'] in ['E1','E3-B']]
        data={'status':'checking','current':None,'runs':[],'controls':controls,'host_gpu':1,'started_unix':time.time(),'test_evaluated':False}
        save(OUT/'summary.json',data)
        try:
            if not (OUT/'dry-run.json').exists():dry_run()
            queue=[42]
            for seed in queue:
                data.update(status='training',current={'code':'APCRD-v1','seed':seed});save(OUT/'summary.json',data)
                folder=RUN/f'APCRD-v1-seed{seed}'
                if not (folder/'completed.json').exists():command('adaptive',seed,folder)
                data['status']='evaluating';save(OUT/'summary.json',data);result=collect(seed);data['runs'].append(result)
                if seed==42:
                    baselines=[r for r in controls if r['seed']==42]
                    passed=all(result['last_accuracy_percent']>r['last_accuracy_percent'] and result['last_cer_percent']<r['last_cer_percent'] for r in baselines)
                    data['seed42_expansion_gate_passed']=passed
                    if passed:queue.extend([43,44])
                save(OUT/'summary.json',data)
            summarize(data);data.update(status='complete',current=None,finished_unix=time.time());save(OUT/'summary.json',data)
        except Exception as error:
            data.update(status='failed',error=str(error));save(OUT/'summary.json',data);raise


if __name__=='__main__':main()
