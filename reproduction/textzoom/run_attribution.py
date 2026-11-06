"""Five matched policies x three fixed seeds, one GPU, development only."""
import csv
import fcntl
import json
import statistics
import subprocess
import sys
import time
import torch
import torch.nn.functional as F
from reproduction.common import ROOT,ctc_model
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.evaluate import evaluate
from reproduction.textzoom.run_staged_transfer import equivalent
from reproduction.textzoom.train_attribution import CODES

OUT=ROOT/'reproduction/results/textzoom/apcrd-attribution'
RUN=ROOT/'reproduction/runs/textzoom-attribution'
POLICIES=['supervised','e3b','progressive','capped','adaptive']
SEEDS=[42,43,44]

def local(path):return ROOT/str(path).removeprefix('/workspace/').removeprefix(str(ROOT)+'/')

def command(policy,seed,smoke=False,stage='warmup'):
    folder=RUN/('diagnostics' if smoke else '')/(f'{policy}-{stage}' if smoke else f'{CODES[policy]}-seed{seed}')
    args=[sys.executable,'-u','-m','reproduction.textzoom.train_attribution','--policy',policy,'--seed',str(seed),'--epochs','1' if smoke else '30','--output',str(folder)]
    if smoke:args+=['--smoke-steps','3','--smoke-stage',stage]
    if not (folder/'completed.json').exists():
        with (ROOT/'logs'/f'{folder.name}-attribution.log').open('a') as log:
            subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    return folder

def check():
    if (OUT/'preflight.json').exists():return
    subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_attribution_control','reproduction.tests.test_transfer_control','-v'],check=True)
    diagnostic={'torch':torch.__version__,'cuda':torch.version.cuda}
    x=torch.randn(8,32,95,device='cuda',requires_grad=True);y=torch.ones(8,8,dtype=torch.long,device='cuda')
    il=torch.full((8,),32,dtype=torch.long,device='cuda');tl=torch.full((8,),8,dtype=torch.long,device='cuda')
    torch.use_deterministic_algorithms(True)
    try:F.ctc_loss(x.log_softmax(-1).transpose(0,1),y,il,tl,reduction='none').mean().backward()
    except RuntimeError as error:
        diagnostic['strict_determinism_error']=str(error)
        assert 'ctc_loss_backward_gpu' in str(error)
    finally:torch.use_deterministic_algorithms(False)
    gradients=[]
    for _ in range(20):
        z=x.detach().clone().requires_grad_(True)
        gradients.append(torch.autograd.grad(F.ctc_loss(z.log_softmax(-1).transpose(0,1),y,il,tl,reduction='none').mean(),z)[0])
    diagnostic['repeated_cuda_ctc_gradient_max_difference']=max(float((g-gradients[0]).abs().max()) for g in gradients)
    diagnostic['note']='CUDA backward lacks a strict determinism implementation. This establishes a numerical reproducibility limit, not the unique cause of historical step540 divergence.'
    save(OUT/'cuda-ctc-reproducibility.json',diagnostic)
    for policy in POLICIES:
        folder=command(policy,42,True)
        ref=ROOT/('reproduction/runs/textzoom-dlrg/diagnostics/E3B-baseline/last.pth' if policy=='e3b' else 'reproduction/runs/textzoom-supervised-schedules/diagnostics/E1-original/last.pth')
        equivalent(ref,folder/'last.pth')
    for policy in ['capped','adaptive']:
        folder=command(policy,42,True,'transfer');events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
        logs=[x for x in events if x['event']=='train'];assert len(logs)==3 and all(x['kd_update_norm']>0 for x in logs)
        assert all(x['kd_update_norm']<=x['ctc_grad_norm']+1e-4 for x in logs)
    save(OUT/'preflight.json',{'status':'passed','unit_tests':7,'five_policy_three_step_baseline_equivalence':True,'cap_and_full_active_KD':True,'no_test_inference':True})

def collect(policy,seed,folder):
    done=read(folder/'completed.json');checkpoint=torch.load(folder/'last.pth',map_location='cpu',weights_only=False)
    assert done['global_step']==3900 and done['exposures']==495660 and done['student_updated']
    assert done['optimizer_tensors']==len(checkpoint['optimizer']['state'])==174
    assert all(int(x['step'])==3900 for x in checkpoint['optimizer']['state'].values())
    assert all(torch.isfinite(x).all() for x in checkpoint['state_dict'].values())
    assert done['teacher_unchanged'] is (None if policy=='supervised' else True)
    assert all(sha(ROOT/'reproduction/textzoom'/p)==h for p,h in checkpoint['config']['source_sha256'].items())
    assert checkpoint['student_monitor']['count']==3900
    initial=checkpoint['config']['student_initial_sha256'];del checkpoint
    events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
    val=[r for r in events if r['event']=='validation'];epochs=[r for r in events if r['event']=='transfer_epoch']
    assert len(val)==len(epochs)==30 and all(r['samples']==16522 for r in epochs)
    if policy in ['adaptive','capped']:
        assert all(r['kd_update_norm']<=r['ctc_grad_norm']+1e-4 for r in epochs)
    if policy=='adaptive':assert all(r['gradient_cosine_after']>=-1e-5 for r in epochs)
    reports={}
    for kind in ['last','best']:
        ck=folder/f'{kind}.pth';report=OUT/f'{CODES[policy]}-seed{seed}-{kind}.json'
        if report.exists():assert read(report)['checkpoint_sha256']==sha(ck)
        else:
            model,_,decoder=ctc_model('tiny',ck);model=model.cuda().eval();pred=OUT/f'{CODES[policy]}-seed{seed}-{kind}-dev-predictions.jsonl'
            row=evaluate(model,decoder,'dev','lr',pred);del model;torch.cuda.empty_cache()
            save(report,{'experiment':f'{CODES[policy]} seed{seed}','research_family':CODES[policy],'seed':seed,'checkpoint_kind':kind,'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'input_protocol':'RGB bicubic 32x128 [-1,1]','evaluation_split':'development_only','rows':[row],'predictions_glob':pred.name})
        reports[kind]=str(report)
    last=read(local(reports['last']))['rows'][0];best=read(local(reports['best']))['rows'][0]
    bestval=max(val,key=lambda r:r['metrics']['accuracy'])
    assert last['cer']==val[-1]['metrics']['cer'] and last['accuracy']==val[-1]['metrics']['accuracy']
    assert best['accuracy']==bestval['metrics']['accuracy'] and best['cer']==bestval['metrics']['cer']
    row={'code':CODES[policy],'policy':policy,'seed':seed,'folder':str(folder),'reports':reports,'last_accuracy_percent':100*last['accuracy'],'last_cer_percent':100*last['cer'],'best_epoch':bestval['epoch'],'best_accuracy_percent':100*best['accuracy'],'best_cer_percent':100*best['cer'],'last5_cer_percent':100*statistics.mean(x['metrics']['cer'] for x in val[-5:]),'initial_sha256':initial,'steps':3900,'teacher_frozen':done['teacher_unchanged'],'data_order_sha256':[e['sample_order_sha256'] for e in epochs]}
    save(OUT/f'{CODES[policy]}-seed{seed}-audit.json',row)
    return row

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        sources=['train_attribution.py','run_attribution.py','transfer_control.py','train_transfer.py','train.py','reliability.py']
        protocol={'seeds':SEEDS,'policies':POLICIES,'formal_runs':15,'epochs':30,'steps':3900,'phases':[5,10,10,5],'student':'Tiny, real LR throughout','teacher':'official Tiny frozen, HR throughout','optimizer':'AdamW1e-4 wd.05 cosine3900 bf16 clip5; no stage reset','primary':'fixedLast pooled dev CER; word accuracy secondary; Best supplemental','loss':'historical E3-B confidence-weighted K4 MC CTC, unchanged','changes':'capped removes projection only; progressive removes projection and norm cap; zero-coefficient phases apply supervised.backward directly','expansion':'all fifteen runs fixed in advance, no success-conditioned seeds','test_inference':False,'source_sha256':{p:sha(ROOT/'reproduction/textzoom'/p) for p in sources},'tests_sha256':sha(ROOT/'reproduction/tests/test_attribution_control.py'),'data_sha256':sha(ROOT/'reproduction/results/textzoom/data-audit.json'),'checkpoint_sha256':sha(ROOT/'weights/tiny/best.pth')}
        if (OUT/'locked-protocol.json').exists():assert read(OUT/'locked-protocol.json')==protocol,'Attribution protocol changed'
        else:save(OUT/'locked-protocol.json',protocol)
        data={'status':'checking','runs':[],'current':None,'total':15,'host_gpu':1,'started_unix':time.time(),'test_evaluated':False};save(OUT/'summary.json',data)
        try:
            check()
            for seed in SEEDS:
                for policy in POLICIES:
                    data.update(status='training',current={'code':CODES[policy],'policy':policy,'seed':seed});save(OUT/'summary.json',data)
                    folder=command(policy,seed);data['status']='evaluating';save(OUT/'summary.json',data)
                    result=collect(policy,seed,folder)
                    same=[r for r in data['runs'] if r['seed']==seed]
                    if same:assert all(r['data_order_sha256']==result['data_order_sha256'] and r['initial_sha256']==result['initial_sha256'] for r in same)
                    data['runs'].append(result);save(OUT/'summary.json',data);print('ATTRIBUTION_RESULT',result['code'],seed,result['last_accuracy_percent'],result['last_cer_percent'],flush=True)
            subprocess.run([sys.executable,'-m','reproduction.textzoom.analyze_attribution'],check=True)
            data.update(status='complete',current=None,finished_unix=time.time());save(OUT/'summary.json',data)
        except Exception as error:
            data.update(status='failed',error=str(error));save(OUT/'summary.json',data);raise

if __name__=='__main__':main()
