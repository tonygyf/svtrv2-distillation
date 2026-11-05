"""Frozen TAG-KD candidate: regression gate, one seed42 run, dev-only decision."""
import fcntl,json,statistics,subprocess,sys,time
import torch
from reproduction.common import ROOT,ctc_model
from reproduction.textzoom.evaluate import evaluate
from reproduction.textzoom.e3_pilot import save,read,sha
from reproduction.textzoom.tag import decision

OUT=ROOT/'reproduction/results/textzoom/tag'
RUN=ROOT/'reproduction/runs/textzoom-tag/TAG-v1-seed42'
DIAG=ROOT/'reproduction/runs/textzoom-tag/diagnostics'
CACHE=ROOT/'reproduction/runs/textzoom-e3/diagnostics/train-reliability.jsonl'
TEACHER=ROOT/'weights/tiny/best.pth'


def train(folder,mode='advantage',smoke=False):
    args=[sys.executable,'-u','-m','reproduction.textzoom.train_tag','--name',folder.name,'--seed','42','--epochs','1' if smoke else '30','--teacher',str(TEACHER),'--weight-mode','confidence','--gate-mode',mode,'--initial-predictions',str(CACHE),'--output',str(folder)]
    if smoke:args+=['--smoke-steps','3']
    with (ROOT/'logs'/f'{folder.name}.log').open('a') as stream:
        subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)


def dry_run():
    baseline=ROOT/'reproduction/runs/textzoom-dlrg/diagnostics/E3B-baseline'
    assert read(baseline/'completed.json')['global_step']==3
    cfg=read(baseline/'config.json')
    assert cfg['seed']==42 and cfg['batch_size']==128 and cfg['lr']==1e-4 and cfg['samples']==4 and cfg['weight_mode']=='confidence'
    identity=DIAG/'TAG-gate-identity';enabled=DIAG/'TAG-gate-advantage'
    for folder,mode in [(identity,'identity'),(enabled,'advantage')]:
        if not (folder/'completed.json').exists():train(folder,mode,True)
    original=torch.load(baseline/'last.pth',map_location='cpu',weights_only=False)
    identity_state=torch.load(identity/'last.pth',map_location='cpu',weights_only=False)
    maximum=max(float((original['state_dict'][k]-identity_state['state_dict'][k]).abs().max()) for k in original['state_dict'])
    assert maximum==0,f'Identity gate breaks E3-B: {maximum}'
    optimizer_equal=all(torch.equal(a,b) if torch.is_tensor(a) else a==b for key,values in original['optimizer']['state'].items() for (name,a),(_,b) in zip(values.items(),identity_state['optimizer']['state'][key].items()))
    assert optimizer_equal
    done=read(enabled/'completed.json');assert done['teacher_unchanged'] and done['global_step']==3
    events=[json.loads(line) for line in (enabled/'events.jsonl').read_text().splitlines()]
    gate=next(r for r in events if r['event']=='tag_gate')
    assert 0<gate['gate_mean']<1
    result={'status':'passed','identity_gate_max_parameter_difference':maximum,'identity_gate_optimizer_exact_match':optimizer_equal,'baseline_reused':str(baseline),'baseline_sha256':sha(baseline/'last.pth'),'steps':3,'teacher_unchanged':True,'advantage_gate_mean':gate['gate_mean'],'advantage_effective_kd_multiplier':gate['effective_kd_multiplier']}
    save(OUT/'dry-run.json',result)


def summarize():
    done=read(RUN/'completed.json');assert done['global_step']==3900 and done['epochs']==30 and not done['smoke'] and done['teacher_unchanged']
    cfg=read(RUN/'config.json');baseline_cfg=read(ROOT/'reproduction/runs/textzoom-e3/E3-B/config.json')
    for key in ['student_initial_sha256','teacher_state_sha256','seed','epochs','batch_size','lr','kd_weight','samples','weight_mode','train_samples','dev_samples']:
        assert cfg[key]==baseline_cfg[key],key
    events=[json.loads(line) for line in (RUN/'events.jsonl').read_text().splitlines()]
    validations=[r for r in events if r['event']=='validation'];gates=[r for r in events if r['event']=='tag_gate']
    assert [r['epoch'] for r in validations]==list(range(1,31)) and len(gates)==30
    assert all(r['n']==16522 for r in gates)
    best=max(validations,key=lambda r:r['metrics']['accuracy'])
    run={'code':'TAG-v1','seed':42,'best_epoch':best['epoch'],'validation':validations,'gate_epochs':gates}
    for kind in ['last','best']:
        checkpoint=RUN/(kind+'.pth');path=OUT/f'TAG-v1-seed42-{kind}.json'
        model,_,decode=ctc_model('tiny',checkpoint);model=model.cuda().eval()
        pred=OUT/f'TAG-v1-seed42-{kind}-dev-predictions.jsonl';row=evaluate(model,decode,'dev','lr',pred)
        expected=(validations[-1] if kind=='last' else best)['metrics']
        assert row['accuracy']==expected['accuracy'] and row['cer']==expected['cer']
        save(path,{'experiment':'TAG-v1 · seed42 · 开发验证','research_family':'TAG-KD','seed':42,'checkpoint_kind':kind,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'input_protocol':cfg['input_protocol'],'normalization':'lower_alnum','evaluation_split':'development_only','predictions_glob':pred.name,'rows':[row]})
        run[kind+'_accuracy_percent']=100*row['accuracy'];run[kind+'_cer_percent']=100*row['cer']
        del model;torch.cuda.empty_cache()
    run['last5_accuracy_percent']=100*statistics.mean(r['metrics']['accuracy'] for r in validations[-5:])
    run['last5_cer_percent']=100*statistics.mean(r['metrics']['cer'] for r in validations[-5:])
    controls=read(ROOT/'reproduction/results/textzoom/e3-repeat/repeat-summary.json')['runs']
    columns=['code','seed','last_accuracy_percent','last_cer_percent','best_accuracy_percent','best_cer_percent','last5_accuracy_percent','last5_cer_percent','best_epoch']
    paired=[{k:r[k] for k in columns} for r in controls if r['seed']==42 and r['code'] in ['E1','E2','E3-B']]
    paired.append({k:run[k] for k in columns})
    verdict=decision(run['last_cer_percent'],run['last_accuracy_percent'])
    save(OUT/'summary.json',{'status':'complete','stage':'development_only','test_evaluated':False,'seed':42,'comparison':paired,'run':run,'teacher_unchanged':True,'decision':verdict,'primary':'fixed-budget Last CER and word accuracy; no selection by Best/CER','pending':'No automatic second variant; no unmatched-seed claim. Repeat only after success and paired seed design is resolved.'})
    from reproduction.textzoom.report_tag import main as report
    report()


def main():
    OUT.mkdir(parents=True,exist_ok=True);DIAG.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        pilot=read(ROOT/'reproduction/results/textzoom/e3/locked-pilot.json')
        assert all(sha(ROOT/name)==value for name,value in pilot['source_sha256'].items())
        source=['reproduction/textzoom/tag.py','reproduction/textzoom/train_tag.py','reproduction/textzoom/run_tag.py','reproduction/textzoom/report_tag.py','reproduction/tests/test_tag.py','reproduction/textzoom/train.py','reproduction/textzoom/reliability.py']
        protocol={'algorithm':'TAG-KD v1','seed':42,'epochs':30,'updates':3900,'batch_size':128,'lr':1e-4,'weight_decay':.05,'ctc_samples':4,'temperature':1.,'kd_weight':1.,'teacher':'frozen original official SVTRv2 Tiny, HR','student':'same official Tiny initialization, LR, all parameters','ctc_supervision':'all 16522 training images retain true-label CTC','gate':'max(0,1-exp(nllT_truth-nllS_truth)), length-normalized NLL; stable -expm1(min(0,nllT-nllS)); detached','confidence':'unchanged E3-B teacher greedy-transcript CTC sequence confidence','loss':'sum(c*g*original_MC_CTC_sequence_loss)/sum(c); denominator is NOT sum(c*g)','warmup':'unchanged E3-B, lambda linear over first130 updates','gate_scope':'training labels only; pS from detached existing per-image supervised CTC; teacher extra CTC with zero_infinity=False; no character alignment','selection':'earliest maximum dev word accuracy for Best; primary fixed-budget Last; 837 train-only dev images; no test inference','decision_priority':['stop if CER>19.9 or accuracy<66.4','repeat candidate if CER<=19.5 and accuracy>=66.8','borderline if 19.5<CER<=19.9 and not stopped; at most one future variant, none automatically launched','remaining boundary cases inconclusive; no automatic extra training'],'seed_warning':'existing E3-B seeds42/43/44; proposed123/2024 lack matched controls. No unmatched paired claims; resolve only if first round succeeds.','not_started':['DLRG v2','character variants','E3-C','Base teacher','additional epochs','ablation matrix','test evaluation'],'source_sha256':{name:sha(ROOT/name) for name in source},'teacher_checkpoint_sha256':sha(TEACHER),'data_audit_sha256':sha(ROOT/'reproduction/results/textzoom/data-audit.json')}
        path=OUT/'locked-protocol.json'
        if path.exists():assert read(path)==protocol,'Frozen TAG code/config changed'
        else:save(path,protocol)
        try:
            save(OUT/'status.json',{'status':'dry_run','host_gpu':1,'docker_gpu':0,'started_unix':time.time()})
            subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_tag','reproduction.tests.test_textzoom','-v'],cwd=ROOT,check=True)
            if not (OUT/'dry-run.json').exists():dry_run()
            save(OUT/'status.json',{'status':'training','host_gpu':1,'docker_gpu':0})
            if not (RUN/'completed.json').exists():train(RUN)
            summarize()
            save(OUT/'status.json',{'status':'complete','host_gpu':1,'docker_gpu':0,'test_evaluated':False})
            print('COMPLETE TAG seed42 development candidate',flush=True)
        except Exception as error:
            save(OUT/'status.json',{'status':'failed','error':str(error),'host_gpu':1});raise

if __name__=='__main__':main()
