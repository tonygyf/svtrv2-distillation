"""Frozen E3-A/B rules, seeds 42/43/44, paired development-only comparisons."""
import fcntl,json,statistics,subprocess,sys
from pathlib import Path
import torch
from reproduction.common import ROOT,ctc_model
from reproduction.textzoom.evaluate import evaluate
from reproduction.textzoom.e3_pilot import read,sha,save,cases,prepare,TEACHER

OUT=ROOT/'reproduction/results/textzoom/e3-repeat'
RUNS=ROOT/'reproduction/runs/textzoom-e3-repeat'
PILOT=ROOT/'reproduction/results/textzoom/e3'
FAMILIES=['E1','E2','E3-A','E3-B']

def evaluate_dev(code,seed,folder,kind):
    if seed==42:return PILOT/f'{code}-{kind}.json'
    path=OUT/f'{code}-seed{seed}-{kind}.json';checkpoint=folder/(kind+'.pth')
    if path.exists():assert read(path)['checkpoint_sha256']==sha(checkpoint);return path
    model,_,decode=ctc_model('tiny',checkpoint);model=model.cuda().eval()
    pred=path.with_name(path.stem+'-dev-predictions.jsonl');row=evaluate(model,decode,'dev','lr',pred)
    del model;torch.cuda.empty_cache()
    data={'experiment':f'{code} · seed{seed} · 开发重复验证','research_family':{'E3-A':'E3-correct','E3-B':'E3-confidence'}.get(code,code),'seed':seed,'checkpoint_kind':kind,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'input_protocol':'RGB bicubic 32x128 [-1,1]','normalization':'lower_alnum','evaluation_split':'development_only','predictions_glob':pred.name,'rows':[row]}
    save(path,data);return path

def prediction_path(report):
    path=Path(report);data=read(path);return next(path.parent.glob(data['predictions_glob']))

def collect(code,seed,folder):
    cfg=read(folder/'config.json');done=read(folder/'completed.json')
    assert cfg['seed']==seed and done['global_step']==3900 and done['epochs']==30 and not done['smoke']
    assert cfg['batch_size']==128 and cfg['lr']==1e-4 and cfg['samples']==4 and cfg['kd_weight']==1
    assert cfg['student_initial_sha256']==read(ROOT/'reproduction/runs/textzoom/E1-lrft/config.json')['student_initial_sha256']
    if code.startswith('E3'):
        assert cfg['weight_mode']==('correct' if code=='E3-A' else 'confidence') and done['teacher_unchanged']
        assert cfg['teacher_state_sha256']==cfg['student_initial_sha256']
    reports={kind:evaluate_dev(code,seed,folder,kind) for kind in ['last','best']}
    rows={kind:read(path)['rows'][0] for kind,path in reports.items()}
    events=[json.loads(l) for l in (folder/'events.jsonl').read_text().splitlines()]
    validation=[r for r in events if r['event']=='validation'];assert [r['epoch'] for r in validation]==list(range(1,31))
    selected=max(validation,key=lambda r:r['metrics']['accuracy'])
    assert abs(rows['best']['accuracy']-selected['metrics']['accuracy'])<1e-12
    assert abs(rows['last']['accuracy']-validation[-1]['metrics']['accuracy'])<1e-12
    last5=validation[-5:];cer5=[100*r['metrics']['cer'] for r in last5 if 'cer' in r['metrics']]
    return {'code':code,'seed':seed,'folder':str(folder),'reports':{k:str(v) for k,v in reports.items()},'last_accuracy_percent':100*rows['last']['accuracy'],'last_cer_percent':100*rows['last']['cer'],'best_accuracy_percent':100*rows['best']['accuracy'],'best_cer_percent':100*rows['best']['cer'],'best_epoch':selected['epoch'],'last5_accuracy_percent':100*statistics.mean(r['metrics']['accuracy'] for r in last5),'last5_cer_percent':statistics.mean(cer5) if len(cer5)==5 else None,'validation':[{'epoch':r['epoch'],'accuracy_percent':100*r['metrics']['accuracy'],'cer_percent':100*r['metrics']['cer'] if 'cer' in r['metrics'] else None} for r in validation],'teacher_unchanged':done['teacher_unchanged'] if cfg['teacher'] else None,'train_reliability':[r for r in events if r['event']=='reliability']}

def main():
    OUT.mkdir(parents=True,exist_ok=True);RUNS.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        pilot=read(PILOT/'locked-pilot.json')
        assert all(sha(ROOT/name)==value for name,value in pilot['source_sha256'].items()),'Do not change frozen training/loss code'
        protocol={'stage':'E3 repeated development validation','seeds':[42,43,44],'new_training_jobs':4,'reuse_seed42':True,'reuse_all_E1_E2':True,'epochs':30,'updates':3900,'batch_size':128,'teacher_sha256':sha(TEACHER),'split_sha256':sha(ROOT/'reproduction/results/textzoom/data-audit.json'),'pilot_protocol_sha256':sha(PILOT/'locked-pilot.json'),'source_sha256':pilot['source_sha256'],'E3-A':pilot['E3-A'],'E3-B':pilot['E3-B'],'reduction':pilot['reduction'],'kd_lambda':1.,'temperature':1.,'ctc_samples':4,'warmup':pilot['warmup'],'selection':pilot['selection'],'primary':'fixed-budget Last pooled dev CER; word accuracy also reported; all three seeds mean and sample SD','comparison':'paired seed differences versus E1 and E2; Best/Last/final5 kept separately; no best-seed selection','no_test_inference':True,'not_started':['E3-C','E4','E5','independent external evaluation']}
        path=OUT/'locked-repeat-protocol.json'
        if path.exists():assert read(path)==protocol
        else:save(path,protocol)
        cache,stats=prepare();assert stats['train']['samples']==16522 and stats['dev']['samples']==837
        controls=read(ROOT/'reproduction/results/textzoom/followup/repeat-completed.json')['experiments']
        lookup={(r['family'],r['seed']):Path(r['folder'].replace('/workspace',str(ROOT))) for r in controls}
        status={'status':'running','stage':'three_seed_development_only','seeds':[42,43,44],'test_evaluated':False,'statistics':stats,'runs':[]}
        for seed in [42,43,44]:
            for code in FAMILIES:
                if code in ['E1','E2']:folder=lookup[(code,seed)]
                elif seed==42:folder=ROOT/'reproduction/runs/textzoom-e3'/code
                else:
                    folder=RUNS/f'{code}-seed{seed}'
                    if not (folder/'completed.json').exists():
                        print('TRAIN',code,seed,flush=True)
                        mode='correct' if code=='E3-A' else 'confidence'
                        args=[sys.executable,'-u','-m','reproduction.textzoom.train','--name',f'{code} · seed{seed} · 开发重复验证','--seed',str(seed),'--epochs','30','--teacher',str(TEACHER),'--weight-mode',mode,'--initial-predictions',str(cache/'train-reliability.jsonl'),'--output',str(folder)]
                        with (ROOT/f'logs/textzoom-e3-repeat-{code}-seed{seed}.log').open('a') as stream:subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
                status['runs'].append(collect(code,seed,folder));save(OUT/'repeat-summary.json',status)
        status['status']='complete';save(OUT/'repeat-summary.json',status)
        print('COMPLETE E3 three-seed development repetitions',flush=True)
if __name__=='__main__':main()
