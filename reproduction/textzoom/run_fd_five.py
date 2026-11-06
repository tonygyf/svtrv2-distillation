"""Five paired seeds, reusing six controls, on a single serial GPU."""
import fcntl,json,subprocess,sys,time,statistics
from pathlib import Path
import torch
from reproduction.common import ROOT,ctc_model
from reproduction.textzoom.e3_pilot import save,read,sha
from reproduction.textzoom.evaluate import evaluate

OUT=ROOT/'reproduction/results/textzoom/fd-five'
RUNS=ROOT/'reproduction/runs/textzoom-fd-five'
SEEDS=[42,43,44,123,2024]
CODES=['E1','E3-B','E5-FD']
CACHE=ROOT/'reproduction/runs/textzoom-e3/diagnostics/train-reliability.jsonl'
TEACHER=ROOT/'weights/tiny/best.pth'

def local(path):return Path(str(path).replace('/workspace',str(ROOT)))

def command(code,seed,folder,weight=None,smoke=False):
    module='reproduction.textzoom.train_fd' if code=='E5-FD' else 'reproduction.textzoom.train'
    args=[sys.executable,'-u','-m',module,'--name',folder.name,'--seed',str(seed),'--epochs','1' if smoke else '30','--output',str(folder)]
    if code!='E1':args+=['--teacher',str(TEACHER),'--weight-mode','confidence','--initial-predictions',str(CACHE)]
    if code=='E5-FD':args+=['--fd-weight',str(weight)]
    if smoke:args+=['--smoke-steps','3']
    with (ROOT/'logs'/f'{folder.name}-fd-five.log').open('a') as stream:
        subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)


def dry_run(weight):
    baseline=ROOT/'reproduction/runs/textzoom-dlrg/diagnostics/E3B-baseline'
    identity=RUNS/'diagnostics/FD-off';enabled=RUNS/'diagnostics/FD-on'
    for folder,value in [(identity,0.),(enabled,weight)]:
        if not (folder/'completed.json').exists():command('E5-FD',42,folder,value,True)
    a=torch.load(baseline/'last.pth',map_location='cpu',weights_only=False)
    b=torch.load(identity/'last.pth',map_location='cpu',weights_only=False)
    difference=max(float((a['state_dict'][k]-b['state_dict'][k]).abs().max()) for k in a['state_dict'])
    assert difference==0,'FD-off differs from frozen E3-B'
    assert a['optimizer']['state'].keys()==b['optimizer']['state'].keys()
    for key,row in a['optimizer']['state'].items():
        for name,value in row.items():
            other=b['optimizer']['state'][key][name]
            assert torch.equal(value,other) if torch.is_tensor(value) else value==other
    assert read(enabled/'completed.json')['teacher_unchanged']
    events=[json.loads(line) for line in (enabled/'events.jsonl').read_text().splitlines()]
    assert all(r['fd_loss']>0 and r['fd_lambda']==weight for r in events if r['event']=='train')
    save(OUT/'dry-run.json',{'status':'passed','fd_off_parameter_max_difference':difference,'fd_off_optimizer_exact_match':True,'three_step_enabled_teacher_unchanged':True,'lambda':weight,'baseline_reused':str(baseline)})


def evaluate_dev(code,seed,folder,kind):
    checkpoint=folder/(kind+'.pth');path=OUT/f'{code}-seed{seed}-{kind}.json'
    if path.exists():assert read(path)['checkpoint_sha256']==sha(checkpoint);return path
    model,_,decode=ctc_model('tiny',checkpoint);model=model.cuda().eval()
    pred=OUT/f'{code}-seed{seed}-{kind}-dev-predictions.jsonl';row=evaluate(model,decode,'dev','lr',pred)
    del model;torch.cuda.empty_cache()
    save(path,{'experiment':f'{code} · seed{seed} · 五种子开发验证','research_family':code if code!='E3-B' else 'E3-confidence','seed':seed,'checkpoint_kind':kind,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'input_protocol':'RGB bicubic 32x128 [-1,1]','normalization':'lower_alnum','evaluation_split':'development_only','predictions_glob':pred.name,'rows':[row]})
    return path


def collect(job,old=None):
    code,seed,folder=job['code'],job['seed'],local(job['folder'])
    cfg=read(folder/'config.json');done=read(folder/'completed.json')
    assert cfg['seed']==seed and done['global_step']==3900 and done['epochs']==30 and not done['smoke']
    reference=read(ROOT/'reproduction/runs/textzoom-e3/E3-B/config.json')
    for key in ['student_initial_sha256','batch_size','lr','epochs','samples','kd_weight','train_samples','dev_samples']:assert cfg[key]==reference[key],key
    if code!='E1':assert done['teacher_unchanged'] and cfg['teacher_state_sha256']==reference['teacher_state_sha256'] and cfg['weight_mode']=='confidence'
    if code=='E5-FD':assert cfg['fd_weight']==read(OUT/'calibration.json')['lambda']
    reports={kind:local(old['reports'][kind]) if old else evaluate_dev(code,seed,folder,kind) for kind in ['last','best']}
    rows={kind:read(path)['rows'][0] for kind,path in reports.items()}
    events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
    validation=[r for r in events if r['event']=='validation'];assert [r['epoch'] for r in validation]==list(range(1,31))
    best=max(validation,key=lambda r:r['metrics']['accuracy'])
    assert rows['last']['accuracy']==validation[-1]['metrics']['accuracy'] and rows['best']['accuracy']==best['metrics']['accuracy']
    if 'cer' in validation[-1]['metrics']:assert rows['last']['cer']==validation[-1]['metrics']['cer']
    last5=validation[-5:]
    return {'code':code,'seed':seed,'folder':str(folder),'reused':job['reused'],'reports':{k:str(v) for k,v in reports.items()},'best_epoch':best['epoch'],'last_accuracy_percent':100*rows['last']['accuracy'],'last_cer_percent':100*rows['last']['cer'],'best_accuracy_percent':100*rows['best']['accuracy'],'best_cer_percent':100*rows['best']['cer'],'last5_accuracy_percent':100*statistics.mean(r['metrics']['accuracy'] for r in last5),'last5_cer_percent':100*statistics.mean(r['metrics']['cer'] for r in last5) if all('cer' in r['metrics'] for r in last5) else None,'validation':validation,'teacher_unchanged':done['teacher_unchanged'] if code!='E1' else None,'steps':done['global_step']}


def main():
    OUT.mkdir(parents=True,exist_ok=True);RUNS.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        pilot=read(ROOT/'reproduction/results/textzoom/e3/locked-pilot.json')
        assert all(sha(ROOT/name)==value for name,value in pilot['source_sha256'].items())
        assert (OUT/'existing-paired-bootstrap.json').is_file(),'Run the zero-training paired audit first'
        if not (OUT/'calibration.json').exists():
            from reproduction.textzoom.calibrate_fd import main as calibrate
            calibrate()
        calibration=read(OUT/'calibration.json');weight=calibration['lambda']
        assert calibration['samples']==1024 and calibration['teacher_unchanged']
        sources=['reproduction/textzoom/train.py','reproduction/textzoom/reliability.py','reproduction/textzoom/train_fd.py','reproduction/textzoom/feature_distillation.py','reproduction/textzoom/calibrate_fd.py','reproduction/textzoom/paired_comparison.py','reproduction/textzoom/run_fd_five.py','reproduction/textzoom/report_fd_five.py','reproduction/tests/test_feature_distillation.py']
        protocol={'algorithm':'E5-FD','seeds':SEEDS,'methods':CODES,'reused_runs':6,'new_runs':9,'epochs':30,'steps_per_run':3900,'batch_size':128,'lr':1e-4,'weight_decay':.05,'kd_lambda':1.,'kd_samples':4,'kd_temperature':1.,'fd_lambda':weight,'fd_schedule':'constant from step1; original sample-KD first-epoch warmup unchanged','feature':'last encoder output B,256,4,32; cosine along channels then mean over4x32 grid; no projection; same paired spatial coordinates, not CTC character timing','interpolation':'bilinear teacher grid to student grid only if sizes differ; unused under current32x128 protocol','teacher':'original official Tiny HR, frozen','student':'same official Tiny initial checkpoint, LR, all parameters','loss':'supervised CTC on all16522 images + unchanged E3-B KD + lambda*sum(w*per_image_FD)/(sum(w)+1e-6)','calibration':'1024 training-only images, seed20261105, no optimizer; meanCTC/meanFD once; shared across5 seeds','calibration_sha256':sha(OUT/'calibration.json'),'data_audit_sha256':sha(ROOT/'reproduction/results/textzoom/data-audit.json'),'teacher_checkpoint_sha256':sha(TEACHER),'source_sha256':{name:sha(ROOT/name) for name in sources},'selection':'fixed30-epoch Last CER primary; Best earliest dev word-accuracy maximum secondary; no test inference','development_images':837,'continue_rule':'mean paired CER improvement versus E3-B >=0.3 percentage points AND at least4/5 positive seed differences; development screening, not a significance claim','otherwise':'stop all further method modifications; preserve artifacts and report uncertainty','inference':'10000 paired image percentile bootstrap; same IDs across methods/seeds; separate crossed seed+image bootstrap and paired seed t interval; exploratory on reused dev, no scene-cluster correction available','not_started':['TAG repetitions','DLRG variants','FD ablations','new data augmentation','Base teacher','test evaluation']}
        path=OUT/'locked-protocol.json'
        if path.exists():assert read(path)==protocol,'Five-seed protocol/source changed'
        else:save(path,protocol)
        old={(r['code'],r['seed']):r for r in read(ROOT/'reproduction/results/textzoom/e3-repeat/repeat-summary.json')['runs'] if r['code'] in ['E1','E3-B']}
        jobs=[]
        for seed in SEEDS:
            for code in CODES:
                reused=(code,seed) in old;folder=local(old[code,seed]['folder']) if reused else RUNS/f'{code}-seed{seed}'
                jobs.append({'code':code,'seed':seed,'folder':str(folder),'reused':reused,'status':'reused' if reused else 'queued'})
        status={'status':'dry_run','host_gpu':1,'seeds':SEEDS,'new_training_jobs':9,'reused_training_jobs':6,'jobs':jobs,'runs':[],'test_evaluated':False,'started_unix':time.time()}
        save(OUT/'summary.json',status)
        try:
            subprocess.run([sys.executable,'-m','unittest','reproduction.tests.test_feature_distillation','reproduction.tests.test_textzoom','-v'],cwd=ROOT,check=True)
            if not (OUT/'dry-run.json').exists():dry_run(weight)
            status['status']='running';save(OUT/'summary.json',status)
            for job in jobs:
                code,seed=job['code'],job['seed'];folder=local(job['folder'])
                if not job['reused'] and not (folder/'completed.json').exists():
                    job['status']='training';status['current']={'code':code,'seed':seed};save(OUT/'summary.json',status)
                    print('TRAIN',code,seed,flush=True);command(code,seed,folder,weight)
                job['status']='evaluating';save(OUT/'summary.json',status)
                status['runs'].append(collect(job,old.get((code,seed))));job['status']='complete';save(OUT/'summary.json',status)
                print('COLLECTED',code,seed,flush=True)
            status['status']='complete';status['current']=None;status['finished_unix']=time.time();save(OUT/'summary.json',status)
            from reproduction.textzoom.report_fd_five import main as report
            report();print('COMPLETE E5-FD five paired seeds',flush=True)
        except Exception as error:
            status['status']='failed';status['error']=str(error);save(OUT/'summary.json',status);raise

if __name__=='__main__':main()
