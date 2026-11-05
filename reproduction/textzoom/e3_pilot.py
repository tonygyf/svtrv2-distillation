"""One-seed E3 pilot: fixed protocol, train diagnostics, development-only evaluation."""
import fcntl,hashlib,json,statistics,subprocess,sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs,normalize
from reproduction.textzoom.evaluate import evaluate,decode_logits
from reproduction.textzoom.reliability import sequence_confidence

OUT=ROOT/'reproduction/results/textzoom/e3'
RUNS=ROOT/'reproduction/runs/textzoom-e3'
TEACHER=ROOT/'weights/tiny/best.pth'

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)

def prepare():
    folder=RUNS/'diagnostics';folder.mkdir(parents=True,exist_ok=True)
    signature={'teacher_sha256':sha(TEACHER),'split_sha256':sha(OUT.parent/'data-audit.json'),'input_protocol':'RGB bicubic 32x128 [-1,1]','precision':'bf16 eval for train reliability and initial student reference'}
    if (folder/'completed.json').exists():
        assert read(folder/'completed.json')['signature']==signature
        return folder,read(folder/'completed.json')['statistics']
    seed_everything(42);model,_,decode=ctc_model('tiny',TEACHER);model=model.cuda().eval().requires_grad_(False);cache={}
    handle=model.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()))
    stats={}
    for partition in ['train','dev']:
        counts={'samples':0,'teacher_correct':0,'teacher_wrong':0,'gated_initial_student_correct':0,'teacher_blank':0,'confidence_sum':0.,'confidence_correct_sum':0.,'confidence_wrong_sum':0.}
        path=folder/(partition+'-reliability.jsonl');tmp=path.with_suffix('.tmp')
        with tmp.open('w') as stream,torch.inference_mode():
            for batch in DataLoader(Pairs(partition),batch_size=128,num_workers=4,shuffle=False):
                with torch.autocast('cuda',dtype=torch.bfloat16):model(batch['hr'].cuda())
                hr=cache.pop('logits');teacher_preds=decode_logits(hr,decode.character);confidence=sequence_confidence(hr).cpu().tolist()
                with torch.autocast('cuda',dtype=torch.bfloat16):model(batch['lr'].cuda())
                student_preds=decode_logits(cache.pop('logits'),decode.character)
                for key,gt,tp,sp,conf in zip(batch['id'],batch['word'],teacher_preds,student_preds,confidence):
                    correct=normalize(tp)==normalize(gt);initial=normalize(sp)==normalize(gt)
                    row={'sample_id':key,'ground_truth':gt,'teacher_prediction':tp,'teacher_correct':correct,'teacher_confidence':conf,'initial_student_prediction':sp,'initial_student_correct':initial}
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n')
                    counts['samples']+=1;counts['teacher_correct']+=correct;counts['teacher_wrong']+=not correct;counts['gated_initial_student_correct']+=not correct and initial;counts['teacher_blank']+=tp=='';counts['confidence_sum']+=conf;counts['confidence_correct_sum' if correct else 'confidence_wrong_sum']+=conf
        tmp.replace(path);stats[partition]=counts;print('PREPARED',partition,counts,flush=True)
    handle.remove();del model
    save(folder/'completed.json',{'signature':signature,'statistics':stats})
    return folder,stats

def dev_report(code,folder,kind):
    path=OUT/f'{code}-{kind}.json';checkpoint=folder/(kind+'.pth')
    if path.exists():
        report=read(path);assert report['checkpoint_sha256']==sha(checkpoint);return report
    model,_,decode=ctc_model('tiny',checkpoint);model=model.cuda().eval()
    predictions=OUT/f'{code}-{kind}-dev-predictions.jsonl'
    row=evaluate(model,decode,'dev','lr',predictions);del model
    report={'experiment':code+' · seed42 · 开发验证','research_family':{'E3-A':'E3-correct','E3-B':'E3-confidence'}.get(code,code),'seed':42,'checkpoint_kind':kind,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'input_protocol':'RGB bicubic 32x128 [-1,1]','normalization':'lower_alnum','evaluation_split':'development_only','predictions_glob':predictions.name,'rows':[row]}
    save(path,report);return report

def cases(path):return {r['sample_id']:r for r in [json.loads(l) for l in path.open()]}
def final_diagnostics(code,kind,baseline):
    current=cases(OUT/f'{code}-{kind}-dev-predictions.jsonl');assert current.keys()==baseline.keys()
    groups={}
    for key,r in current.items():
        b=baseline[key];assert b['ground_truth']==r['ground_truth'];group='all'
        for group in ['all','teacher_correct' if INIT_DEV[key]['teacher_correct'] else 'teacher_wrong']:
            row=groups.setdefault(group,{'samples':0,'gains':0,'harms':0,'baseline_correct':0,'candidate_correct':0})
            row['samples']+=1;row['gains']+=not b['correct'] and r['correct'];row['harms']+=b['correct'] and not r['correct'];row['baseline_correct']+=b['correct'];row['candidate_correct']+=r['correct']
    return groups

def main():
    global INIT_DEV
    OUT.mkdir(parents=True,exist_ok=True);RUNS.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        protocol={'stage':'E3 minimal development pilot','seed':42,'epochs':30,'updates':3900,'batch_size':128,'student_initialization':str(TEACHER),'teacher':'same frozen original Tiny, HR only','teacher_sha256':sha(TEACHER),'split_sha256':sha(OUT.parent/'data-audit.json'),'optimizer':'AdamW lr1e-4 wd0.05 cosine3900 gradclip5 bf16','ctc_samples':4,'kd_lambda':1.,'warmup':'first epoch','E3-A':'1[normalize(greedy teacher HR)==normalize(training GT)]','E3-B':'exp(log P_CTC(greedy teacher HR transcript)/max(length,1)); no fitted threshold','reduction':'sum(w_i * KD_i)/sum(w_i); all-zero batch KD=0; supervised CTC all samples','selection':'earliest maximal dev word accuracy; primary fixed-budget Last; secondary Best and final5 validation accuracy','promotion_checks':['Last dev CER < E2 Last','Last dev word accuracy >= E2 Last','mean final5 dev word accuracy >= E2','Best dev word accuracy >= E2 Best'],'promotion_limit':'one seed is exploratory; no automatic multi-seed expansion; seed stability unproven','test_usage':'no test inference, metrics or thresholds for new E3 variants','variants':['E3-A','E3-B'],'source_sha256':{name:sha(ROOT/name) for name in ['reproduction/textzoom/train.py','reproduction/textzoom/reliability.py']}}
        fixed=OUT/'locked-pilot.json'
        if fixed.exists():assert read(fixed)==protocol,'Pilot protocol changed; use a new explicit study'
        else:save(fixed,protocol)
        folder,stats=prepare();INIT_DEV=cases(folder/'dev-reliability.jsonl')
        controls={'E1':ROOT/'reproduction/runs/textzoom/E1-lrft','E2':ROOT/'reproduction/runs/textzoom/E2-rawKD'}
        summary={'status':'running','stage':'development_only','seed':42,'statistics':stats,'runs':[],'test_evaluated':False}
        def update(code,run):
            done=read(run/'completed.json');cfg=read(run/'config.json');assert done['global_step']==3900 and done['epochs']==30 and cfg['seed']==42
            rows={kind:dev_report(code,run,kind)['rows'][0] for kind in ['last','best']}
            events=[json.loads(l) for l in (run/'events.jsonl').read_text().splitlines()];val=[r for r in events if r['event']=='validation'];assert len(val)==30
            row={'code':code,'last_accuracy_percent':100*rows['last']['accuracy'],'last_cer_percent':100*rows['last']['cer'],'best_accuracy_percent':100*rows['best']['accuracy'],'best_cer_percent':100*rows['best']['cer'],'last5_accuracy_percent':100*statistics.mean(v['metrics']['accuracy'] for v in val[-5:]),'validation':[{'epoch':v['epoch'],'accuracy_percent':100*v['metrics']['accuracy'],'cer_percent':100*v['metrics']['cer'] if 'cer' in v['metrics'] else None} for v in val],'teacher_unchanged':done['teacher_unchanged'] if cfg['teacher'] else None,'train_reliability':[r for r in events if r['event']=='reliability']}
            summary['runs'].append(row);save(OUT/'pilot-summary.json',summary)
        for code,run in controls.items():update(code,run)
        baseline=cases(OUT/'E1-last-dev-predictions.jsonl');kd_baseline=cases(OUT/'E2-last-dev-predictions.jsonl')
        for code,mode in [('E3-A','correct'),('E3-B','confidence')]:
            run=RUNS/code
            if not (run/'completed.json').exists():
                command=[sys.executable,'-u','-m','reproduction.textzoom.train','--name',code+' '+('教师正确性门控' if mode=='correct' else '教师置信度加权')+' · seed42 · 开发验证','--seed','42','--epochs','30','--teacher',str(TEACHER),'--weight-mode',mode,'--initial-predictions',str(folder/'train-reliability.jsonl'),'--output',str(run)]
                print('TRAIN',code,flush=True)
                with (ROOT/f'logs/textzoom-e3-{code}.log').open('a') as stream:subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
            update(code,run)
        e2=next(r for r in summary['runs'] if r['code']=='E2')
        for row in summary['runs']:
            code=row['code'];row['vs_E1']=final_diagnostics(code,'last',baseline);row['vs_E2']=final_diagnostics(code,'last',kd_baseline)
            if code.startswith('E3'):
                checks=[row['last_cer_percent']<e2['last_cer_percent'],row['last_accuracy_percent']>=e2['last_accuracy_percent'],row['last5_accuracy_percent']>=e2['last5_accuracy_percent'],row['best_accuracy_percent']>=e2['best_accuracy_percent']]
                row['promotion_checks']=checks;row['exploratory_candidate']=all(checks)
        summary['status']='complete';summary['decision']='Only exploratory candidates are identified; do not launch formal repetitions or E4/E5/E6 automatically.';save(OUT/'pilot-summary.json',summary)
        print(json.dumps({'status':'complete','runs':[{k:v for k,v in r.items() if k not in ['validation','train_reliability','vs_E1','vs_E2']} for r in summary['runs']]},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
