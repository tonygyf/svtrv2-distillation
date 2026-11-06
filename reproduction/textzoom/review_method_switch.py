"""Read existing test predictions only; difficulty audit is post-hoc, not model selection."""
import csv,hashlib,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'reproduction/results/textzoom'
OUT=BASE/'method-review'

def norm(s):return ''.join(c for c in s.lower() if c in 'abcdefghijklmnopqrstuvwxyz0123456789')
def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):new.append(min(new[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]
def read_predictions(path,view,subset):
    result={}
    for line in path.read_text().splitlines():
        r=json.loads(line);key=r['sample_id']
        assert key not in result and r['view']==view and key.startswith('test/'+subset+'/')
        gt,p=norm(r['ground_truth']),norm(r['prediction'])
        result[key]=(gt,p,distance(gt,p))
    return result

def main():
    OUT.mkdir(exist_ok=True);sources={};detail=[]
    def load(path,view,subset):
        sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        return read_predictions(path,view,subset)
    for split,n in [('easy',1619),('medium',1411),('hard',1343)]:
        teacher=load(BASE/f'E0-official-tiny-{split}-hr-predictions.jsonl','hr',split)
        rawlr=load(BASE/f'E0-official-tiny-{split}-lr-predictions.jsonl','lr',split)
        assert len(teacher)==n and teacher.keys()==rawlr.keys()
        for seed in [42,43,44]:
            stem=BASE/'E1-lrft-last' if seed==42 else BASE/'followup'/f'E1-seed{seed}-last'
            student=load(Path(str(stem)+f'-{split}-lr-predictions.jsonl'),'lr',split)
            studenthr=load(Path(str(stem)+f'-{split}-hr-predictions.jsonl'),'hr',split)
            assert teacher.keys()==student.keys()==studenthr.keys()
            assert all(teacher[k][0]==student[k][0]==studenthr[k][0]==rawlr[k][0] for k in teacher)
            chars=sum(len(v[0]) for v in teacher.values())
            def acc(d):return 100*sum(v[0]==v[1] for v in d.values())/n
            def cer(d):return 100*sum(v[2] for v in d.values())/chars
            tonly=sum(teacher[k][0]==teacher[k][1] and student[k][0]!=student[k][1] for k in teacher)
            sonly=sum(teacher[k][0]!=teacher[k][1] and student[k][0]==student[k][1] for k in teacher)
            bothwrong=sum(teacher[k][0]!=teacher[k][1] and student[k][0]!=student[k][1] for k in teacher)
            detail.append(dict(subset=split,seed=seed,samples=n,characters=chars,teacher_hr_accuracy=acc(teacher),raw_lr_accuracy=acc(rawlr),e1_lr_accuracy=acc(student),e1_hr_accuracy=acc(studenthr),teacher_hr_cer=cer(teacher),e1_lr_cer=cer(student),gap_pp=acc(teacher)-acc(student),teacher_only_correct=tonly,student_only_correct=sonly,both_wrong=bothwrong,teacher_correct_student_error_percent=100*tonly/(tonly+bothwrong)))
    aggregate=[]
    for split in ['easy','medium','hard']:
        rows=[r for r in detail if r['subset']==split];item={'subset':split,'samples':rows[0]['samples'],'seeds':[42,43,44]}
        for key in rows[0]:
            if key in ['subset','seed','samples']:continue
            vals=[r[key] for r in rows];item[key+'_mean']=statistics.mean(vals);item[key+'_std']=statistics.stdev(vals)
        aggregate.append(item)
    result={'status':'complete','scope':'historical_test_posthoc_only','new_training':False,'new_inference':False,'teacher':'official Tiny on HR','student':'E1 Tiny fixed Last on LR; seeds42/43/44; no test predictions for123/2024 used','aggregate':aggregate,'per_seed':detail,'source_sha256':sources,'limits':['easy/medium/hard are official test subsets; dev837 has no equivalent supplied split.','This is an explanation of already viewed test data; do not select methods, thresholds or hyperparameters from these results.','Teacher/student gap is not a recoverability bound or causal evidence.','No improvement in one single-layer FD setup does not invalidate all feature distillation.','Equal feature dimensions do not guarantee semantic registration.']}
    (OUT/'diagnosis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    with (OUT/'difficulty-by-seed.csv').open('w') as f:
        w=csv.DictWriter(f,list(detail[0]),lineterminator='\n');w.writeheader();w.writerows(detail)
    print(json.dumps(aggregate,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
