"""Single-GPU TextZoom controls, teacher adaptation and cross-quality KD."""
import fcntl,json,os,subprocess,sys
from pathlib import Path
from reproduction.common import ROOT

def run(args,log):
    print('RUN',args,flush=True)
    with (ROOT/'logs'/log).open('a') as stream:subprocess.run([sys.executable,'-u','-m',*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
def evaluate(name,checkpoint,stem,size='tiny',kind='last'):
    path=ROOT/f'reproduction/results/textzoom/{stem}.json'
    if path.exists():return
    run(['reproduction.textzoom.evaluate','--checkpoint',checkpoint,'--output',str(path),'--name',name,'--size',size,'--checkpoint-kind',kind],f'textzoom-{stem}-evaluate.log')
def main():
    os.chdir(ROOT)
    with (ROOT/'logs/textzoom-suite.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        evaluate('E0 官方Tiny','weights/tiny/best.pth','E0-official-tiny',kind='best')
        evaluate('E0 已复现Tiny','reproduction/runs/full/none/stage2/latest.pth','E0-reproduced-tiny')
        evaluate('参考 官方Base','weights/base/best.pth','reference-official-base',size='base',kind='best')
        teacher='reproduction/runs/textzoom/T-hrft/best.pth'
        experiments=[('E1-lrft','E1 LR有监督微调','lr',None),('T-hrft','T HR有监督微调教师','hr',None),('E2-rawKD','E2 原始HR教师→LR蒸馏','lr','weights/tiny/best.pth'),('E2-adaptedKD','E2T HR微调教师→LR蒸馏','lr',teacher)]
        for code,name,view,teacher_path in experiments:
            out=ROOT/f'reproduction/runs/textzoom/{code}'
            done=out/'completed.json'
            if not done.exists():
                args=['reproduction.textzoom.train','--name',name,'--view',view,'--epochs','30','--output',str(out)]
                if teacher_path:args+=['--teacher',teacher_path]
                run(args,f'textzoom-{code}-train.log')
            completion=json.loads(done.read_text());assert not completion['smoke'] and completion['epochs']==30
            for kind in ['last','best']:evaluate(name,str(out/f'{kind}.pth'),code+'-'+kind,kind=kind)
            retention=ROOT/f'reproduction/results/textzoom/{code}-standard-last.json'
            if not retention.exists():
                run(['reproduction.evaluate','--checkpoint',str(out/'last.pth'),'--suite','all','--output',str(retention)],f'textzoom-{code}-standard.log')
                payload=json.loads(retention.read_text());payload.update(experiment=name,project='svtrv2-distillation',checkpoint_kind='last',input_protocol='official MSR test resize')
                retention.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
        (ROOT/'reproduction/results/textzoom/suite-completed.json').write_text(json.dumps({'experiments':[x[0] for x in experiments],'epochs':30,'smoke':False},indent=2)+'\n')
if __name__=='__main__':main()
