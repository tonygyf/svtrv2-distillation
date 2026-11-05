"""Fixed-budget three-seed E1/E2 controls. Additional algorithms are paused."""
import argparse,fcntl,json,os,subprocess,sys
from pathlib import Path
from reproduction.common import ROOT
SEEDS=[42,43,44]
OUT=ROOT/'reproduction/results/textzoom/followup'
TEACHER='weights/tiny/best.pth'
FAMILIES={'E1':('LR有监督微调',None),'E2':('HR→LR CTC序列KD',TEACHER)}
def run(args,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    print('RUN',args,flush=True)
    with log.open('a') as stream:subprocess.run([sys.executable,'-u','-m',*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
def experiment(family,seed):
    label,teacher=FAMILIES[family]
    if seed==42 and family in {'E1','E2'}:
        code='E1-lrft' if family=='E1' else 'E2-rawKD';folder=ROOT/f'reproduction/runs/textzoom/{code}'
        return {'family':family,'seed':seed,'folder':str(folder),'reports':{kind:str(ROOT/f'reproduction/results/textzoom/{code}-{kind}.json') for kind in ['last','best']},'reuse':'audited unchanged seed42 control'}
    code=f'{family}-seed{seed}';name=f'{family} {label} · seed {seed}';folder=ROOT/f'reproduction/runs/textzoom-followup/{code}'
    done=folder/'completed.json'
    if not done.exists():
        args=['reproduction.textzoom.train','--name',name,'--seed',str(seed),'--epochs','30','--output',str(folder)]
        if teacher:args+=['--teacher',teacher]
        run(args,ROOT/f'logs/textzoom-followup/{code}-train.log')
    config=json.loads((folder/'config.json').read_text());completion=json.loads(done.read_text())
    assert config['seed']==seed and completion['epochs']==30 and completion['global_step']==3900 and not completion['smoke']
    reports={}
    for kind in ['last','best']:
        report=OUT/f'{code}-{kind}.json'
        if not report.exists():
            run(['reproduction.textzoom.evaluate','--checkpoint',str(folder/f'{kind}.pth'),'--output',str(report),'--name',name,'--checkpoint-kind',kind],ROOT/f'logs/textzoom-followup/{code}-{kind}-evaluate.log')
            data=json.loads(report.read_text());data.update(experiment_family=family,seed=seed,normalization='lower_alnum',study='textzoom reliability and alignment three-seed study');report.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        reports[kind]=str(report)
    retention=OUT/f'{code}-standard-last.json'
    if not retention.exists():
        run(['reproduction.evaluate','--checkpoint',str(folder/'last.pth'),'--suite','all','--output',str(retention)],ROOT/f'logs/textzoom-followup/{code}-standard.log')
        data=json.loads(retention.read_text());data.update(experiment=name,experiment_family=family,seed=seed,checkpoint_kind='last',normalization='lower_alnum',input_protocol='official MSR test resize');retention.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    return {'family':family,'seed':seed,'folder':str(folder),'reports':reports,'standard_report':str(retention)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['repeat'],required=True);a=p.parse_args();os.chdir(ROOT);OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        families=['E1','E2'];rows=[]
        for seed in SEEDS:
            for family in families:
                row=experiment(family,seed);rows.append(row)
                (OUT/f'{a.phase}-progress.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
        (OUT/f'{a.phase}-completed.json').write_text(json.dumps({'phase':a.phase,'seeds':SEEDS,'experiments':rows,'status':'complete'},ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
