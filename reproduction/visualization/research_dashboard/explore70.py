"""One development page for a bounded quality-auxiliary experiment queue."""
import json,statistics
from pathlib import Path
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse

ROOT=Path('/home/gyf/svtrv2-distillation');OUT=ROOT/'reproduction/results/textzoom/explore70-v1'
REPEAT=OUT.parent/'aq-repeat';DIAGNOSIS=OUT.parent/'aq-diagnosis'
CODES=['Aligned-E1','Domain-L','StageAux-S1','Order-Reverse','Order-Mixed','End-HMH','AQ-Rank','AQ-Shuffle']

def folder(code,seed):
    if code not in CODES or seed not in [42,43,44]:raise HTTPException(400,'无效方法或种子')
    parent='textzoom-explore70' if code.startswith('AQ-') else 'textzoom-endpoint' if code.startswith('End-') else 'textzoom-order' if code.startswith('Order-') else 'textzoom-domain' if code.startswith('Domain-') else 'textzoom-aligned' if code=='Aligned-E1' else 'textzoom-staged-aux'
    return ROOT/f'reproduction/runs/{parent}/{code}-seed{seed}'

def events(path):
    result=[];p=path/'events.jsonl'
    if p.exists():
        for line in p.read_text().splitlines():
            try:result.append(json.loads(line))
            except json.JSONDecodeError:pass
    return result

def make_router(error_loader):
    router=APIRouter()
    @router.get('/api/explore70')
    def data():
        current=REPEAT if (REPEAT/'protocol.json').exists() else OUT
        p=current/'comparison.json';result=json.loads(p.read_text()) if p.exists() else dict(rows=[],summary={},comparisons=[])
        if not p.exists():
            for code in CODES:
                for seed in [42,43,44]:
                    path=folder(code,seed)
                    if not (path/'completed.json').exists():continue
                    val=[r for r in events(path) if r['event']=='validation']
                    for kind,r in [('last',val[-1]),('best',max(val,key=lambda r:r['metrics']['accuracy']))]:result['rows'].append(dict(code=code,seed=seed,kind=kind,epoch=r['epoch'],accuracy=100*r['metrics']['accuracy'],cer=100*r['metrics']['cer']))
            for kind in ['last','best']:
                result['summary'][kind]=[]
                for code in CODES:
                    rows=[r for r in result['rows'] if r['code']==code and r['kind']==kind]
                    if not rows:continue
                    item=dict(code=code,n=len(rows),seeds=[r['seed'] for r in rows])
                    for key in ['accuracy','cer']:
                        values=[r[key] for r in rows];item[key+'_mean']=statistics.mean(values);item[key+'_std']=statistics.stdev(values) if len(values)>1 else None
                    result['summary'][kind].append(item)
        p=current/'progress.json';result['progress']=json.loads(p.read_text()) if p.exists() else None
        for key,p in [('independent_validation',OUT/'independent-validation-register.json'),('diagnosis',DIAGNOSIS/'diagnosis.json')]:
            result[key]=json.loads(p.read_text()) if p.exists() else None
        exposure=ROOT/'reproduction/results/estr/fixed-20261113/exposure-ledger.json'
        extension=ROOT/'reproduction/results/estr/base-curriculum-20261113/exposure-ledger.json'
        if extension.exists():exposure=extension
        if result['independent_validation'] is not None and exposure.exists():
            result['independent_validation']['latest_evaluation']=json.loads(exposure.read_text())
        if current==REPEAT and (OUT/'comparison.json').exists():
            old=json.loads((OUT/'comparison.json').read_text());comparisons={r['key']:r for r in old.get('comparisons',[])}
            comparisons.update({r['key']:r for r in result.get('comparisons',[])});result['comparisons']=list(comparisons.values())
        result['stage']='replication' if current==REPEAT else 'seed42_exploration'
        return result
    @router.get('/api/explore70/curves')
    def curves(code:str='AQ-Rank',seed:int=42):
        rows=events(folder(code,seed));return dict(training=[r for r in rows if r['event']=='train'],validation=[r for r in rows if r['event']=='validation'],quality=[r for r in rows if r['event']=='transfer_epoch'])
    @router.get('/api/explore70/errors')
    def errors(candidate:str='AQ-Rank',control:str='AQ-Shuffle',seed:int=42,kind:str='last',category:str='all',offset:int=0,limit:int=15):
        return error_loader(folder(candidate,seed),folder(control,seed),kind,category,offset,limit)
    @router.get('/api/explore70/export.{kind}')
    def export(kind:str):
        current=REPEAT if (REPEAT/'protocol.json').exists() else OUT
        if kind=='original':return FileResponse(OUT/'中文实验总结.md',filename='seed42探索与HMH复核.md')
        diagnosis=dict(diagnosis='中文机制诊断.md',cases='changed-cases.csv',groups='dev-groups.csv',thresholds='quality-rank-thresholds.csv')
        if kind in diagnosis:
            path=DIAGNOSIS/diagnosis[kind]
            if not path.exists():raise HTTPException(404,'诊断尚未生成')
            return FileResponse(path,filename=path.name)
        mapping=dict(json='comparison.json',report='中文三种子复核.md' if current==REPEAT else '中文实验总结.md',csv='metrics.csv',paired='paired-differences.csv',protocol='protocol.json',validation='independent-validation-register.json')
        if kind not in mapping:raise HTTPException(404,'未知导出')
        path=(OUT if kind=='validation' else current)/mapping[kind]
        if not path.exists():raise HTTPException(404,'尚未生成')
        return FileResponse(path,filename=path.name)
    return router
