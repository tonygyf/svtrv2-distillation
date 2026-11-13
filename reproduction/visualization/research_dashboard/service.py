"""Lightweight read-only OCR comparison dashboard beside native SwanLab."""
import asyncio,csv,gzip,io,json,math,re,statistics,threading
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI,HTTPException,Query
from fastapi.responses import FileResponse,Response
from fastapi.staticfiles import StaticFiles
from .registry import Registry,BASE
from .archive import PROOFS
registry=Registry();lock=threading.Lock();HERE=Path(__file__).parent
image_envs={};image_env_lock=threading.Lock()

def refresh():
    with lock:registry.refresh()
@asynccontextmanager
async def lifespan(app):
    await asyncio.to_thread(refresh)
    async def watch():
        while True:
            await asyncio.sleep(60)
            try:await asyncio.to_thread(refresh)
            except Exception as e:print('SCAN ERROR',type(e).__name__,str(e),flush=True)
    task=asyncio.create_task(watch());yield;task.cancel()
app=FastAPI(title='OCR 科研实验看板',lifespan=lifespan)
app.mount('/static',StaticFiles(directory=HERE/'static'),name='static')
@app.get('/')
def home():return FileResponse(HERE/'static/index.html')
def catalog_for(proof=''):
    if not proof:return registry.catalog
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',proof):raise HTTPException(400,'无效归档标识')
    path=PROOFS/proof/'catalog.json'
    if not path.is_file():raise HTTPException(404,'归档不存在')
    return json.loads(path.read_text())
@app.get('/focused')
def focused(view:str='current'):return FileResponse(HERE/('static/drop_path_factorial.html' if view in ['current','drop-path'] else 'static/conditional_kd.html' if view=='conditional-kd' else 'static/moment_kd.html' if view=='moment-kd' else 'static/length_intervention.html' if view=='length-intervention' else 'static/base_curriculum.html' if view=='base-curriculum' else 'static/explore70.html' if view=='explore70' else 'static/focused.html' if view in ['archive','attribution'] else 'static/geometry.html' if view=='geometry' else 'static/alignment.html' if view=='alignment' else 'static/domain.html' if view=='domain' else 'static/staged_aux.html' if view=='staged' else 'static/staged_repeat.html' if view=='repeat' else 'static/order.html' if view=='order' else 'static/order_repeat.html' if view=='order-repeat' else 'static/endpoint.html'))
REPEAT=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/staged-aux-repeat')
repeat_dev_ids=None
REPEAT_CODES=['Aligned-E1','Domain-H','Domain-HK','StageAux-S1','StageAux-S2']
def repeat_folder(code,seed):
    if code not in REPEAT_CODES or seed not in [42,43,44]:raise HTTPException(400,'无效实验或种子')
    base='textzoom-aligned' if code=='Aligned-E1' else 'textzoom-domain' if code.startswith('Domain-') else 'textzoom-staged-aux'
    return Path('/home/gyf/svtrv2-distillation/reproduction/runs')/base/f'{code}-seed{seed}'
def repeat_events(folder):
    p=folder/'events.jsonl';result=[]
    if p.exists():
        for line in p.read_text().splitlines():
            try:result.append(json.loads(line))
            except json.JSONDecodeError:pass
    return result
ORDER=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/order-controls')
ORDER_CODES=['Order-Reverse','Order-MR','Order-Mixed']
ORDER_REPEAT=ORDER.parent/'order-repeat'
ORDER_REPEAT_CODES=['Aligned-E1','Domain-H','StageAux-S1','Order-Reverse','Order-Mixed','Domain-L']
def order_repeat_folder(code,seed):
    if code not in ORDER_REPEAT_CODES or seed not in [42,43,44]:raise HTTPException(400,'无效实验或种子')
    base='textzoom-order' if code.startswith('Order-') else 'textzoom-aligned' if code=='Aligned-E1' else 'textzoom-domain' if code.startswith('Domain-') else 'textzoom-staged-aux'
    return Path('/home/gyf/svtrv2-distillation/reproduction/runs')/base/f'{code}-seed{seed}'
@app.get('/api/order-repeat')
def order_repeat_data():
    progress=json.loads((ORDER_REPEAT/'progress.json').read_text()) if (ORDER_REPEAT/'progress.json').exists() else dict(status='checking',jobs=[])
    path=ORDER_REPEAT/'comparison.json'
    if path.exists():data=json.loads(path.read_text())
    else:
        rows=[];summary={}
        for code in ORDER_REPEAT_CODES:
            for seed in ([42] if code=='Domain-L' else [42,43,44]):
                folder=order_repeat_folder(code,seed)
                if not (folder/'completed.json').exists():continue
                vals=[r for r in repeat_events(folder) if r['event']=='validation']
                for kind,r in [('last',vals[-1]),('best',max(vals,key=lambda r:r['metrics']['accuracy']))]:
                    rows.append(dict(code=code,seed=seed,kind=kind,epoch=r['epoch'],accuracy=100*r['metrics']['accuracy'],cer=100*r['metrics']['cer']))
        for kind in ['last','best']:
            summary[kind]=[]
            for code in ORDER_REPEAT_CODES:
                selected=[r for r in rows if r['code']==code and r['kind']==kind]
                if not selected:continue
                item=dict(code=code,n=len(selected),seeds=[r['seed'] for r in selected])
                for key in ['accuracy','cer']:
                    values=[r[key] for r in selected];item[key+'_mean']=statistics.mean(values);item[key+'_std']=statistics.stdev(values) if len(values)>1 else None
                summary[kind].append(item)
        data=dict(rows=rows,summary=summary,comparisons=[],decision=None)
    data['progress']=progress;data['audits']=[json.loads(p.read_text()) for p in sorted(ORDER_REPEAT.glob('audit-*.json'))]
    data['gpu_release']=json.loads((ORDER_REPEAT/'gpu-release.json').read_text()) if (ORDER_REPEAT/'gpu-release.json').exists() else None
    return data
@app.get('/api/order-repeat/curves')
def order_repeat_curves(code:str='Order-Reverse',seed:int=42):
    rows=repeat_events(order_repeat_folder(code,seed));return dict(training=[r for r in rows if r['event']=='train'],validation=[r for r in rows if r['event']=='validation'])
@app.get('/api/order-repeat/errors')
def order_repeat_errors(candidate:str='Order-Reverse',control:str='StageAux-S1',seed:int=42,kind:str='last',category:str='all',offset:int=0,limit:int=20):
    a,b=order_repeat_folder(candidate,seed),order_repeat_folder(control,seed)
    if seed!=42 and 'Domain-L' in [candidate,control]:return dict(available=False,total=0,rows=[])
    return paired_error_data(a,b,kind,category,offset,limit)
@app.get('/api/order-repeat/export.{kind}')
def order_repeat_export(kind:str):
    names={'json':'comparison.json','report':'中文总结报告.md','csv':'metrics.csv','paired':'paired-differences.csv','errors':'error-cases.jsonl.gz','protocol':'protocol.json','release':'gpu-release.json'}
    if kind not in names:raise HTTPException(404,'未知导出')
    path=ORDER_REPEAT/names[kind]
    if not path.exists():raise HTTPException(404,'尚未生成')
    return FileResponse(path,filename=path.name)
ENDPOINT=ORDER.parent/'endpoint-controls'
ENDPOINT_CODES=['Aligned-E1','Domain-L','StageAux-S1','Order-Reverse','End-HLM','End-MLH','End-HMH']
def endpoint_folder(code,seed):
    if code not in ENDPOINT_CODES or seed not in [42,43,44]:raise HTTPException(400,'无效实验或种子')
    base='textzoom-endpoint' if code.startswith('End-') else 'textzoom-order' if code.startswith('Order-') else 'textzoom-domain' if code.startswith('Domain-') else 'textzoom-aligned' if code=='Aligned-E1' else 'textzoom-staged-aux'
    return Path('/home/gyf/svtrv2-distillation/reproduction/runs')/base/f'{code}-seed{seed}'
@app.get('/api/endpoint')
def endpoint_data():
    progress=json.loads((ENDPOINT/'progress.json').read_text()) if (ENDPOINT/'progress.json').exists() else dict(status='checking',jobs=[])
    path=ENDPOINT/'comparison.json'
    if path.exists():data=json.loads(path.read_text())
    else:
        rows=[];summary={}
        for code in ENDPOINT_CODES:
            for seed in ([42] if code.startswith('End-') else [42,43,44]):
                folder=endpoint_folder(code,seed)
                if not (folder/'completed.json').exists():continue
                vals=[r for r in repeat_events(folder) if r['event']=='validation']
                for kind,r in [('last',vals[-1]),('best',max(vals,key=lambda r:r['metrics']['accuracy']))]:
                    rows.append(dict(code=code,seed=seed,kind=kind,epoch=r['epoch'],accuracy=100*r['metrics']['accuracy'],cer=100*r['metrics']['cer']))
        for kind in ['last','best']:
            summary[kind]=[]
            for code in ENDPOINT_CODES:
                selected=[r for r in rows if r['code']==code and r['kind']==kind]
                if not selected:continue
                item=dict(code=code,n=len(selected),seeds=[r['seed'] for r in selected])
                for key in ['accuracy','cer']:
                    values=[r[key] for r in selected];item[key+'_mean']=statistics.mean(values);item[key+'_std']=statistics.stdev(values) if len(values)>1 else None
                summary[kind].append(item)
        data=dict(rows=rows,summary=summary,comparisons=[],decision=None)
    data['progress']=progress;data['audits']=[json.loads(p.read_text()) for p in sorted(ENDPOINT.glob('audit-*.json'))]
    data['gpu_release']=json.loads((ENDPOINT/'gpu-release.json').read_text()) if (ENDPOINT/'gpu-release.json').exists() else None
    return data
@app.get('/api/endpoint/curves')
def endpoint_curves(code:str='Domain-L',seed:int=42):
    rows=repeat_events(endpoint_folder(code,seed));return dict(training=[r for r in rows if r['event']=='train'],validation=[r for r in rows if r['event']=='validation'])
@app.get('/api/endpoint/errors')
def endpoint_errors(candidate:str='Order-Reverse',control:str='Domain-L',seed:int=42,kind:str='last',category:str='all',offset:int=0,limit:int=20):
    return paired_error_data(endpoint_folder(candidate,seed),endpoint_folder(control,seed),kind,category,offset,limit)
@app.get('/api/endpoint/export.{kind}')
def endpoint_export(kind:str):
    names={'json':'comparison.json','report':'中文总结报告.md','csv':'metrics.csv','paired':'paired-differences.csv','epochs':'epoch-differences.csv','errors':'error-cases.jsonl.gz','protocol':'protocol.json','release':'gpu-release.json','preflight':'preflight.json'}
    if kind not in names:raise HTTPException(404,'未知导出')
    path=ENDPOINT/names[kind]
    if not path.exists():raise HTTPException(404,'尚未生成')
    return FileResponse(path,filename=path.name)
def order_folder(code):
    if code in ORDER_CODES:return Path('/home/gyf/svtrv2-distillation/reproduction/runs/textzoom-order')/(code+'-seed42')
    if code in ['StageAux-S1','Domain-H','Domain-L','Aligned-E1']:return repeat_folder(code,42) if code!='Domain-L' else Path('/home/gyf/svtrv2-distillation/reproduction/runs/textzoom-domain/Domain-L-seed42')
    raise HTTPException(400,'无效顺序对照')
@app.get('/api/order')
def order_data():
    p=ORDER/'suite.json';data=json.loads(p.read_text()) if p.exists() else dict(status='checking',jobs=[],references=[])
    p=ORDER/'analysis.json';data['analysis']=json.loads(p.read_text()) if p.exists() else None
    data['rows']=[]
    for code in ['StageAux-S1','Domain-H','Domain-L','Aligned-E1']+ORDER_CODES:
        folder=order_folder(code)
        if not (folder/'completed.json').exists():continue
        vals=[r for r in repeat_events(folder) if r['event']=='validation']
        for kind,r in [('last',vals[-1]),('best',max(vals,key=lambda r:r['metrics']['accuracy']))]:data['rows'].append(dict(code=code,kind=kind,accuracy=100*r['metrics']['accuracy'],cer=100*r['metrics']['cer']))
    data['release']=json.loads((ORDER/'gpu-release.json').read_text()) if (ORDER/'gpu-release.json').exists() else None
    return data
@app.get('/api/order/errors')
def order_errors(control:str='Order-Mixed',kind:str='last',category:str='all'):
    if kind not in ['last','best'] or category not in ['all','corrected','regressed','both_wrong']:raise HTTPException(400,'无效筛选')
    files=[order_folder(code)/f'{kind}-dev-predictions.jsonl' for code in ['StageAux-S1',control]]
    if not all(p.exists() for p in files):return dict(available=False,rows=[])
    maps=[{r['sample_id']:r for r in map(json.loads,p.read_text().splitlines())} for p in files];assert maps[0].keys()==maps[1].keys();rows=[];counts=dict(corrected=0,regressed=0,both_wrong=0)
    for key in sorted(maps[0]):
        a,b=maps[0][key],maps[1][key]
        if a['correct'] and b['correct']:continue
        tag='corrected' if a['correct'] else 'regressed' if b['correct'] else 'both_wrong';counts[tag]+=1
        if category=='all' or category==tag:rows.append(dict(sample_id=key,ground_truth=a['ground_truth'],candidate_prediction=a['prediction'],control_prediction=b['prediction'],candidate_edits=a['edits'],control_edits=b['edits'],category=tag))
    return dict(available=True,counts=counts,total=len(rows),rows=rows[:25])
@app.get('/api/order/export.{kind}')
def order_export(kind:str):
    names={'json':'analysis.json','report':'中文报告.md','csv':'metrics.csv','protocol':'protocol.json','preflight':'preflight.json'}
    if kind not in names:raise HTTPException(404,'未知导出')
    p=ORDER/names[kind]
    if not p.exists():raise HTTPException(404,'尚未生成')
    return FileResponse(p,filename=p.name)
@app.get('/api/staged-repeat')
def staged_repeat():
    progress=json.loads((REPEAT/'progress.json').read_text()) if (REPEAT/'progress.json').exists() else dict(status='checking',jobs=[])
    if (REPEAT/'comparison.json').exists():data=json.loads((REPEAT/'comparison.json').read_text())
    else:
        rows=[];summary={}
        for code in REPEAT_CODES:
            for seed in [42,43,44]:
                folder=repeat_folder(code,seed)
                if not (folder/'completed.json').exists():continue
                vals=[r for r in repeat_events(folder) if r['event']=='validation']
                if not vals:continue
                for kind,r in [('last',vals[-1]),('best',max(vals,key=lambda r:r['metrics']['accuracy']))]:
                    rows.append(dict(code=code,seed=seed,kind=kind,epoch=r['epoch'],accuracy=100*r['metrics']['accuracy'],cer=100*r['metrics']['cer']))
        for kind in ['last','best']:
            summary[kind]=[]
            for code in REPEAT_CODES:
                selected=[r for r in rows if r['code']==code and r['kind']==kind]
                if not selected:continue
                r=dict(code=code,n=len(selected),seeds=[r['seed'] for r in selected])
                for key in ['accuracy','cer']:
                    v=[r[key] for r in selected];r[key+'_mean']=statistics.mean(v);r[key+'_std']=statistics.stdev(v) if len(v)>1 else None
                summary[kind].append(r)
        data=dict(summary=summary,rows=rows,comparisons=[],decision=None)
    data['progress']=progress
    data['audits']=[json.loads(p.read_text()) for p in sorted(REPEAT.glob('audit-*.json'))]
    data['gpu_release']=json.loads((REPEAT/'gpu-release.json').read_text()) if (REPEAT/'gpu-release.json').exists() else None
    return data
@app.get('/api/staged-repeat/curves')
def repeat_curves(code:str='StageAux-S1',seed:int=42):
    rows=repeat_events(repeat_folder(code,seed));return dict(training=[r for r in rows if r['event']=='train'],validation=[r for r in rows if r['event']=='validation'])
@app.get('/api/staged-repeat/errors')
def repeat_errors(candidate:str='StageAux-S1',control:str='Domain-H',seed:int=42,kind:str='last',category:str='all',offset:int=0,limit:int=20):
    return paired_error_data(repeat_folder(candidate,seed),repeat_folder(control,seed),kind,category,offset,limit)
def paired_error_data(candidate_folder,control_folder,kind,category,offset,limit):
    if kind not in ['last','best'] or category not in ['all','corrected','regressed','both_wrong'] or not 0<=offset<=837 or not 1<=limit<=100:raise HTTPException(400,'无效错误样本筛选')
    if not all((folder/'completed.json').exists() for folder in [candidate_folder,control_folder]):return dict(available=False,total=0,rows=[])
    a=candidate_folder/f'{kind}-dev-predictions.jsonl';b=control_folder/f'{kind}-dev-predictions.jsonl'
    if not a.exists() or not b.exists():return dict(available=False,total=0,rows=[])
    left={r['sample_id']:r for r in map(json.loads,a.read_text().splitlines())};right={r['sample_id']:r for r in map(json.loads,b.read_text().splitlines())}
    if left.keys()!=right.keys():raise HTTPException(500,'配对样本不一致')
    cases=[];counts=dict(corrected=0,regressed=0,both_wrong=0)
    for key in sorted(left):
        x,y=left[key],right[key]
        if x['correct'] and y['correct']:continue
        tag='corrected' if x['correct'] else 'regressed' if y['correct'] else 'both_wrong';counts[tag]+=1
        if category!='all' and tag!=category:continue
        cases.append(dict(sample_id=key,ground_truth=x['ground_truth'],candidate_prediction=x['prediction'],control_prediction=y['prediction'],candidate_edits=x['edits'],control_edits=y['edits'],category=tag))
    return dict(available=True,total=len(cases),counts=counts,rows=cases[offset:offset+limit])
@app.get('/api/staged-repeat/image')
def repeat_image(sample_id:str):
    if not re.fullmatch(r'train[12]/\d{9}',sample_id):raise HTTPException(400,'仅显示开发集训练来源图')
    global repeat_dev_ids
    with image_env_lock:
        if repeat_dev_ids is None:
            meta=json.loads(Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/data-audit.json').read_text())
            repeat_dev_ids={f"{s}/{r['index']:09d}" for s,items in meta['splits'].items() for r in items if r.get('partition')=='dev'}
    split,index=sample_id.split('/')
    if sample_id not in repeat_dev_ids:raise HTTPException(403,'仅显示固定开发集样本')
    import lmdb
    path=Path('/home/gyf/svtrv2-distillation/data/TextZoom')/split
    with image_env_lock:
        if str(path) not in image_envs:image_envs[str(path)]=lmdb.open(str(path),readonly=True,lock=False,readahead=False,max_readers=256)
        env=image_envs[str(path)]
    with env.begin() as txn:data=txn.get(f'image_lr-{int(index):09d}'.encode())
    if not data:raise HTTPException(404,'图像不存在')
    return Response(data,media_type='image/jpeg' if data.startswith(b'\xff\xd8') else 'image/png')

from .explore70 import make_router as explore70_router
app.include_router(explore70_router(paired_error_data))
from .base_curriculum import make_router as base_curriculum_router
app.include_router(base_curriculum_router(paired_error_data))
from .length_intervention import make_router as length_intervention_router
app.include_router(length_intervention_router(paired_error_data))
from .moment_kd import make_router as moment_kd_router
app.include_router(moment_kd_router(paired_error_data))
from .conditional_kd import make_router as conditional_kd_router
app.include_router(conditional_kd_router(paired_error_data))
from .drop_path_factorial import make_router as drop_path_factorial_router
app.include_router(drop_path_factorial_router())
@app.get('/api/staged-repeat/export.{kind}')
def repeat_export(kind:str):
    names={'json':'comparison.json','report':'中文总结报告.md','csv':'metrics.csv','paired':'paired-differences.csv','errors':'error-cases.jsonl.gz','protocol':'protocol.json','data':'data-and-ctc-audit.json','release':'gpu-release.json'}
    if kind not in names:raise HTTPException(404,'未知导出')
    path=REPEAT/names[kind]
    if not path.exists():raise HTTPException(404,'尚未生成')
    return FileResponse(path,filename=path.name)
@app.get('/api/staged-aux')
def staged_aux():
    folder=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/staged-aux')
    path=folder/'suite.json'
    data=json.loads(path.read_text()) if path.exists() else dict(status='checking',jobs=[],references=[])
    for name in ['preflight','analysis']:
        path=folder/(name+'.json');data[name]=json.loads(path.read_text()) if path.exists() else None
    return data
@app.get('/api/staged-aux/export.{kind}')
def staged_aux_export(kind:str):
    names={'json':'suite.json','calibration':'mr-calibration.json','preflight':'preflight.json','report':'结果.md','analysis':'analysis.json','audit':'completion-audit.json'}
    if kind not in names:raise HTTPException(404,'未知导出')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/staged-aux')/names[kind]
    if not path.exists():raise HTTPException(404,'尚未生成')
    return FileResponse(path,filename=path.name)
@app.get('/api/domain')
def domain():
    folder=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/domain-transfer')
    path=folder/'suite.json'
    data=json.loads(path.read_text()) if path.exists() else dict(status='checking',jobs=[],references=[])
    data['decision']=json.loads((folder/'decision.json').read_text()) if (folder/'decision.json').exists() else None
    return data
@app.get('/api/domain/export.{kind}')
def domain_export(kind:str):
    names={'json':'suite.json','history':'历史九组核查.md','report':'结果.md','preflight':'preflight.json','selection':'selection.json','final':'最终汇总.md','decision':'decision.json'}
    if kind not in names:raise HTTPException(404,'未知导出')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/domain-transfer')/names[kind]
    if not path.exists():raise HTTPException(404,'尚未生成')
    return FileResponse(path,filename=path.name)
@app.get('/api/alignment')
def alignment():
    base=Path('/home/gyf/svtrv2-distillation/reproduction');folder=base/'results/textzoom/source-alignment'
    path=folder/'suite.json'
    data=json.loads(path.read_text()) if path.exists() else {'status':'checking','jobs':[],'aggregate':[]}
    data['training']=[]
    for j in data['jobs']:
        path=base/f"runs/textzoom-aligned/{j['code']}-seed{j['seed']}/events.jsonl";rows=[]
        if path.exists():
            for line in path.read_text().splitlines():
                try:rows.append(json.loads(line))
                except json.JSONDecodeError:pass
        if rows:j.update(epoch=rows[-1].get('epoch',0),step=rows[-1].get('step',0))
        if (j['code'],j['seed'])==(data.get('current'),data.get('seed')):data['training']=[r for r in rows if r['event']=='validation']
    data['preflight']=json.loads((folder/'preflight.json').read_text()) if (folder/'preflight.json').exists() else None
    return data
@app.get('/api/alignment/export.{kind}')
def alignment_export(kind:str):
    names={'json':'suite.json','audit':'差异来源与处理.md','contracts':'contracts.json','preflight':'preflight.json','protocol':'统一比较协议.md','completion':'completion-audit.json','analysis':'paired-analysis.json','csv':'comparison.csv','report':'三种子比较结果.md'}
    if kind not in names:raise HTTPException(404,'未知导出')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/source-alignment')/names[kind]
    if not path.exists():raise HTTPException(404,'尚未生成')
    return FileResponse(path,filename=path.name)
@app.get('/api/geometry')
def geometry():
    base=Path('/home/gyf/svtrv2-distillation/reproduction')
    path=base/'results/textzoom/geometry/suite.json'
    data=json.loads(path.read_text()) if path.exists() else {'status':'not_started','jobs':[]}
    data['training']=[]
    for job in data['jobs']:
        path=base/f"runs/textzoom-geometry/{job['code']}-seed42/events.jsonl"
        records=[]
        if path.exists():
            for line in path.read_text().splitlines():
                try:records.append(json.loads(line))
                except json.JSONDecodeError:pass
        job['step']=records[-1].get('step',0) if records else 0
        job['epoch']=records[-1].get('epoch',0) if records else 0
        if job['code']==data.get('current'):data['training']=[r for r in records if r['event']=='validation']
    return data
@app.get('/api/geometry/export.{kind}')
def geometry_export(kind:str):
    names={'json':'suite.json','protocol':'研究协议.md','diagnostic':'input-diagnostic.json'}
    if kind not in names:raise HTTPException(404,'未知导出')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/geometry')/names[kind]
    if not path.exists():raise HTTPException(404,'尚未生成')
    return FileResponse(path,filename=path.name)
@app.get('/api/staged-transfer')
def staged_transfer(code:str='C-Sup',seed:int=42):
    import statistics
    if code not in ['C-Sup','C-FixedKD','C-RelayKD'] or seed not in [42,43,44,123,2024]:raise HTTPException(400,'无效实验')
    root=Path('/home/gyf/svtrv2-distillation');folder=root/'reproduction/results/textzoom/staged-transfer'
    def read(name,default):
        p=folder/name
        return json.loads(p.read_text()) if p.is_file() else default
    data=read('summary.json',{'status':'checking','jobs':[],'runs':[],'controls':[],'current':None})
    data.update(protocol=read('locked-protocol.json',{}),quality=read('quality-preflight.json',{}),calibration=read('domain-calibration.json',{}),dry_run=read('dry-run.json',{}),analysis=read('analysis.json',{}),completion_audit=read('completion-audit.json',{}))
    data['aggregate']=[]
    for name in ['E1','E3-B','C-Sup','C-FixedKD','C-RelayKD']:
        rows=[r for r in data['runs']+data['controls'] if r['code']==name];r={'code':name,'n':len(rows)}
        for key in ['accuracy_percent','cer_percent']:
            values=[x['last_'+key] for x in rows];r[key+'_mean']=statistics.mean(values) if values else None;r[key+'_std']=statistics.stdev(values) if len(values)>1 else None
        data['aggregate'].append(r)
    selected=[]
    for job in data['jobs']:
        path=Path(job['folder'].replace('/workspace',str(root)))/'events.jsonl';events=[]
        if path.is_file():
            for line in path.read_text().splitlines():
                try:events.append(json.loads(line))
                except json.JSONDecodeError:continue
        last=events[-1] if events else {};job['epoch']=last.get('epoch',0);job['step']=last.get('step',0);job['stage']=last.get('stage',min(3,max(1,(job['epoch']-1)//10+1)))
        if job['code']==code and job['seed']==seed:selected=[r for r in events if r.get('event')=='train']
    data['training']=selected
    lookup={(r['code'],r['seed']):r for r in data['runs']};data['stage1_identity']=[{'seed':s,'matched':lookup['C-FixedKD',s]['boundary_hashes']['10']==lookup['C-RelayKD',s]['boundary_hashes']['10']} for s in [42,43,44,123,2024] if ('C-FixedKD',s) in lookup and ('C-RelayKD',s) in lookup]
    return data
@app.get('/api/stagewise-e3b')
def stagewise_e3b():
    root=Path('/home/gyf/svtrv2-distillation');base=root/'reproduction/results/textzoom/stagewise-e3b'
    def read(name,default):
        p=base/name
        return json.loads(p.read_text()) if p.is_file() else default
    data=read('status.json',{'status':'not_started'});data.update(summary=read('summary.json',{}),protocol=read('locked-protocol.json',{}),dry_run=read('dry-run.json',{}))
    events=[];p=root/'reproduction/runs/textzoom-stagewise-e3b/E6-Stagewise-seed42/events.jsonl'
    if p.is_file():
        for line in p.read_text().splitlines():
            try:events.append(json.loads(line))
            except json.JSONDecodeError:continue
    data['latest']=events[-1] if events else {}
    return data
@app.get('/api/attribution')
def attribution(seed:int=42,policy:str='auto'):
    import statistics
    policies={'supervised':'APCRD-E1','e3b':'APCRD-E3B','progressive':'APCRD-Schedule','capped':'APCRD-Cap','adaptive':'APCRD-Full'}
    labels={'APCRD-E1':'E1统一入口','APCRD-E3B':'E3-B统一入口','APCRD-Schedule':'仅渐进调度','APCRD-Cap':'调度+范数限制','APCRD-Full':'完整APCRD'}
    if seed not in [42,43,44] or policy not in ['auto',*policies]:raise HTTPException(400,'无效种子或策略')
    root=Path('/home/gyf/svtrv2-distillation');base=root/'reproduction/results/textzoom/apcrd-attribution'
    def read(name,default):
        path=base/name
        return json.loads(path.read_text()) if path.is_file() else default
    data=read('summary.json',{'status':'checking','runs':[],'current':None})
    if policy=='auto':
        current=data.get('current') or {'seed':42,'policy':'adaptive'}
        seed=current['seed'];policy=current['policy']
    data.update(protocol=read('locked-protocol.json',{}),analysis=read('analysis.json',{}),errors_analysis=read('error-analysis.json',{}),review=read('review.json',{}),dry_run=read('preflight.json',{}),selected_seed=seed,selected_policy=policy)
    path=root/f'reproduction/runs/textzoom-attribution/{policies[policy]}-seed{seed}/events.jsonl';events=[]
    if path.is_file():
        for line in path.read_text().splitlines():
            try:events.append(json.loads(line))
            except json.JSONDecodeError:continue
    data['latest']=events[-1] if events else {}
    data['epochs']=[e for e in events if e['event']=='transfer_epoch']
    data['validation']=[e for e in events if e['event']=='validation']
    sets=[{r['seed'] for r in data['runs'] if r['code']==code} for code in policies.values()]
    matched=sorted(set.intersection(*sets));data['matched_seeds']=matched;data['aggregate']=[]
    for code in policies.values():
        rows=[r for r in data['runs'] if r['code']==code and r['seed'] in matched];row={'code':code,'label':labels[code],'n':len(rows)}
        for metric in ['accuracy','cer']:
            values=[r['last_'+metric+'_percent'] for r in rows]
            row[metric+'_mean']=statistics.mean(values) if values else None
            row[metric+'_std']=statistics.stdev(values) if len(values)>1 else None
        data['aggregate'].append(row)
    return data
@app.get('/api/attribution/export.{kind}')
def attribution_export(kind:str):
    names={'json':'analysis.json','csv':'comparison.csv','report':'APCRD三种子归因结果.md','protocol':'locked-protocol.json','checks':'preflight.json','errors':'error-analysis.json','cases':'error-cases.jsonl','evidence':'exact-evidence.json.gz','png':'APCRD-attribution.png','svg':'APCRD-attribution.svg','review':'审核结论.md'}
    if kind not in names:raise HTTPException(404,'不支持的格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/apcrd-attribution')/names[kind]
    if not path.is_file():raise HTTPException(404,'完整结果尚未完成')
    return FileResponse(path,filename=path.name)
@app.get('/api/progressive-transfer')
def progressive_transfer(seed:int=42):
    import statistics
    if seed not in [42,43,44]:raise HTTPException(400,'无效种子')
    root=Path('/home/gyf/svtrv2-distillation');base=root/'reproduction/results/textzoom/apcrd'
    def read(name,default):
        path=base/name
        return json.loads(path.read_text()) if path.is_file() else default
    data=read('summary.json',{'status':'checking','runs':[],'controls':[],'current':None})
    data.update(protocol=read('locked-protocol.json',{}),analysis=read('analysis.json',{}),dry_run=read('dry-run.json',{}),selected_seed=seed)
    events=[];path=root/f'reproduction/runs/textzoom-transfer/APCRD-v1-seed{seed}/events.jsonl'
    if path.is_file():
        for line in path.read_text().splitlines():
            try:events.append(json.loads(line))
            except json.JSONDecodeError:continue
    data['latest']=events[-1] if events else {}
    data['training']=[x for x in events if x['event']=='train']
    data['epochs']=[x for x in events if x['event']=='transfer_epoch']
    data['validation']=[x for x in events if x['event']=='validation']
    seeds=[x['seed'] for x in data['runs']] or [42];data['aggregate']=[]
    for code in ['E1','E3-B','APCRD-v1']:
        selected=[x for x in data['runs']+data['controls'] if x['code']==code and x['seed'] in seeds]
        row={'code':code,'n':len(selected)}
        for metric in ['accuracy','cer']:
            values=[x['last_'+metric+'_percent'] for x in selected]
            row[metric+'_mean']=statistics.mean(values) if values else None
            row[metric+'_std']=statistics.stdev(values) if len(values)>1 else None
        data['aggregate'].append(row)
    return data
@app.get('/api/progressive-transfer/export.{kind}')
def transfer_export(kind:str):
    names={'json':'analysis.json','csv':'comparison.csv','report':'APCRD结果报告.md','protocol':'locked-protocol.json','checks':'dry-run.json'}
    if kind not in names:raise HTTPException(404,'不支持的格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/apcrd')/names[kind]
    if not path.is_file():raise HTTPException(404,'结果尚未完成')
    return FileResponse(path,filename=path.name)
@app.get('/api/stagewise-e3b/export.{kind}')
def stagewise_e3b_export(kind:str):
    names={'json':'summary.json','report':'E6单种子检查.md','protocol':'locked-protocol.json','dryrun':'dry-run.json'}
    if kind not in names:raise HTTPException(404,'不支持的格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/stagewise-e3b')/names[kind]
    if not path.is_file():raise HTTPException(404,'结果尚未完成')
    return FileResponse(path,filename=path.name)
@app.get('/api/staged-transfer/export.{kind}')
def staged_transfer_export(kind:str):
    names={'json':'analysis.json','csv':'comparison.csv','paired':'paired-seed-differences.csv','report':'C阶段迁移五种子结果.md','protocol':'locked-protocol.json','quality':'domain-calibration.json','progress':'summary.json','audit':'completion-audit.json','png':'C-staged-transfer.png','svg':'C-staged-transfer.svg'}
    if kind not in names:raise HTTPException(404,'不支持的导出格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/staged-transfer')/names[kind]
    if not path.exists():raise HTTPException(404,'该阶段尚未完成')
    return FileResponse(path,filename=path.name)
@app.get('/api/ccsd')
def ccsd():
    root=Path('/home/gyf/svtrv2-distillation');base=root/'reproduction/results/textzoom';folder=base/'ccsd'
    def read(path,default):return json.loads(path.read_text()) if path.is_file() else default
    progress=read(folder/'status.json',{'status':'not_started'});events=[]
    path=root/'reproduction/runs/textzoom-ccsd/CCSD-v1-seed42/events.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            try:events.append(json.loads(line))
            except json.JSONDecodeError:continue
    progress['latest']=events[-1] if events else {}
    controls=[{k:r[k] for k in ['code','seed','last_accuracy_percent','last_cer_percent']} for r in read(base/'e3-repeat/repeat-summary.json',{'runs':[]})['runs'] if r['seed']==42 and r['code'] in ['E1','E2','E3-B']]
    return {'progress':progress,'candidate_audit':read(folder/'candidate-audit.json',{}),'calibration':read(folder/'calibration.json',{}),'dry_run':read(folder/'dry-run.json',{}),'trial':read(folder/'summary.json',{}),'controls':controls,'heldout':read(folder/'heldout-margin-analysis.json',{}),'paired':read(folder/'paired-analysis.json',{}),'training':[{k:r[k] for k in ['step','epoch','ctc_loss','margin_term','margin_MAE','teacher_negative_margin_fraction','student_negative_margin_fraction'] if k in r} for r in events if r.get('event')=='train']}
@app.get('/api/ccsd/export.{kind}')
def ccsd_export(kind:str):
    names={'json':'summary.json','csv':'comparison.csv','report':'E单种子开发结果.md','protocol':'locked-protocol.json','candidates':'candidate-audit.json','margins':'heldout-margin-analysis.json'}
    if kind not in names:raise HTTPException(404,'不支持的导出格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/ccsd')/names[kind]
    if not path.exists():raise HTTPException(404,'该阶段尚未完成')
    return FileResponse(path,filename=path.name)
@app.get('/api/agrd')
def agrd():
    root=Path('/home/gyf/svtrv2-distillation');base=root/'reproduction/results/textzoom'
    def read(path,default):return json.loads(path.read_text()) if path.is_file() else default
    diagnostic=read(base/'agrd-diagnostics/dev-diagnostic.json',{})
    probes=read(base/'agrd-diagnostics/probe-summary.json',{})
    progress=read(base/'agrd-training/status.json',{'status':'not_started'})
    training=[]
    events=root/'reproduction/runs/textzoom-agrd/AGRD-v1-seed42/events.jsonl'
    if events.exists():
        for line in events.read_text().splitlines():
            try:training.append(json.loads(line))
            except json.JSONDecodeError:continue
    progress['latest']=training[-1] if training else {}
    controls=[{k:r[k] for k in ['code','seed','last_accuracy_percent','last_cer_percent']} for r in read(base/'e3-repeat/repeat-summary.json',{'runs':[]})['runs'] if r['seed']==42 and r['code'] in ['E1','E3-B']]
    return {'diagnostic':read(base/'agrd-diagnostics/summary.json',{}),'metrics':diagnostic.get('metrics',{}),'probes':[{k:v for k,v in r.items() if k not in ['per_image_mse_advantage','teacher_cases','student_cases']} for r in probes.get('rows',[])],'quantization':read(base/'agrd-diagnostics/quantization-audit.json',{}),'progress':progress,'trial':read(base/'agrd-training/summary.json',{}),'controls':controls,'calibration':read(base/'agrd-training/calibration.json',{}),'dry_run':read(base/'agrd-training/dry-run.json',{}),'training':[{k:r[k] for k in ['step','epoch','ctc_loss','residual_term','loss'] if k in r} for r in training if r.get('event')=='train']}
@app.get('/api/agrd/export.{kind}')
def agrd_export(kind:str):
    names={'diagnostic':'agrd-diagnostics/D阶段诊断报告.md','probe':'agrd-diagnostics/probe-summary.json','protocol':'agrd-training/locked-protocol.json','trial':'agrd-training/AGRD单种子结果.md','json':'agrd-training/summary.json','examples':'agrd-diagnostics/examples.png','csv':'agrd-training/comparison.csv','probe_csv':'agrd-diagnostics/probe-comparison.csv'}
    if kind not in names:raise HTTPException(404,'不支持的导出格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom')/names[kind]
    if not path.exists():raise HTTPException(404,'该阶段结果尚未完成')
    return FileResponse(path,filename=path.name)
@app.get('/api/research-audit')
def research_audit():
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/research-audit/ABC覆盖核查.json')
    sync=Path('/home/gyf/experiment_hub/reports/native-textzoom-sync.json')
    state=json.loads(sync.read_text()) if sync.exists() else {}
    return {'coverage':json.loads(path.read_text()) if path.exists() else {},'native_registered':len(state.get('sources',{})),'native_sync_errors':state.get('errors',{}),'native_sync_updated':state.get('updated'),'original_records':17}
@app.get('/api/research-audit/report')
def research_audit_report():
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/research-audit/三个方向覆盖核查.md')
    return FileResponse(path,filename=path.name)
@app.get('/api/method-review')
def method_review():
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/method-review/diagnosis.json')
    return json.loads(path.read_text()) if path.exists() else {'status':'not_started','aggregate':[]}
@app.get('/api/supervised-schedules')
def supervised_schedules():
    import statistics
    root=Path('/home/gyf/svtrv2-distillation');folder=root/'reproduction/results/textzoom/supervised-schedules'
    def read(name,default):
        p=folder/name
        return json.loads(p.read_text()) if p.exists() else default
    data=read('summary.json',{'status':'not_started','runs':[],'jobs':[]})
    data.update(protocol=read('locked-protocol.json',{}),audit=read('dry-run.json',{}),analysis=read('analysis.json',{}))
    data['aggregate']=[]
    for code in ['E1','E1-SW','E1-C']:
        rows=[r for r in data['runs'] if r['code']==code];item={'code':code,'n':len(rows)}
        for metric in ['accuracy_percent','cer_percent']:
            values=[r['last_'+metric] for r in rows]
            item[metric+'_mean']=statistics.mean(values) if values else None
            item[metric+'_std']=statistics.stdev(values) if len(values)>1 else None
        data['aggregate'].append(item)
    for job in data['jobs']:
        path=Path(job['folder'].replace('/workspace',str(root)))/'events.jsonl'
        records=[]
        if path.is_file():
            for line in path.read_text().splitlines():
                try:records.append(json.loads(line))
                except json.JSONDecodeError:continue
        last=records[-1] if records else {};job['step']=last.get('step',0);job['epoch']=last.get('epoch',0)
    return data
@app.get('/api/supervised-schedules/export.{kind}')
def supervised_schedules_export(kind:str):
    names={'json':'analysis.json','progress':'summary.json','csv':'comparison.csv','protocol':'locked-protocol.json','report':'无蒸馏调度五种子结果.md'}
    if kind not in names:raise HTTPException(404,'不支持的导出格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/supervised-schedules')/names[kind]
    if not path.is_file():raise HTTPException(404,'结果尚未完成')
    return FileResponse(path,filename=names[kind])
@app.get('/api/method-review/export.{kind}')
def method_review_export(kind:str):
    names={'json':'diagnosis.json','csv':'difficulty-by-seed.csv','report':'方法切换检查.md'}
    if kind not in names:raise HTTPException(404,'不支持的导出格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/method-review')/names[kind]
    if not path.is_file():raise HTTPException(404,'检查尚未完成')
    return FileResponse(path,filename=names[kind])
@app.get('/api/proofs')
def proofs():
    items=[]
    for path in sorted(PROOFS.glob('*/manifest.json'),reverse=True):
        data=json.loads(path.read_text());items.append({k:data[k] for k in ['id','created_at','project','rows']})
    return items
@app.get('/api/proofs/{proof}/manifest')
def proof_manifest(proof:str):
    catalog_for(proof)
    return FileResponse(PROOFS/proof/'manifest.json',media_type='application/json',filename=proof+'-manifest.json')
@app.get('/api/catalog')
def catalog(proof:str=''):return catalog_for(proof)
@app.get('/api/study')
def study(dataset:str='TextZoom/全部（按图加权）'):
    from .focused import study_data
    return study_data(registry.catalog,dataset)
@app.get('/api/e3-pilot')
def e3_pilot():
    root=Path('/home/gyf/svtrv2-distillation');folder=root/'reproduction/results/textzoom/e3';path=folder/'pilot-summary.json'
    data=json.loads(path.read_text()) if path.exists() else {'status':'not_started','runs':[]}
    data['progress']=[]
    for code in ['E3-A','E3-B']:
        run=root/'reproduction/runs/textzoom-e3'/code;events=run/'events.jsonl'
        latest=json.loads(events.read_text().splitlines()[-1]) if events.exists() and events.stat().st_size else {}
        data['progress'].append({'code':code,'complete':(run/'completed.json').exists(),'epoch':latest.get('epoch',0),'step':latest.get('step',0)})
    for key,name in [('protocol','locked-pilot.json'),('source_review','source-review.json'),('pretraining_overlap','pretraining-overlap-audit.json')]:
        p=folder/name
        if p.exists():data[key]=json.loads(p.read_text())
    return data
@app.get('/api/e3-pilot/export.{kind}')
def e3_export(kind:str):
    names={'json':'pilot-summary.json','csv':'pilot-comparison.csv'}
    if kind not in names:raise HTTPException(404,'不支持的导出格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/e3')/names[kind]
    if not path.exists():raise HTTPException(404,'本轮结果尚未完成')
    return FileResponse(path,filename=names[kind],media_type='application/json' if kind=='json' else 'text/csv')
@app.get('/api/e3-repeat')
def e3_repeat():
    import statistics
    root=Path('/home/gyf/svtrv2-distillation');folder=root/'reproduction/results/textzoom/e3-repeat';path=folder/'repeat-summary.json'
    data=json.loads(path.read_text()) if path.exists() else {'status':'not_started','runs':[]}
    data['progress']=[]
    for seed in [43,44]:
        for code in ['E3-A','E3-B']:
            run=root/'reproduction/runs/textzoom-e3-repeat'/f'{code}-seed{seed}';events=run/'events.jsonl'
            latest=json.loads(events.read_text().splitlines()[-1]) if events.exists() and events.stat().st_size else {}
            data['progress'].append({'code':code,'seed':seed,'complete':(run/'completed.json').exists(),'epoch':latest.get('epoch',0),'step':latest.get('step',0)})
    data['aggregate']=[]
    for kind in ['last','best','last5']:
        for code in ['E1','E2','E3-A','E3-B']:
            rows=[r for r in data['runs'] if r['code']==code];item={'code':code,'checkpoint_kind':kind,'n_seeds':len(rows),'seeds':[r['seed'] for r in rows]}
            for metric in ['accuracy_percent','cer_percent']:
                values=[r[kind+'_'+metric] for r in rows if r[kind+'_'+metric] is not None]
                item[metric+'_mean']=statistics.mean(values) if values and len(values)==len(rows) else None
                item[metric+'_std']=statistics.stdev(values) if len(values)>1 and len(values)==len(rows) else None
            data['aggregate'].append(item)
    analysis=folder/'three-seed-analysis.json'
    if analysis.exists():data['analysis']=json.loads(analysis.read_text())
    return data
@app.get('/api/e3-repeat/export.{kind}')
def e3_repeat_export(kind:str):
    names={'json':'three-seed-analysis.json','csv':'three-seed-comparison.csv','samples':'sample-consistency.csv','paired':'paired-seed-differences.csv'}
    if kind not in names:raise HTTPException(404,'不支持的导出格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/e3-repeat')/names[kind]
    if not path.exists():raise HTTPException(404,'三种子汇总尚未完成')
    return FileResponse(path,filename=names[kind],media_type='application/json' if kind=='json' else 'text/csv')
@app.get('/api/fd-five')
def fd_five():
    import statistics
    root=Path('/home/gyf/svtrv2-distillation');folder=root/'reproduction/results/textzoom/fd-five'
    def read(name,default):
        path=folder/name
        return json.loads(path.read_text()) if path.is_file() else default
    data=read('summary.json',{'status':'not_started','runs':[],'jobs':[]})
    data.update(protocol=read('locked-protocol.json',{}),calibration=read('calibration.json',{}),dry_run=read('dry-run.json',{}),analysis=read('five-seed-analysis.json',{}),existing=read('existing-paired-bootstrap.json',{}))
    data['aggregate']=[];data['fd_curves']={}
    for kind in ['last','best','last5']:
        for code in ['E1','E3-B','E5-FD']:
            rows=[r for r in data['runs'] if r['code']==code];item={'code':code,'kind':kind,'n_seeds':len(rows),'seeds':[r['seed'] for r in rows]}
            for metric in ['accuracy_percent','cer_percent']:
                values=[r[kind+'_'+metric] for r in rows]
                item[metric+'_mean']=statistics.mean(values) if values and all(v is not None for v in values) else None
                item[metric+'_std']=statistics.stdev(values) if len(values)>1 and all(v is not None for v in values) else None
            data['aggregate'].append(item)
    for job in data['jobs']:
        events=Path(job['folder'].replace('/workspace',str(root)))/'events.jsonl';records=[]
        if events.is_file():
            for line in events.read_text().splitlines():
                try:records.append(json.loads(line))
                except json.JSONDecodeError:continue
        latest=records[-1] if records else {};job['epoch']=latest.get('epoch',0);job['step']=latest.get('step',0)
        if job['code']=='E5-FD':data['fd_curves'][str(job['seed'])]=[{k:r[k] for k in ['step','epoch','loss','ctc_loss','kd_loss','fd_loss','fd_term','grad_norm'] if k in r} for r in records if r.get('event')=='train']
    return data
@app.get('/api/fd-five/export.{kind}')
def fd_five_export(kind:str):
    names={'json':'five-seed-analysis.json','progress':'summary.json','protocol':'locked-protocol.json','csv':'five-seed-comparison.csv','paired':'paired-seed-differences.csv','existing':'existing-paired-bootstrap.json','report':'E5-FD五种子开发验证结果.md'}
    if kind not in names:raise HTTPException(404,'不支持的导出格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/fd-five')/names[kind]
    if not path.is_file():raise HTTPException(404,'结果尚未生成')
    return FileResponse(path,filename=names[kind])
@app.get('/api/tag')
def tag():
    root=Path('/home/gyf/svtrv2-distillation');folder=root/'reproduction/results/textzoom/tag'
    def read(name,default):
        path=folder/name
        return json.loads(path.read_text()) if path.is_file() else default
    data=read('status.json',{'status':'not_started'})
    data.update(protocol=read('locked-protocol.json',{}),dry_run=read('dry-run.json',{}),summary=read('summary.json',{}),interpretation=read('interpretation-update.json',{}))
    data.update(training=[],validation=[],gate_epochs=[])
    events=root/'reproduction/runs/textzoom-tag/TAG-v1-seed42/events.jsonl'
    mapping={'train':'training','validation':'validation','tag_gate':'gate_epochs'}
    if events.is_file():
        for line in events.read_text().splitlines():
            try:item=json.loads(line)
            except json.JSONDecodeError:continue
            if item.get('event') in mapping:data[mapping[item['event']]].append(item)
    source=root/'reproduction/results/textzoom/e3-repeat/repeat-summary.json'
    data['controls']=[{k:r[k] for k in ['code','seed','last_accuracy_percent','last_cer_percent','best_accuracy_percent','best_cer_percent','last5_accuracy_percent','last5_cer_percent','best_epoch']} for r in json.loads(source.read_text()).get('runs',[]) if r['seed']==42 and r['code'] in ['E1','E2','E3-B']] if source.is_file() else []
    return data
@app.get('/api/tag/export.{kind}')
def tag_export(kind:str):
    names={'json':'summary.json','protocol':'locked-protocol.json','dryrun':'dry-run.json','csv':'comparison.csv','report':'TAG首轮开发验证结果.md'}
    if kind not in names:raise HTTPException(404,'不支持的导出格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/tag')/names[kind]
    if not path.is_file():raise HTTPException(404,'结果尚未生成')
    return FileResponse(path,filename=names[kind])
@app.get('/api/dlrg')
def dlrg():
    root=Path('/home/gyf/svtrv2-distillation');folder=root/'reproduction/results/textzoom/dlrg'
    def read(name,default):
        path=folder/name
        return json.loads(path.read_text()) if path.is_file() else default
    data=read('status.json',{'status':'not_started'})
    data['protocol']=read('locked-protocol.json',{})
    data['dry_run']=read('dry-run.json',{})
    data['summary']=read('summary.json',{})
    events=root/'reproduction/runs/textzoom-dlrg/DLRG-v1-seed42/events.jsonl'
    data['training']=[];data['validation']=[]
    if events.is_file():
        for line in events.read_text().splitlines():
            try:item=json.loads(line)
            except json.JSONDecodeError:continue
            if item.get('event')=='train':data['training'].append(item)
            elif item.get('event')=='validation':data['validation'].append(item)
    source=root/'reproduction/results/textzoom/e3-repeat/repeat-summary.json'
    data['controls']=[{k:r[k] for k in ['code','seed','last_accuracy_percent','last_cer_percent','best_accuracy_percent','best_cer_percent','last5_accuracy_percent','last5_cer_percent','best_epoch']} for r in json.loads(source.read_text()).get('runs',[]) if r['seed']==42 and r['code'] in ['E1','E2','E3-B']] if source.is_file() else []
    return data
@app.get('/api/dlrg/export.{kind}')
def dlrg_export(kind:str):
    names={'json':'summary.json','protocol':'locked-protocol.json','dryrun':'dry-run.json','csv':'comparison.csv','report':'DLRG开发验证结果.md'}
    if kind not in names:raise HTTPException(404,'不支持的导出格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/dlrg')/names[kind]
    if not path.is_file():raise HTTPException(404,'结果尚未生成')
    return FileResponse(path,filename=names[kind])
@app.get('/api/reliability')
def reliability_analysis():
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/reliability-analysis/reliability-analysis.json')
    return json.loads(path.read_text()) if path.exists() else {'status':'not_ready'}
@app.get('/api/reliability/export.{kind}')
def reliability_export(kind:str):
    names={'json':'reliability-analysis.json','protocol':'locked-analysis-protocol.json','associations':'conditional-associations.csv','strata':'strata.csv','bins':'benefit-bins.csv','errors':'edit-types.csv','confusion':'confusion-changes.csv','quadrants':'teacher-quadrants.csv','report':'教师置信度与字符纠错分析.md'}
    if kind not in names:raise HTTPException(404,'不支持的导出格式')
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/reliability-analysis')/names[kind]
    if not path.is_file():raise HTTPException(404,'分析结果尚未生成')
    media='application/json' if path.suffix=='.json' else 'text/csv' if path.suffix=='.csv' else 'text/markdown'
    return FileResponse(path,filename=names[kind],media_type=media)
@app.get('/api/transfer')
def transfer():
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/teacher-transfer-analysis.json')
    return json.loads(path.read_text()) if path.exists() else {'status':'pending'}
@app.get('/api/transfer-cases')
def transfer_cases(effect:str='all',teacher_correct:str='all',limit:int=12):
    path=Path('/home/gyf/svtrv2-distillation/reproduction/results/textzoom/teacher-transfer-cases.jsonl')
    rows=[]
    if path.exists():
        for line in path.open():
            item=json.loads(line)
            if item['seed']!=42:continue
            if effect!='all' and item['effect']!=effect:continue
            if teacher_correct!='all' and item['teacher_correct']!=(teacher_correct=='true'):continue
            rows.append(item)
            if len(rows)>=max(1,min(limit,40)):break
    return rows


def select(project,dataset,condition,protocol,checkpoint_kind='*',proof=''):
    if not all([project,dataset,condition,protocol]):raise HTTPException(400,'必须选择同一项目、数据集、条件和输入协议')
    return [r for r in catalog_for(proof)['rows'] if r['project']==project and r['dataset']==dataset and r['condition']==condition and r['protocol']==protocol and (checkpoint_kind=='*' or r['checkpoint_kind']==checkpoint_kind)]
@app.get('/api/compare')
def compare(project:str,dataset:str,condition:str,protocol:str,checkpoint_kind:str='*',proof:str=''):
    rows=select(project,dataset,condition,protocol,checkpoint_kind,proof)
    return sorted(rows,key=lambda r:r['accuracy'],reverse=True)
@app.get('/api/charts')
def charts(project:str,dataset:str,condition:str,protocol:str,checkpoint_kind:str='*',proof:str=''):
    from .charts import specs
    return specs(select(project,dataset,condition,protocol,checkpoint_kind,proof))
@app.get('/api/curve/{id}')
def curve(id:str,proof:str=''):
    reader=registry
    if proof:reader=Registry();reader.catalog=catalog_for(proof)
    try:return reader.curve(id)
    except StopIteration:raise HTTPException(404,'训练记录不存在')
@app.get('/api/export.csv')
def export(project:str,dataset:str,condition:str,protocol:str,checkpoint_kind:str='*',proof:str=''):
    rows=select(project,dataset,condition,protocol,checkpoint_kind,proof);out=io.StringIO(newline='')
    fields=['project','model','dataset','condition','checkpoint_kind','protocol','accuracy','cer','samples','parameters','latency_ms','source','checkpoint']
    w=csv.DictWriter(out,fields,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows)
    return Response('\ufeff'+out.getvalue(),media_type='text/csv',headers={'Content-Disposition':'attachment; filename="ocr-comparison.csv"'})
@app.get('/api/export.json')
def export_json(project:str,dataset:str,condition:str,protocol:str,checkpoint_kind:str='*',proof:str=''):
    return Response(json.dumps(select(project,dataset,condition,protocol,checkpoint_kind,proof),ensure_ascii=False,indent=2),media_type='application/json',headers={'Content-Disposition':'attachment; filename="ocr-comparison.json"'})
@app.get('/api/export.svg')
def figure(project:str,dataset:str,condition:str,protocol:str,checkpoint_kind:str='*',proof:str=''):
    rows=select(project,dataset,condition,protocol,checkpoint_kind,proof)
    if not rows:raise HTTPException(404,'没有可绘制结果')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig,ax=plt.subplots(figsize=(max(7,len(rows)*1.3),4));ax.bar(range(len(rows)),[r['accuracy'] for r in rows],color='#347e89');ax.set_xticks(range(len(rows)));ax.set_xticklabels([r['model']+' ['+r['checkpoint_kind']+']' for r in rows],rotation=25,ha='right',fontproperties=font);ax.set_ylabel('Word accuracy (%)');ax.set_title(dataset+' / '+condition,fontproperties=font);ax.set_ylim(0,100);fig.tight_layout();stream=io.BytesIO();fig.savefig(stream,format='svg');plt.close(fig)
    return Response(stream.getvalue(),media_type='image/svg+xml',headers={'Content-Disposition':'attachment; filename="ocr-comparison.svg"'})
def prediction_paths(row):
    source=Path(row['source']);pattern=row.get('predictions_glob')
    if pattern:return sorted(source.parent.glob(pattern))
    ref=row.get('predictions_file')
    if ref:
        root=Path('/home/gyf')/row['project'];path=Path(str(ref).replace('/workspace',str(root)))
        if not path.is_absolute():path=source.parent/path
        if path.exists() and (path.resolve().is_relative_to(root.resolve()) or path.resolve().is_relative_to(PROOFS.resolve())):return [path]
    return []
def normalize_prediction(row,text):
    kind=row.get('normalization','raw')
    return re.sub('[^a-zA-Z0-9]','',text).lower() if kind=='lower_alnum' else text.lower() if kind=='lower' else text
def prediction_iter(row):
    for path in prediction_paths(row):
        with path.open() as stream:
            for line_index,line in enumerate(stream,1):
                item=json.loads(line)
                pred=item.get('prediction',item.get('pred'));gt=item.get('ground_truth',item.get('reference',item.get('label')))
                if not isinstance(pred,str) or not isinstance(gt,str):continue
                item=dict(item,prediction=pred,ground_truth=gt,sample_id=str(item.get('sample_id',item.get('id',f'{path.stem}:{line_index}'))),view=item.get('view',row['condition']))
                item['correct']=normalize_prediction(row,pred)==normalize_prediction(row,gt)
                if item.get('view')!=row['condition']:continue
                prefix='test/'+row['dataset'].split('/')[-1]+'/'
                if row['dataset'].startswith('TextZoom/') and '全部' not in row['dataset'] and not item.get('sample_id','').startswith(prefix):continue
                yield item
@app.get('/api/errors')
def errors(id:str,offset:int=0,limit:int=40,proof:str=''):
    row=next((r for r in catalog_for(proof)['rows'] if r['id']==id),None)
    if not row:raise HTTPException(404,'结果不存在')
    limit=max(1,min(limit,100));offset=max(0,offset);bad=[];total=0
    for item in prediction_iter(row):
        if item.get('correct'):continue
        if offset<=total<offset+limit:bad.append(item)
        total+=1
    return {'total':total,'items':bad,'available':bool(prediction_paths(row))}
@app.get('/api/confusion')
def confusion(id:str,proof:str=''):
    from rapidfuzz.distance import Levenshtein
    row=next((r for r in catalog_for(proof)['rows'] if r['id']==id),None)
    if not row:raise HTTPException(404,'结果不存在')
    counts={};chars=set()
    for item in prediction_iter(row):
        gt=normalize_prediction(row,item['ground_truth']);pred=normalize_prediction(row,item['prediction'])
        for op in Levenshtein.editops(gt,pred):
            a=gt[op.src_pos] if op.tag!='insert' else '∅';b=pred[op.dest_pos] if op.tag!='delete' else '∅';counts[(a,b)]=counts.get((a,b),0)+1;chars.update([a,b])
    chars=sorted(chars);return {'characters':chars,'data':[[chars.index(a),chars.index(b),n] for (a,b),n in counts.items()],'available':bool(prediction_paths(row))}
@app.get('/api/sample-image')
def generic_image(id:str,sample_id:str,proof:str=''):
    row=next((r for r in catalog_for(proof)['rows'] if r['id']==id),None)
    if not row:raise HTTPException(404,'结果不存在')
    item=next((x for x in prediction_iter(row) if x['sample_id']==sample_id),None)
    if not item or not isinstance(item.get('image_path'),str):raise HTTPException(404,'没有图像引用')
    root=Path('/home/gyf')/row['project'];path=Path(item['image_path'].replace('/workspace',str(root)))
    if not path.is_absolute():path=root/path
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():raise HTTPException(403,'图像超出当前项目范围')
    from PIL import Image
    stream=io.BytesIO()
    with Image.open(path) as im:im.convert('RGB').save(stream,format='PNG')
    return Response(stream.getvalue(),media_type='image/png')
@app.get('/api/image')
def image(sample_id:str,view:str='lr'):
    if not re.fullmatch(r'test/(easy|medium|hard)/\d{9}',sample_id) or view not in {'hr','lr'}:raise HTTPException(400,'不支持的样本标识')
    import lmdb
    split,index=sample_id.rsplit('/',1);p=Path('/home/gyf/svtrv2-distillation/data/TextZoom')/split
    with image_env_lock:
        if str(p) not in image_envs:image_envs[str(p)]=lmdb.open(str(p),readonly=True,lock=False,readahead=False,max_readers=256)
        env=image_envs[str(p)]
    with env.begin() as txn:data=txn.get(f'image_{view}-{int(index):09d}'.encode())
    if not data:raise HTTPException(404,'图像不存在')
    return Response(data,media_type='image/jpeg' if data.startswith(b'\xff\xd8') else 'image/png')
