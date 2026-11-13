"""Current Base/Tiny comparison and separate fixed ESTR evaluation, one page."""
import json
import statistics
from pathlib import Path
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse

ROOT=Path('/home/gyf/svtrv2-distillation')
OUT=ROOT/'reproduction/results/textzoom/base-curriculum'
ESTR=ROOT/'reproduction/results/estr/fixed-20261113'
ESTR_CURRENT=ROOT/'reproduction/results/estr/base-curriculum-20261113'
ATTRIBUTION=ROOT/'reproduction/results/error-attribution-20261113'
PARENTS={'Aligned-E1':'textzoom-aligned','Domain-L':'textzoom-domain','Order-Reverse':'textzoom-order',
         'End-HMH':'textzoom-endpoint','StageAux-S1':'textzoom-staged-aux',
         **{c:'textzoom-base-curriculum' for c in ['KD-Reverse-Base','KD-Reverse-Tiny','KD-HMH-Base','KD-S1-Base']}}


def folder(code,seed):
    if code not in PARENTS or seed not in [42,43,44]:raise HTTPException(400,'无效方法或种子')
    return ROOT/f'reproduction/runs/{PARENTS[code]}/{code}-seed{seed}'


def load(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def events(path):
    result=[]
    if not path.exists():return result
    for line in path.read_text().splitlines():
        try:result.append(json.loads(line))
        except json.JSONDecodeError:pass
    return result


def estr_root():
    return ESTR_CURRENT if (ESTR_CURRENT/'completed.json').exists() else ESTR


def make_router(error_loader):
    router=APIRouter()
    @router.get('/api/base-curriculum')
    def data():
        result=load(OUT/'comparison.json')
        if result is None:
            rows=[];summary={}
            for code in PARENTS:
                for seed in [42,43,44]:
                    path=folder(code,seed)
                    if not (path/'completed.json').exists():continue
                    val=[r for r in events(path/'events.jsonl') if r['event']=='validation']
                    for kind,r in [('last',val[-1]),('best',max(val,key=lambda r:r['metrics']['accuracy']))]:
                        rows.append(dict(code=code,seed=seed,kind=kind,epoch=r['epoch'],accuracy=100*r['metrics']['accuracy'],cer=100*r['metrics']['cer']))
            for kind in ['last','best']:
                summary[kind]=[]
                for code in PARENTS:
                    selected=[r for r in rows if r['code']==code and r['kind']==kind]
                    if not selected:continue
                    row=dict(code=code,n=len(selected),seeds=[r['seed'] for r in selected])
                    for key in ['accuracy','cer']:
                        values=[r[key] for r in selected];row[key+'_mean']=statistics.mean(values);row[key+'_std']=statistics.stdev(values) if len(values)>1 else None
                    summary[kind].append(row)
            result=dict(rows=rows,summary=summary,comparisons=[],decisions=[])
        result['progress']=load(OUT/'progress.json',dict(status='checking',jobs=[]))
        result['preflight']=load(OUT/'preflight.json')
        result['length_diagnosis']=load(OUT/'output-length-diagnosis.json')
        result['estr']=load(estr_root()/'comparison.json')
        result['attribution']=load(ATTRIBUTION/'findings.json')
        if result['attribution'] is not None:
            result['attribution']['teacher_summary']=load(ATTRIBUTION/'attribution.json',{}).get('teacher_summary',[])
        return result

    @router.get('/api/base-curriculum/curves')
    def curves(code:str='KD-Reverse-Base',seed:int=42):
        ev=events(folder(code,seed)/'events.jsonl')
        return dict(training=[r for r in ev if r['event']=='train'],validation=[r for r in ev if r['event']=='validation'])

    @router.get('/api/base-curriculum/errors')
    def errors(candidate:str='KD-Reverse-Base',control:str='Order-Reverse',seed:int=42,kind:str='last',category:str='all',offset:int=0,limit:int=15):
        return error_loader(folder(candidate,seed),folder(control,seed),kind,category,offset,limit)

    @router.get('/api/base-curriculum/estr-image')
    def estr_image(sample_id:str):
        protocol=load(estr_root()/'protocol.json',{})
        rows={r['sample_id']:r for r in protocol.get('images',[])}
        if sample_id not in rows:raise HTTPException(404,'未知ESTR样本')
        return FileResponse(ROOT/rows[sample_id]['image_path'])

    @router.get('/api/base-curriculum/estr-errors')
    def estr_errors(candidate:str='KD-Reverse-Base',control:str='Order-Reverse',seed:int=42):
        root=estr_root()
        allowed={r['code'] for r in load(root/'comparison.json',{}).get('summary',[]) if r.get('n')==3}
        if candidate not in allowed or control not in allowed or seed not in [42,43,44]:raise HTTPException(400,'无效ESTR对照')
        def cases(code):return {r['sample_id']:r for r in events(root/f'{code}-seed{seed}-predictions.jsonl')}
        left,right=cases(candidate),cases(control)
        assert left.keys()==right.keys()
        rows=[]
        for key in sorted(left):
            a,b=left[key],right[key]
            if a['correct'] and b['correct']:continue
            rows.append(dict(sample_id=key,ground_truth=a['ground_truth'],candidate_prediction=a['prediction'],control_prediction=b['prediction'],candidate_edits=a['edits'],control_edits=b['edits']))
        return dict(available=True,total=len(rows),rows=rows)

    @router.get('/api/base-curriculum/export.{kind}')
    def export(kind:str):
        estr=estr_root()
        mapping={'json':OUT/'comparison.json','report':OUT/'中文三种子总结.md','csv':OUT/'metrics.csv',
                 'paired':OUT/'paired-differences.csv','protocol':OUT/'protocol.json','estr':estr/'中文测试报告.md',
                 'estr-csv':estr/'metrics.csv','estr-json':estr/'comparison.json',
                 'estr-paired':estr/'paired-differences.csv','estr-per-seed':estr/'metrics-per-seed.csv',
                 'estr-errors':estr/'error-cases.csv',
                 'estr-original':ESTR/'中文测试报告.md',
                 'diagnosis':OUT/'输出长度事后诊断.md','diagnosis-csv':OUT/'output-length-diagnosis.csv'}
        mapping.update({'figure':OUT/'model-comparison.pdf','estr-figure':estr/'model-comparison.pdf'})
        mapping.update({'attribution-report':ATTRIBUTION/'中文错误归因与经验论文评估.md',
            'attribution-paired':ATTRIBUTION/'paired-attribution.csv','attribution-models':ATTRIBUTION/'model-metrics.csv',
            'attribution-dev-matrix':ATTRIBUTION/'dev-cross-method-matrix.csv',
            'attribution-estr-matrix':ATTRIBUTION/'estr-cross-method-matrix.csv',
            'attribution-characters':ATTRIBUTION/'deletion-character-contrasts.csv',
            'attribution-teachers':ATTRIBUTION/'teacher-disagreements.csv',
            'attribution-protocol':ATTRIBUTION/'probe-protocol.json',
            'attribution-figure':ATTRIBUTION/'diagnostic-summary.pdf'})
        if kind not in mapping or not mapping[kind].exists():raise HTTPException(404,'尚未生成')
        return FileResponse(mapping[kind],filename=mapping[kind].name)

    @router.get('/api/base-curriculum/attribution-figure')
    def attribution_figure(kind:str='summary'):
        names={'summary':'diagnostic-summary','dev':'dev-cross-method-matrix','estr':'estr-cross-method-matrix'}
        if kind not in names:raise HTTPException(400,'未知归因图')
        path=ATTRIBUTION/(names[kind]+'.png')
        if not path.exists():raise HTTPException(404,'归因分析尚未生成')
        return FileResponse(path)
    return router
