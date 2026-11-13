"""Current fixed-budget DropPath factorial and conditional consistency extension."""
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse
from .length_intervention import ROOT,read
from .base_curriculum import events

OUT=ROOT/'reproduction/results/textzoom/drop-path-factorial'


def folder(branch,mode,seed):
    if branch not in ['e1','dual'] or mode not in ['default','zero'] or seed not in [42,43,44,123,2024]:raise HTTPException(400,'无效设置')
    if mode=='default' and seed in [42,43,44]:
        parent,code=('textzoom-aligned','Aligned-E1') if branch=='e1' else ('textzoom-domain','Domain-L')
    else:
        parent='textzoom-drop-path';code='DP'+('Default' if mode=='default' else 'Zero')+'-'+('E1' if branch=='e1' else 'DualLR')
    return ROOT/f'reproduction/runs/{parent}/{code}-seed{seed}'


def make_router():
    router=APIRouter()
    @router.get('/api/drop-path-factorial')
    def data():
        result=read(OUT/'comparison.json',dict(status='pending',summary=[],comparisons=[]))
        result.update(progress=read(OUT/'progress.json',{}),diagnostic=read(OUT/'three-step-diagnostic.json',{}),consistency=read(OUT/'consistency-comparison.json',{}),consistency_progress=read(OUT/'consistency-progress.json',{}))
        return result

    @router.get('/api/drop-path-factorial/curves')
    def curves(seed:int=42):
        return {branch+'-'+mode:events(folder(branch,mode,seed)/'events.jsonl') for branch in ['e1','dual'] for mode in ['default','zero']}

    @router.get('/api/drop-path-factorial/export.{kind}')
    def export(kind:str):
        names={'report':'中文五种子报告.md','protocol':'protocol.json','diagnostic':'three-step-diagnostic.json','json':'comparison.json',
            'csv':'metrics.csv','paired':'paired.csv','buffers':'dp-zero-state-comparison.json','consistency':'consistency-report.md'}
        if kind not in names or not (OUT/names[kind]).is_file():raise HTTPException(404,'未知或尚未生成')
        return FileResponse(OUT/names[kind],filename=names[kind])
    return router
