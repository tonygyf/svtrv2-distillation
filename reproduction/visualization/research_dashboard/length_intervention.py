"""Separate current page for the registered three-seed reduction intervention."""
from pathlib import Path
import json
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse
from .base_curriculum import events

ROOT=Path('/home/gyf/svtrv2-distillation')
OUT=ROOT/'reproduction/results/textzoom/length-intervention'
PARENTS={'Order-Reverse':'textzoom-order','KD-Reverse-Base':'textzoom-base-curriculum','Norm-Reverse-Base':'textzoom-length-intervention'}


def read(path,default=None):return json.loads(path.read_text()) if path.exists() else default


def folder(code,seed):
    if code not in PARENTS or seed not in [42,43,44]:raise HTTPException(400,'无效方法或种子')
    return ROOT/f'reproduction/runs/{PARENTS[code]}/{code}-seed{seed}'


def make_router(error_loader):
    router=APIRouter()
    @router.get('/api/length-intervention')
    def data():
        result=read(OUT/'comparison.json',dict(status='pending',summary=[],comparisons=[]))
        result['progress']=read(OUT/'progress.json',{})
        result['scale']=read(OUT/'calibration.json',{}).get('scale')
        result['provenance']=read(OUT/'loss-provenance.json',{})
        return result

    @router.get('/api/length-intervention/curves')
    def curves(seed:int=42):
        result={}
        for code in PARENTS:
            result[code]=events(folder(code,seed)/'events.jsonl')
        return result

    @router.get('/api/length-intervention/errors')
    def errors(control:str='KD-Reverse-Base',seed:int=42,kind:str='last'):
        if kind not in ['last','best']:raise HTTPException(400,'无效检查点')
        return error_loader(folder('Norm-Reverse-Base',seed),folder(control,seed),kind,'all',0,20)

    @router.get('/api/length-intervention/figure')
    def figure():
        path=OUT/'comparison.png'
        if not path.exists():raise HTTPException(404,'三种子分析尚未完成')
        return FileResponse(path)

    @router.get('/api/length-intervention/export.{kind}')
    def export(kind:str):
        names={'report':'中文干预报告.md','provenance':'损失来源核查.md','provenance-json':'loss-provenance.json',
            'protocol':'protocol.json','calibration':'calibration.json','csv':'metrics.csv',
            'paired':'paired-differences.csv','gradients':'gradient-snapshots.csv','json':'comparison.json','pdf':'comparison.pdf'}
        if kind not in names:raise HTTPException(404,'未知导出')
        path=OUT/names[kind]
        if not path.exists():raise HTTPException(404,'尚未生成')
        return FileResponse(path,filename=path.name)
    return router
