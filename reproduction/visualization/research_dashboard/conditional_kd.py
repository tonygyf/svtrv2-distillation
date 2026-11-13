"""Single-pilot current view, with the old loss studies kept in archive."""
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse
from .length_intervention import ROOT,read
from .base_curriculum import events

OUT=ROOT/'reproduction/results/textzoom/conditional-kd'
PARENTS={'Select-Reverse-Base':'textzoom-conditional','Order-Reverse':'textzoom-order','KD-Reverse-Base':'textzoom-base-curriculum'}


def folder(code):
    if code not in PARENTS:raise HTTPException(400,'无效对照')
    return ROOT/f'reproduction/runs/{PARENTS[code]}/{code}-seed42'


def make_router(error_loader):
    router=APIRouter()
    @router.get('/api/conditional-kd')
    def data():
        result=read(OUT/'comparison.json',dict(status='pending',metrics=[],pairs=[]))
        result['progress']=read(OUT/'progress.json',{})
        return result

    @router.get('/api/conditional-kd/curves')
    def curves():return {code:events(folder(code)/'events.jsonl') for code in PARENTS}

    @router.get('/api/conditional-kd/errors')
    def errors(control:str='Order-Reverse'):
        return error_loader(folder('Select-Reverse-Base'),folder(control),'last','all',0,20)

    @router.get('/api/conditional-kd/export.{kind}')
    def export(kind:str):
        names={'report':'中文开发报告.md','protocol':'protocol.json','json':'comparison.json','csv':'metrics.csv','selection':'selection-curve.csv',
            'groups':'existing-length-teacher-groups.csv','characters':'existing-character-errors.csv','evidence':'existing-evidence.json'}
        if kind not in names or not (OUT/names[kind]).is_file():raise HTTPException(404,'未知或尚未生成')
        return FileResponse(OUT/names[kind],filename=names[kind])
    return router
