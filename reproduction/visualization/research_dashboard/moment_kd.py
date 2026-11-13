"""One current page: legacy-preserving KD, normalization control and exposed ESTR."""
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse
from .length_intervention import ROOT,read
from .base_curriculum import events

OUT=ROOT/'reproduction/results/textzoom/moment-kd'
ESTR=ROOT/'reproduction/results/estr/moment-kd-20261113'
PARENTS={'Order-Reverse':'textzoom-order','KD-Reverse-Base':'textzoom-base-curriculum','Norm-Reverse-Base':'textzoom-length-intervention','Moment-Reverse-Base':'textzoom-moment-kd'}


def folder(code,seed):
    if code not in PARENTS or seed not in [42,43,44]:raise HTTPException(400,'无效方法或种子')
    return ROOT/f'reproduction/runs/{PARENTS[code]}/{code}-seed{seed}'


def make_router(error_loader):
    router=APIRouter()
    @router.get('/api/moment-kd')
    def data():
        result=read(OUT/'comparison.json',dict(status='pending',summary=[],comparisons=[]))
        result.update(progress=read(OUT/'progress.json',{}),calibration=read(OUT/'calibration.json',{}),estr=read(ESTR/'comparison.json',{}),normalization_control=read(ROOT/'reproduction/results/textzoom/length-intervention/comparison.json',{}),posterior=read(OUT/'posterior-probes/summary.json',{}))
        return result

    @router.get('/api/moment-kd/curves')
    def curves(seed:int=42):return {code:events(folder(code,seed)/'events.jsonl') for code in PARENTS}

    @router.get('/api/moment-kd/errors')
    def errors(control:str='KD-Reverse-Base',seed:int=42,kind:str='last'):
        if kind not in ['last','best']:raise HTTPException(400,'无效检查点')
        return error_loader(folder('Moment-Reverse-Base',seed),folder(control,seed),kind,'all',0,20)

    @router.get('/api/moment-kd/export.{kind}')
    def export(kind:str):
        names={'report':OUT/'中文新损失报告.md','protocol':OUT/'protocol.json','calibration':OUT/'calibration.json',
            'csv':OUT/'metrics.csv','paired':OUT/'paired-differences.csv','gradients':OUT/'gradient-snapshots.csv',
            'json':OUT/'comparison.json','figure':OUT/'comparison.png','pdf':OUT/'comparison.pdf',
            'estr':ESTR/'中文ESTR报告.md','estr-json':ESTR/'comparison.json'}
        if kind not in names or not names[kind].is_file():raise HTTPException(404,'未知或尚未生成的导出')
        return FileResponse(names[kind],filename=names[kind].name)
    return router
