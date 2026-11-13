"""Current fixed-budget DropPath factorial and conditional consistency extension."""
from fastapi import APIRouter,HTTPException
from fastapi.responses import FileResponse
from .length_intervention import ROOT,read
from .base_curriculum import events

OUT=ROOT/'reproduction/results/textzoom/drop-path-factorial'
AUDIT=ROOT/'reproduction/results/blank-audit-20261113'


def folder(branch,mode,seed):
    if branch not in ['e1','dual'] or mode not in ['default','zero'] or seed not in [42,43,44,123,2024]:raise HTTPException(400,'无效设置')
    if mode=='default' and seed in [42,43,44]:
        parent,code=('textzoom-aligned','Aligned-E1') if branch=='e1' else ('textzoom-domain','Domain-L')
    else:
        parent='textzoom-drop-path';code='DP'+('Default' if mode=='default' else 'Zero')+'-'+('E1' if branch=='e1' else 'DualLR')
    return ROOT/f'reproduction/runs/{parent}/{code}-seed{seed}'


def make_router():
    router=APIRouter()
    @router.get('/api/blank-audit')
    def blank_audit():
        test=read(AUDIT/'test-comparison.json',{})
        blank=read(AUDIT/'blank-comparison.json',{})
        return dict(progress=read(AUDIT/'progress.json',{}),task_a=read(AUDIT/'progress-a.json',{}),
            task_b=read(AUDIT/'progress-b.json',{}),
            test={k:test.get(k) for k in ['status','summary','comparisons','interactions','passes_fixed_test_review_rule']},
            blank={k:blank.get(k) for k in ['status','summary','conclusions','fits']})

    @router.get('/api/blank-audit/export.{kind}')
    def blank_export(kind:str):
        paper=ROOT/'reproduction/results/paper-evidence-20261114'
        papers={'evidence-map':paper/'论文证据地图.md','methods':ROOT/'reproduction/docs/paper-evidence-methods-20261114.md',
            'paper-table':paper/'paper-main-dev-summary.csv','calibration-figure':paper/'figures/blank-calibration.pdf',
            'teacher-figure':paper/'figures/teacher-correctness.pdf','test-figure':paper/'figures/test-paired-review.pdf',
            'blank-figure':paper/'figures/blank-counterexample.pdf'}
        if kind in papers:
            if not papers[kind].is_file():raise HTTPException(404,'尚未生成')
            return FileResponse(papers[kind],filename=papers[kind].name)
        files={'protocol':'protocol.json','report':'中文综合总结.md','test-report':'步骤A-测试集统一复核.md',
            'blank-report':'步骤B-blank校准报告.md','test-csv':'test-metrics.csv','test-paired':'test-paired.csv',
            'blank-csv':'blank-metrics.csv','blank-paired':'blank-paired.csv','calibration':'blank-calibration.csv',
            'test-json':'test-comparison.json','blank-json':'blank-comparison.json'}
        if kind not in files or not (AUDIT/files[kind]).is_file():raise HTTPException(404,'尚未生成')
        return FileResponse(AUDIT/files[kind],filename=files[kind])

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
            'csv':'metrics.csv','paired':'paired.csv','buffers':'dp-zero-state-comparison.json','consistency-protocol':'consistency-protocol.json','consistency':'consistency-report.md'}
        if kind not in names or not (OUT/names[kind]).is_file():raise HTTPException(404,'未知或尚未生成')
        return FileResponse(OUT/names[kind],filename=names[kind])
    return router
