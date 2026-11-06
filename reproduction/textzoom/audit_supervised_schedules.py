"""CPU-only completion audit for the fixed supervised schedule study."""
import hashlib,json
from pathlib import Path
import torch
from reproduction.common import ROOT
from reproduction.textzoom.supervised_schedules import group
OUT=ROOT/'reproduction/results/textzoom/supervised-schedules'
def local(p):return Path(str(p).replace('/workspace',str(ROOT)))
def read(p):return json.loads(p.read_text())
def main():
    s=read(OUT/'summary.json');protocol=read(OUT/'locked-protocol.json')
    assert s['status']=='complete' and len(s['runs'])==15 and len(s['jobs'])==10
    assert all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in protocol['source_sha256'].items())
    refs={r['seed']:r for r in s['runs'] if r['code']=='E1'};rows=[]
    for r in s['runs']:
        if r['code']=='E1':continue
        path=local(r['folder']);d=torch.load(path/'last.pth',map_location='cpu',weights_only=False)
        done=read(path/'completed.json');assert d['global_step']==3900 and d['epoch']==30 and d['exposures']==495660 and not done['kd_used'] and done['teacher'] is None
        assert d['config']['student_initial_sha256']==read(local(refs[r['seed']]['folder'])/'config.json')['student_initial_sha256']
        assert all(torch.isfinite(v).all() for v in d['state_dict'].values())
        # AdamW uses named_parameters order for these unchanged single-group optimizers.
        from reproduction.common import ctc_model
        model,_,_=ctc_model('tiny');names=[n for n,p in model.named_parameters()];ids=d['optimizer']['param_groups'][0]['params']
        assert len(names)==len(ids)==174
        steps={g:sorted({int(d['optimizer']['state'][i]['step']) for n,i in zip(names,ids) if group(n)==g}) for g in ['encoder','aggregation','head']}
        expected={'encoder':[1950],'aggregation':[2925],'head':[3900]} if r['code']=='E1-SW' else {g:[3900] for g in steps}
        assert steps==expected
        if r['code']=='E1-SW':
            def first(folder):
                events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
                return {x['step']:(x['ctc_loss'],x['lr']) for x in events if x['event']=='train' and x['step']<=1950}
            a,b=first(path),first(local(refs[r['seed']]['folder']));assert len(a)==195 and all(b[k]==v for k,v in a.items())
        rows.append({'code':r['code'],'seed':r['seed'],'optimizer_steps':steps,'finite_parameters':True,'exposures':d['exposures'],'first1950_match_E1':True if r['code']=='E1-SW' else None})
        del d,model
    result={'status':'passed','new_runs_checked':len(rows),'frozen_sources_match':True,'new_test_inference':False,'runs':rows}
    (OUT/'completion-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    report=OUT/'无蒸馏调度五种子结果.md'
    text=report.read_text();marker='\n## 逐种子固定Last与完成审计\n'
    if marker not in text:
        lookup={(r['code'],r['seed']):r for r in s['runs']}
        lines=[marker,'','|Seed|E1 CER|SW CER|课程 CER|SW改善pp|课程改善pp|','|---|---:|---:|---:|---:|---:|']
        for seed in protocol['seeds']:
            b=lookup['E1',seed]['last_cer_percent'];a=lookup['E1-SW',seed]['last_cer_percent'];c=lookup['E1-C',seed]['last_cer_percent']
            lines.append(f'|{seed}|{b:.3f}|{a:.3f}|{c:.3f}|{b-a:+.3f}|{b-c:+.3f}|')
        lines+=['','CPU完成审计：10次新训练全部3900步、495660次样本暴露、同一官方Tiny初始化，无teacher/KD。SW每个种子前1950步的已记录CTC Loss与学习率均与对应E1完全一致；各组优化器步数和最终参数有限性均通过。固定源码哈希保持一致。','该节由audit_supervised_schedules.py在固定报告生成后追加，未修改训练或统计协议。']
        report.write_text(text+'\n'.join(lines)+'\n')
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
