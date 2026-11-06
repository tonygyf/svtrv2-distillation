"""CPU-only final parameter, cache and same-image comparison audit for AGRD-v1."""
import json
import torch
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.paired_comparison import paired_arrays,intervals
OUT=ROOT/'reproduction/results/textzoom/agrd-training'
def main():
    run=ROOT/'reproduction/runs/textzoom-agrd/AGRD-v1-seed42';d=torch.load(run/'last.pth',map_location='cpu',weights_only=False)
    assert d['global_step']==3900 and d['epoch']==30 and len(d['optimizer']['state'])==178
    assert {int(v['step']) for v in d['optimizer']['state'].values()}=={3900}
    assert all(torch.isfinite(v).all() for v in d['state_dict'].values())
    assert d['config']['student_initial_sha256']==read(ROOT/'reproduction/runs/textzoom/E1-lrft/config.json')['student_initial_sha256']
    cache=read(OUT/'cache.json');assert sha(ROOT/'reproduction/runs/textzoom-agrd/diagnostics/full-targets.pth')==cache['target_sha256']
    events=[json.loads(x) for x in (run/'events.jsonl').read_text().splitlines()];validation=[r for r in events if r['event']=='validation'];assert len(validation)==30
    last=read(OUT/'AGRD-v1-seed42-last.json')['rows'][0]
    assert last['accuracy']==validation[-1]['metrics']['accuracy'] and last['cer']==validation[-1]['metrics']['cer']
    save(OUT/'completion-audit.json',{'status':'passed','optimizer_parameter_tensors':178,'optimizer_steps':3900,'same_E1_initialization':True,'frozen_teacher_cache_verified':True,'finite_parameters':True,'dev_validation_matches_evaluation':True,'test_inference':False,'new_parameters':82208,'total_parameters':5210463})
    controls=read(ROOT/'reproduction/results/textzoom/e3-repeat/repeat-summary.json')['runs'];paired=[]
    for code in ['E1','E3-B']:
        baseline=next(r for r in controls if r['code']==code and r['seed']==42)['reports']['last']
        paired.append({'candidate':'AGRD-v1','baseline':code,**intervals(*paired_arrays([OUT/'AGRD-v1-seed42-last.json'],[baseline]))})
    save(OUT/'single-seed-paired.json',{'comparisons':paired,'scope':'conditional on fitted seed42 models only; not cross-seed evidence'})
    report=OUT/'AGRD单种子结果.md';text=report.read_text();marker='\n## 逐图配对与完成审计\n'
    if marker not in text:
        lines=[marker,'改善为正表示AGRD更好；区间仅条件于当前已拟合模型，开发集复用、无多重比较或场景聚类校正。']
        for r in paired:lines.append(f"- 相对{r['baseline']}：CER改善{r['cer_improvement_pp']:+.3f}pp；逐图95%CI {r['conditional_image_ci95']['cer']}。")
        lines.append('178个参数张量均有3900步优化器状态；与E1同一初始化、16522张训练图目标缓存哈希不变、训练与重评估的开发结果一致。教师离线目标无更新，推理只需LR。')
        report.write_text(text+'\n'.join(lines)+'\n')
    print('AGRD_AUDIT passed; paired',[(r['baseline'],r['cer_improvement_pp'],r['conditional_image_ci95']['cer']) for r in paired])
if __name__=='__main__':main()
