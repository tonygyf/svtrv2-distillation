"""CPU-only completion and descriptive teacher-conflict group audit."""
import json,hashlib,collections
import torch
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.paired_comparison import load_cases
from reproduction.textzoom.data import normalize
OUT=ROOT/'reproduction/results/textzoom/ccsd'
def main():
    protocol=read(OUT/'locked-protocol.json');assert all(sha(ROOT/f)==h for f,h in protocol['source_sha256'].items())
    assert sha(ROOT/'reproduction/runs/textzoom-ccsd/diagnostics/candidates.jsonl')==read(OUT/'candidate-audit.json')['cache_sha256']
    run=ROOT/'reproduction/runs/textzoom-ccsd/CCSD-v1-seed42';state=torch.load(run/'last.pth',map_location='cpu',weights_only=False)
    assert state['global_step']==3900 and state['epoch']==30 and len(state['optimizer']['state'])==174
    assert all(int(v['step'])==3900 for v in state['optimizer']['state'].values()) and all(torch.isfinite(v).all() for v in state['state_dict'].values())
    assert state['config']['student_initial_sha256']==read(ROOT/'reproduction/runs/textzoom/E1-lrft/config.json')['student_initial_sha256']
    baseline=load_cases(ROOT/'reproduction/results/textzoom/e3/E1-last.json');candidate=load_cases(OUT/'CCSD-v1-seed42-last.json');assert baseline.keys()==candidate.keys()
    cache={r['sample_id']:r for r in map(json.loads,(ROOT/'reproduction/runs/textzoom-ccsd/diagnostics/dev-candidates.jsonl').read_text().splitlines())};assert cache.keys()==baseline.keys()
    groups=collections.defaultdict(list)
    for key,b in baseline.items():
        c=candidate[key];r=cache[key];assert b[0]==c[0]==normalize(r['train_label'])
        groups['teacher_correct' if normalize(r['teacher_HR_prediction'])==b[0] else 'teacher_wrong'].append((b,c))
        groups['no_candidates' if not r['negatives'] else 'has_teacher_negative_margin' if any(x['teacher_margin']<0 for x in r['negatives']) else 'all_teacher_margins_nonnegative'].append((b,c))
    rows=[];total_chars=sum(len(x[0]) for x in baseline.values())
    for group,pairs in groups.items():
        edit_gain=sum(b[1]-c[1] for b,c in pairs);chars=sum(len(b[0]) for b,c in pairs)
        rows.append({'group':group,'samples':len(pairs),'character_edit_improvement':edit_gain,'word_gains':sum(not b[2] and c[2] for b,c in pairs),'word_harms':sum(b[2] and not c[2] for b,c in pairs),'CER_improvement_within_group_pp':100*edit_gain/max(1,chars),'contribution_to_total_CER_improvement_pp':100*edit_gain/total_chars})
    save(OUT/'completion-audit.json',{'status':'passed','frozen_sources_match':True,'same_E1_initialization':True,'optimizer_parameter_tensors':174,'optimizer_steps':3900,'parameter_count':5128255,'teacher_target_cache_unchanged':True,'finite_parameters':True,'new_test_inference':False})
    save(OUT/'teacher-group-analysis.json',{'rows':rows,'scope':'posthoc descriptive dev comparison; groups overlap across teacher-correctness vs margin-conflict partitions; not causal attribution or tuning'})
    path=OUT/'E单种子开发结果.md';s=path.read_text();marker='\n## 事后分组与完成审计\n'
    if marker not in s:
        lines=[marker,'两套分组各自构成分区，不可跨分组体系累加。改善为正表示CCSD更好。','','|分组|图数|净编辑数改善|新增正确词|丢失正确词|总CER改善贡献pp|','|---|---:|---:|---:|---:|---:|']
        for r in rows:lines.append(f"|{r['group']}|{r['samples']}|{r['character_edit_improvement']}|{r['word_gains']}|{r['word_harms']}|{r['contribution_to_total_CER_improvement_pp']:+.3f}|")
        lines+=['','该描述不能证明退化由教师错误、间隔尺度或其他机制中的哪一个造成。训练源码哈希、缓存哈希、同一初始化、174个参数张量的3900步状态和有限性均通过审计。']
        path.write_text(s+'\n'.join(lines)+'\n')
    print('CCSD_AUDIT passed',rows,flush=True)
if __name__=='__main__':main()
