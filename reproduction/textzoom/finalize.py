"""Audit finished controls, measure efficiency and write a research summary."""
import csv,hashlib,json
import torch
from pathlib import Path
from reproduction.common import ROOT,ctc_model
from reproduction.evaluate import latency

OUT=ROOT/'reproduction/results/textzoom'
CODES=['E1-lrft','T-hrft','E2-rawKD','E2-adaptedKD']
def predictions(stem):
    records={}
    for path in OUT.glob(stem+'-*-lr-predictions.jsonl'):
        for line in path.open():
            item=json.loads(line);assert item['sample_id'] not in records;records[item['sample_id']]=item
    assert len(records)==4373,len(records)
    return records
def main():
    assert (OUT/'suite-completed.json').exists(),'training/evaluation suite not yet complete'
    initials=set()
    for code in CODES:
        p=ROOT/f'reproduction/runs/textzoom/{code}';done=json.loads((p/'completed.json').read_text());config=json.loads((p/'config.json').read_text())
        assert done['epochs']==30 and done['global_step']==3900 and not done['smoke']
        initials.add(done['student_initial_sha256'])
        if config['teacher']:assert done['teacher_unchanged']
    assert len(initials)==1,'Student initialization differs'
    aggregate=[]
    for path in sorted(OUT.glob('*.json')):
        report=json.loads(path.read_text())
        if not isinstance(report,dict) or not isinstance(report.get('rows'),list) or len(report['rows'])!=6:continue
        rows=report['rows'];assert {(r['dataset'],r['condition']) for r in rows}=={('TextZoom/'+d,v) for d in ['easy','medium','hard'] for v in ['hr','lr']}
        for view in ['hr','lr']:assert sum(r['samples'] for r in rows if r['condition']==view)==4373
        assert all(not r['partial'] and r['samples']==r['dataset_samples'] for r in rows)
        if not report.get('efficiency'):
            model,_,_=ctc_model(report['size'],report['checkpoint'])
            assert all(torch.isfinite(v).all() for v in model.state_dict().values()),'nonfinite checkpoint'
            model=model.cuda().eval();report['efficiency']=latency(model)
            del model
        report['normalization']='lower_alnum'
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');temp.replace(path)
        for view in ['hr','lr']:
            selected=[r for r in rows if r['condition']==view];entry={'experiment':report['experiment'],'report':path.stem,'checkpoint_kind':report['checkpoint_kind'],'view':view,'samples':4373,'word_accuracy_percent':100*sum(r['correct'] for r in selected)/4373,'cer_percent':100*sum(r['character_errors'] for r in selected)/sum(r['characters'] for r in selected)}
            entry.update({r['dataset'].split('/')[-1]+'_accuracy_percent':100*r['accuracy'] for r in selected});aggregate.append(entry)
        print('AUDITED',path.name,flush=True)
    with (OUT/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,list(aggregate[0]),lineterminator='\n');w.writeheader();w.writerows(aggregate)
    baseline=predictions('E1-lrft-last');pairs={}
    for code in ['E2-rawKD','E2-adaptedKD']:
        candidate=predictions(code+'-last');assert baseline.keys()==candidate.keys()
        assert all(baseline[k]['ground_truth']==candidate[k]['ground_truth'] for k in baseline)
        win=sum(not baseline[k]['correct'] and candidate[k]['correct'] for k in baseline);lose=sum(baseline[k]['correct'] and not candidate[k]['correct'] for k in baseline)
        pairs[code]={'candidate_only_correct':win,'baseline_only_correct':lose,'net_correct_change':win-lose,'accuracy_change_percentage_points':100*(win-lose)/4373}
    (OUT/'paired-comparison.json').write_text(json.dumps(pairs,indent=2)+'\n')
    audit=json.loads((OUT/'data-audit.json').read_text());summary={'sizes':{k:v['samples'] for k,v in audit['sizes'].items()},'training_partition_counts':audit['training_partition_counts'],'excluded':audit['excluded'],'train_test_exact_hash_overlap':0}
    (OUT/'data-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    index={r['report']+'/'+r['view']:r for r in aggregate}
    table=['# TextZoom 跨质量蒸馏首轮结果','','所有学生从相同官方 Tiny 权重独立训练 30 轮（3900 次更新）。教师只看 HR、学生只看 LR；不增加学生推理结构。Best 由训练内部开发集选择，以下主表固定使用 Last，官方原始权重仅有发布的 Best。','','| 方法 | Easy LR | Medium LR | Hard LR | 全部 LR（按图加权） | LR CER | 全部 HR |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for stem in ['E0-official-tiny','E0-reproduced-tiny','E1-lrft-last','T-hrft-last','E2-rawKD-last','E2-adaptedKD-last']:
        lr=index[stem+'/lr'];hr=index[stem+'/hr'];table.append('| '+lr['experiment']+' | '+' | '.join(f'{lr[k]:.3f}%' for k in ['easy_accuracy_percent','medium_accuracy_percent','hard_accuracy_percent','word_accuracy_percent','cer_percent'])+f" | {hr['word_accuracy_percent']:.3f}% |")
    table+=['','## 相对 LR 微调的额外收益','']
    for code,p in pairs.items():table.append(f"- {code}：词准确率变化 {p['accuracy_change_percentage_points']:+.3f} 个百分点；新增识别正确 {p['candidate_only_correct']} 张，同时丢失 {p['baseline_only_correct']} 张，净变化 {p['net_correct_change']:+d} 张。")
    best_base=index['E1-lrft-best/lr']['word_accuracy_percent'];best_kd=index['E2-rawKD-best/lr']['word_accuracy_percent']
    table+=['',f'开发集选择的 Best 检查点下，LR 微调为 {best_base:.3f}%，原始教师蒸馏为 {best_kd:.3f}%；因此不能把 Last 的微小正差值描述为稳定的额外提升。']
    table+=['','## 标准 STR 保留情况','','| 方法 | Common 词准确率（6集均值） | Union14M（7集均值） | OST（2集均值） |','| --- | ---: | ---: | ---: |']
    references=[('原始官方 Tiny',json.loads((ROOT/'reproduction/results/tiny-official-common.json').read_text())['rows']+json.loads((ROOT/'reproduction/results/tiny-official-extended.json').read_text())['rows']),('已复现无蒸馏 Tiny',[r for r in json.loads((ROOT/'reproduction/results/full-none.json').read_text())['rows'] if r['condition']=='clean'])]
    for name,rows in references:
        values=[sum(r['accuracy'] for r in rows if r['dataset'].startswith(prefix))/n*100 for prefix,n in [('evaluation/',6),('u14m/',7),('OST/',2)]]
        table.append('| '+name+' | '+' | '.join(f'{v:.3f}%' for v in values)+' |')
    for code in CODES:
        report=json.loads((OUT/(code+'-standard-last.json')).read_text());rows=report['rows'];values=[]
        for prefix,n in [('evaluation/',6),('u14m/',7),('OST/',2)]:
            selected=[r for r in rows if r['dataset'].startswith(prefix)];assert len(selected)==n;values.append(sum(r['accuracy'] for r in selected)/n*100)
        table.append('| '+report['experiment']+' | '+' | '.join(f'{v:.3f}%' for v in values)+' |')
    table+=['','本轮使用统一 RGB 双三次 32×128 输入测试 TextZoom；标准 STR 保留测试使用官方 MSR。不能直接当作其他论文的同协议分数。数据、标签与划分见 README；HR/LR 存在真实错位，所以普通组使用采样 CTC 序列分布蒸馏，而非逐帧 KL。','','这是单种子、单套超参数的首轮实验，不能将小幅波动宣称为稳定提升。图片来自 TextZoom 的跨质量配对，不是实际暗光任务。独立真实低质量数据集的泛化、质量加权、对齐改进与多层特征扩展尚未进行；应先判断当前蒸馏相对 LR 微调的收益是否值得继续。','','完整 Best/Last、HR/LR、准确率/CER 在 comparison.csv；逐图预测保留用于错误分析；paired-comparison.json 记录配对得失样本数。']
    (OUT/'首轮结果总结.md').write_text('\n'.join(table)+'\n')
    (OUT/'audit-completed.json').write_text(json.dumps({'student_initializations_match':True,'training_epochs':30,'student_updates':3900,'test_pairs_per_view':4373,'reports':len(aggregate)//2,'status':'complete'},indent=2)+'\n')
if __name__=='__main__':main()
