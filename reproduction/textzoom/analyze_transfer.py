"""Post-hoc teacher-transfer analysis from existing predictions; no model training."""
import csv,json
from collections import defaultdict
from pathlib import Path
from rapidfuzz.distance import Levenshtein
from reproduction.common import ROOT
from reproduction.textzoom.data import normalize
OUT=ROOT/'reproduction/results/textzoom'

def load(report,view):
    records={}
    for path in report.parent.glob(report.stem+f'-*-{view}-predictions.jsonl'):
        for line in path.open():
            row=json.loads(line);key=row['sample_id'];assert key not in records
            records[key]={'gt':normalize(row['ground_truth']),'pred':normalize(row['prediction'])}
    assert len(records)==4373
    return records

def aligned(gt,pred):
    values=[None]*len(gt);i=j=0;insertions=0
    for op in Levenshtein.editops(gt,pred):
        while i<op.src_pos and j<op.dest_pos:values[i]=pred[j];i+=1;j+=1
        if op.tag=='replace':values[i]=pred[j];i+=1;j+=1
        elif op.tag=='delete':i+=1
        else:j+=1;insertions+=1
    while i<len(gt) and j<len(pred):values[i]=pred[j];i+=1;j+=1
    return values,insertions

def compare(teacher,baseline,candidate,seed):
    assert teacher.keys()==baseline.keys()==candidate.keys()
    groups=defaultdict(lambda:{'samples':0,'baseline_correct':0,'kd_correct':0,'gains':0,'harms':0,'baseline_edits':0,'kd_edits':0,'characters':0})
    characters=defaultdict(lambda:{'occurrences':0,'baseline_correct':0,'kd_correct':0,'gains':0,'harms':0,'same_teacher_wrong_harms':0})
    examples=[];same_wrong_harms=0
    for key,t in teacher.items():
        b,c=baseline[key],candidate[key];gt=t['gt'];assert gt==b['gt']==c['gt']
        tc=t['pred']==gt;bc=b['pred']==gt;cc=c['pred']==gt;gain=not bc and cc;harm=bc and not cc
        for group in ['all','teacher_correct' if tc else 'teacher_wrong',('teacher_correct' if tc else 'teacher_wrong')+'/'+('baseline_correct' if bc else 'baseline_wrong')]:
            row=groups[group];row['samples']+=1;row['baseline_correct']+=bc;row['kd_correct']+=cc;row['gains']+=gain;row['harms']+=harm;row['baseline_edits']+=Levenshtein.distance(gt,b['pred']);row['kd_edits']+=Levenshtein.distance(gt,c['pred']);row['characters']+=len(gt)
        copying=harm and not tc and c['pred']==t['pred'];same_wrong_harms+=copying
        if gain or harm:
            examples.append({'seed':seed,'sample_id':key,'ground_truth':gt,'teacher_hr':t['pred'],'baseline_lr':b['pred'],'kd_lr':c['pred'],'teacher_correct':tc,'effect':'gain' if gain else 'harm','same_teacher_wrong_prediction':copying})
        ta,_=aligned(gt,t['pred']);ba,_=aligned(gt,b['pred']);ca,_=aligned(gt,c['pred'])
        for i,ch in enumerate(gt):
            reliable=ta[i]==ch;before=ba[i]==ch;after=ca[i]==ch
            for char in [ch,'ALL']:
                row=characters[(char,reliable)];row['occurrences']+=1;row['baseline_correct']+=before;row['kd_correct']+=after;row['gains']+=not before and after;row['harms']+=before and not after;row['same_teacher_wrong_harms']+=before and not after and not reliable and ca[i]==ta[i]
    for row in groups.values():
        row['word_accuracy_change_pp']=100*(row['kd_correct']-row['baseline_correct'])/row['samples'];row['cer_change_pp']=100*(row['kd_edits']-row['baseline_edits'])/max(1,row['characters'])
    return {'seed':seed,'groups':dict(groups),'characters':[{'character':ch,'teacher_character_correct':correct,**row} for (ch,correct),row in sorted(characters.items())],'same_teacher_wrong_word_harms':same_wrong_harms,'examples':examples}

def main():
    teacher=load(OUT/'E0-official-tiny.json','hr');adapted=load(OUT/'T-hrft-best.json','hr')
    entries=json.loads((OUT/'followup/repeat-completed.json').read_text())['experiments'];runs=[]
    for seed in [42,43,44]:
        reports={e['family']:Path(e['reports']['last'].replace('/workspace',str(ROOT))) for e in entries if e['seed']==seed}
        result=compare(teacher,load(reports['E1'],'lr'),load(reports['E2'],'lr'),seed);runs.append(result)
    adapted_result=compare(adapted,load(OUT/'E1-lrft-last.json','lr'),load(OUT/'E2-adaptedKD-last.json','lr'),42)
    result={'status':'complete','analysis_type':'posthoc_existing_predictions','primary_checkpoint':'last','unique_test_images':4373,'seeds':[42,43,44],'teacher_input':'HR','student_input':'LR','raw_teacher_hr_accuracy_percent':100*sum(r['gt']==r['pred'] for r in teacher.values())/4373,'adapted_teacher_hr_accuracy_percent':100*sum(r['gt']==r['pred'] for r in adapted.values())/4373,'runs':[{k:v for k,v in r.items() if k!='examples'} for r in runs],'adapted_teacher_seed42':{k:v for k,v in adapted_result.items() if k!='examples'},'limitations':['Post-hoc test-set diagnostics; do not choose weighting thresholds or hyperparameters on these test groups.','Edit-path character attribution can be ambiguous; insertions are included in CER but not GT-position character accuracy.','Similar teacher/student errors are associations, not causal proof of knowledge copying.','Three seeds reuse the same 4373 images, not three independent test datasets.','Confidence and image-quality weights are not inferred from greedy prediction files.']}
    (OUT/'teacher-transfer-analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    fields=['seed','group',*next(iter(runs[0]['groups'].values())).keys()]
    with (OUT/'teacher-transfer-groups.csv').open('w') as stream:
        w=csv.DictWriter(stream,fields,lineterminator='\n');w.writeheader();w.writerows({'seed':r['seed'],'group':g,**v} for r in runs for g,v in r['groups'].items())
    with (OUT/'teacher-transfer-cases.jsonl').open('w') as stream:
        for r in runs:
            for item in r['examples']:stream.write(json.dumps(item,ensure_ascii=False)+'\n')
    lines=['# HR→LR 教师知识迁移：已有三种子逐样本分析','','不训练新模型，固定 Last，逐一匹配 4373 张测试图的原始 HR 教师、E1 LR 和 E2 LR 预测。这是事后诊断，不用测试分组选择超参数。','','| Seed | 教师 HR 分组 | 样本数 | KD 新增正确 | KD 丢失正确 | 词准变化 pp | CER 变化 pp |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in runs:
        for group in ['all','teacher_correct','teacher_wrong']:
            v=r['groups'][group];lines.append(f"| {r['seed']} | {group} | {v['samples']} | {v['gains']} | {v['harms']} | {v['word_accuracy_change_pp']:+.3f} | {v['cer_change_pp']:+.3f} |")
    lines+=['','## 当前能支持的判断','','原始 HR 教师预测错误的 336 张图上，三个种子的词准净得分别为 +1、+2、+4 张，不能假定教师错误样本只有负作用。在教师预测正确的 4037 张图上，净得为 +6、+9、+10 张，但也分别丢失 83、72、76 张原本识别正确的图。损害不仅出现在错误教师组；两组样本数和原本学生正确率不同，不能只按绝对损害数比较风险。','','教师错误且基线学生原本正确的样本中，KD 丢失正确的比例为 4/41、3/39、3/42；教师正确组对应为 83/3167、72/3156、76/3177。前者条件风险更高，但样本很少。这支持将正确性门控作为需要验证的对照，不支持预先认定硬过滤一定优于普通 KD。','','HR 适配教师的 seed42：教师正确组新增 70、丢失 80；教师错误组新增 2、丢失 5，总计净减 13 张。该组退步也不能完全由教师自身的识别错误解释；尚需训练/开发集上的分布与置信度诊断。','','## 字符层面的迁移','','按真值字符位置对齐教师、基线及 KD 预测，保留替换与删除；插入单独计入 CER。重复字符可能存在多条等价编辑路径，因此这里用于定位问题，不作为 CTC 隐状态对齐已解决的证据。','','| Seed | 教师字符是否正确 | 真值字符位置数 | 学生新增正确字符 | 学生丢失正确字符 | 丢失时与教师同错 |','| --- | --- | ---: | ---: | ---: | ---: |']
    for r in runs:
        for v in r['characters']:
            if v['character']=='ALL':lines.append(f"| {r['seed']} | {'正确' if v['teacher_character_correct'] else '错误'} | {v['occurrences']} | {v['gains']} | {v['harms']} | {v['same_teacher_wrong_harms']} |")
    lines+=['','HR 适配教师的 seed42 对照、逐字符明细和四象限分组保存在 JSON。组内既有收益也可能有损害；不能把所有退步归因于教师错误，不能据测试结果选择最佳门控阈值。正确性门控仅在训练有标签时可用；未来 E3 的选模、置信度尺度及权重均只在训练/开发集确定。','','完整数据：[JSON](teacher-transfer-analysis.json)、[分组 CSV](teacher-transfer-groups.csv)。逐样本得失保存在 `teacher-transfer-cases.jsonl`，原始预测与图像均保留。']
    (OUT/'教师知识迁移分析.md').write_text('\n'.join(lines)+'\n');print(json.dumps({'teacher_hr_accuracy':result['raw_teacher_hr_accuracy_percent'],'groups':[{'seed':r['seed'],'groups':r['groups']} for r in runs]},ensure_ascii=False))
if __name__=='__main__':main()
