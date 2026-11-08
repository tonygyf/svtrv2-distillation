"""Paired three-seed summaries and error evidence, using development predictions only."""
import collections,csv,gzip,io,json,statistics
import numpy as np
from rapidfuzz.distance import Levenshtein
from reproduction.textzoom.staged_repeat import ROOT,OUT,RUN,read,save,guard,sha
from reproduction.textzoom.data import normalize
from reproduction.textzoom.paired_comparison import intervals
CODES=['Aligned-E1','Domain-H','Domain-HK','StageAux-S1','StageAux-S2']
PAIRS=[('StageAux-S1','Domain-H'),('StageAux-S2','StageAux-S1'),('StageAux-S2','Domain-HK'),('StageAux-S1','Aligned-E1'),('StageAux-S2','Aligned-E1')]
NAMES={'Aligned-E1':'E1·单LR监督','Domain-H':'H·固定HR辅助','Domain-HK':'HK·固定HR辅助+KD','StageAux-S1':'S1·三阶段辅助','StageAux-S2':'S2·三阶段辅助+KD'}

def folder_for(code,seed):
    base='textzoom-aligned' if code=='Aligned-E1' else 'textzoom-domain' if code.startswith('Domain-') else 'textzoom-staged-aux'
    return ROOT/f'reproduction/runs/{base}/{code}-seed{seed}'
def cases_for(folder,kind):
    rows=[json.loads(s) for s in (folder/f'{kind}-dev-predictions.jsonl').read_text().splitlines()];cases={r['sample_id']:r for r in rows};assert len(rows)==len(cases)==837
    for r in cases.values():
        g,p=normalize(r['ground_truth']),normalize(r['prediction']);assert r['edits']==Levenshtein.distance(g,p) and r['correct']==(g==p)
    return cases

def collect():
    rows=[];cases={};initial=None;split_hash=None
    shared=read(RUN/'StageAux-S1-seed42/config.json')
    shared_keys=['epochs','batch_size','train_samples','dev_samples','official_loss','official_optimizer','official_scheduler','effective_peak_lr']
    for code in CODES:
        for seed in [42,43,44]:
            folder=folder_for(code,seed)
            if not (folder/'completed.json').exists():continue
            cfg=read(folder/'config.json');assert cfg['seed']==seed and cfg['epochs']==30 and cfg['batch_size']==128
            assert all(cfg[k]==shared[k] for k in shared_keys),'Reference training recipe differs'
            assert all(sha(ROOT/f)==h for f,h in cfg['source_sha256'].items()),'Reference source changed'
            if initial is None:initial=cfg['student_initial_sha256'];split_hash=cfg['data_audit_sha256']
            assert cfg['student_initial_sha256']==initial and cfg['data_audit_sha256']==split_hash
            events=[json.loads(s) for s in (folder/'events.jsonl').read_text().splitlines()];val=[r for r in events if r['event']=='validation'];assert len(val)==30
            best=max(range(30),key=lambda i:val[i]['metrics']['accuracy'])
            for kind,index in [('last',29),('best',best)]:
                case=cases_for(folder,kind);cases[code,seed,kind]=case;gt=[normalize(r['ground_truth']) for r in case.values()]
                errors=sum(r['edits'] for r in case.values());correct=sum(r['correct'] for r in case.values());chars=sum(map(len,gt));assert chars==4303
                metric=val[index]['metrics'];assert abs(correct/837-metric['accuracy'])<1e-12 and errors==metric['character_errors']
                rows.append(dict(code=code,name=NAMES[code],seed=seed,kind=kind,epoch=index+1,accuracy=100*correct/837,cer=100*errors/chars,correct=correct,character_errors=errors,samples=837,characters=chars,source=str(folder.relative_to(ROOT)),predictions_sha256=sha(folder/f'{kind}-dev-predictions.jsonl')))
    return rows,cases

def summarize(rows):
    result={}
    for kind in ['last','best']:
        result[kind]=[]
        for code in CODES:
            selected=[r for r in rows if r['kind']==kind and r['code']==code]
            if not selected:continue
            row=dict(code=code,name=NAMES[code],n=len(selected),seeds=[r['seed'] for r in selected])
            for metric in ['accuracy','cer']:
                values=[r[metric] for r in selected];row[metric+'_mean']=statistics.mean(values);row[metric+'_std']=statistics.stdev(values) if len(values)>1 else None
            result[kind].append(row)
    return result

def pairwise(cases,write_errors=True):
    comparisons=[];evidence=[]
    for candidate,control in PAIRS:
        seeds=[s for s in [42,43,44] if (candidate,s,'last') in cases and (control,s,'last') in cases]
        if not seeds:continue
        delta_e=[];delta_w=[];perseed=[];keys0=None;lengths=None;substitutions=collections.Counter()
        for seed in seeds:
            a,b=cases[candidate,seed,'last'],cases[control,seed,'last'];keys=sorted(a);assert a.keys()==b.keys()
            if keys0 is None:keys0=keys;lengths=np.array([len(normalize(a[k]['ground_truth'])) for k in keys])
            assert keys==keys0 and all(a[k]['ground_truth']==b[k]['ground_truth'] for k in keys)
            de=np.array([b[k]['edits']-a[k]['edits'] for k in keys]);dw=np.array([int(a[k]['correct'])-int(b[k]['correct']) for k in keys]);delta_e.append(de);delta_w.append(dw)
            counts={method:collections.Counter() for method in ['candidate','control']}
            for key in keys:
                for method,r in [('candidate',a[key]),('control',b[key])]:
                    g,p=normalize(r['ground_truth']),normalize(r['prediction'])
                    for op in Levenshtein.editops(g,p):
                        counts[method][op.tag]+=1
                        if op.tag=='replace':substitutions[(g[op.src_pos],p[op.dest_pos])]+=1 if method=='control' else -1
                if not (a[key]['correct'] and b[key]['correct']):
                    evidence.append(dict(comparison=candidate+'/'+control,candidate=candidate,control=control,seed=seed,sample_id=key,ground_truth=a[key]['ground_truth'],candidate_prediction=a[key]['prediction'],control_prediction=b[key]['prediction'],candidate_correct=a[key]['correct'],control_correct=b[key]['correct'],candidate_edits=a[key]['edits'],control_edits=b[key]['edits'],category='corrected' if a[key]['correct'] and not b[key]['correct'] else 'regressed' if b[key]['correct'] and not a[key]['correct'] else 'both_wrong'))
            perseed.append(dict(seed=seed,word_gain_pp=float(100*dw.mean()),cer_improvement_pp=float(100*de.sum()/lengths.sum()),new_correct=int((dw==1).sum()),lost_correct=int((dw==-1).sum()),net_correct=int(dw.sum()),edit_reduction=int(de.sum()),edit_type_reduction={k:counts['control'][k]-counts['candidate'][k] for k in ['replace','delete','insert']}))
        stats=intervals(np.asarray(delta_e),np.asarray(delta_w),lengths,resamples=5000,seed=20261108)
        comparisons.append(dict(candidate=candidate,control=control,key=candidate+'/'+control,n_seeds=len(seeds),seeds=seeds,per_seed=perseed,statistics=stats,top_confusion_improvements=[dict(truth=a,prediction=b,net_reduction=n) for (a,b),n in substitutions.most_common(12) if n>0]))
    if write_errors:
        with gzip.open(OUT/'error-cases.jsonl.gz','wt',encoding='utf-8') as f:
            for row in evidence:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    return comparisons

def decision_for(comparisons):
    by={r['key']:r for r in comparisons}
    def passed(key):
        c=by[key];s=c['statistics'];return c['n_seeds']==3 and s['cer_improvement_pp']>=.3 and s['cer_improved_seeds']==3 and s['word_improvement_pp']>=0
    course=passed('StageAux-S1/Domain-H');kd=passed('StageAux-S2/StageAux-S1')
    return dict(course_order_ablation_recommended=course,kd_retention_recommended=course and kd,course_reason='S1满足预先记录的开发筛选标准，可继续同组成随机顺序/顺序消融。' if course else 'S1未满足预先记录的开发筛选标准，暂不扩大课程顺序消融；不能断言所有课程无效。',kd_reason='S2相对S1满足相同筛选标准，可在后续保留KD。' if kd else 'S2相对S1未满足相同筛选标准，后续不把KD作为默认模块。',threshold='CER均值改善≥0.3pp、3/3种子CER同向、平均词准不下降；这是开发资源决策，不是显著性或因果证明。')

def main():
    guard()
    for code in ['StageAux-S1','StageAux-S2']:
        for seed in [42,43,44]:assert read(OUT/f'audit-{code}-seed{seed}.json')['status']=='passed'
    rows,cases=collect();assert len(rows)==30;summary=summarize(rows);comparisons=pairwise(cases);decision=decision_for(comparisons)
    result=dict(status='complete',summary=summary,rows=rows,comparisons=comparisons,decision=decision,scope='Fixed Last main; Best separate. Reused development837 images, three paired seeds. No test inference; exploratory bootstrap unadjusted for scene clusters/multiple comparisons.')
    save(OUT/'comparison.json',result)
    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    with (OUT/'paired-differences.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['candidate','control','seed','word_gain_pp','cer_improvement_pp','new_correct','lost_correct','edit_reduction'])
        for c in comparisons:
            for r in c['per_seed']:writer.writerow([c['candidate'],c['control'],r['seed'],r['word_gain_pp'],r['cer_improvement_pp'],r['new_correct'],r['lost_correct'],r['edit_reduction']])
    lines=['# Stage-wise 辅助迁移三种子总结','','本轮严格复用seed42，只补S1/S2各自seed43/44，共4次30轮3900步训练。训练源码、MR、模型、数据划分、原始权重未改变；所有正式历史记录保留。','', '## 固定Last主结果','', '|方法|种子|词准确率 % ± SD|CER % ± SD|','|---|---|---:|---:|']
    for r in summary['last']:lines.append(f"|{r['name']}|42/43/44|{r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}|{r['cer_mean']:.3f} ± {r['cer_std']:.3f}|")
    lines+=['','SD为三个种子的样本标准差，不能当作置信区间；三个种子共用同一837张开发图，不是2511张独立图。','', '## 同种子配对变化','', '|候选 / 对照|词准平均变化 pp|CER平均改善 pp|CER改善种子|探索性CER双向bootstrap95%区间|','|---|---:|---:|---:|---|']
    for c in comparisons:
        s=c['statistics'];ci=s['crossed_seed_image_ci95']['cer'];lines.append(f"|{NAMES[c['candidate']]} / {NAMES[c['control']]}|{s['word_improvement_pp']:+.3f}|{s['cer_improvement_pp']:+.3f}|{s['cer_improved_seeds']}/3|[{ci[0]:+.3f}, {ci[1]:+.3f}]|")
    for c in comparisons[:2]:
        lines+=['',f"### {NAMES[c['candidate']]} 对 {NAMES[c['control']]}",'','|种子|词准变化 pp|CER改善 pp|新增正确词|丢失正确词|编辑错误减少|','|---|---:|---:|---:|---:|---:|']
        for r in c['per_seed']:lines.append(f"|{r['seed']}|{r['word_gain_pp']:+.3f}|{r['cer_improvement_pp']:+.3f}|{r['new_correct']}|{r['lost_correct']}|{r['edit_reduction']}|")
    lines+=['','## 是否继续','',decision['course_reason'],decision['kd_reason'],decision['threshold'],'','## 审计和边界','','逐运行审计验证：配置仅seed/输出目录改变；源文件与seed42/原权重哈希不变；教师冻结；203个学生参数优化状态均3900步，梯度采样有限且非零、CTC/SGM/编码器更新；学习率逐采样点匹配官方调度；CTC有效时间步与不可行样本逐轮一致；训练/开发/测试ID及原始图像精确哈希隔离。已知CTC不可行样本保留zero_infinity与SGM监督，未事后改样本。','','Last/Best权重及对应预测、训练曲线均保存。Best仅按开发词准首次最大选择，未使用测试集选模。Best辅助指标在comparison.json和SwanLab单独显示，主结论只用Last。','','该开发集此前已反复用于方法探索，seed42先用于筛选，因此本报告是探索性复核。双向bootstrap同时重采样种子和同一图像ID，未校正场景聚类或多重比较，3个种子仍限制不确定性估计。即使课程有效，组成比例和阶段顺序尚未分离，顺序消融应匹配组成和计算量。S1/H均有双前向；E1单前向的预算差异不能算成独立课程贡献。','','错误样本、逐种子新增/丢失正确、插入/删除/替换变化和字符混淆已导出。编辑路径可能不唯一，错误类型分析不能解释为CTC隐状态对齐机制。']
    (OUT/'中文总结报告.md').write_text('\n'.join(lines)+'\n');guard();print('FINAL_DECISION',decision,flush=True)
if __name__=='__main__':main()
