"""A fixed research question, explicit controls, and seed summaries (no test selection)."""
import statistics
from pathlib import Path

DATASETS=['TextZoom/全部（按图加权）','TextZoom/easy','TextZoom/medium','TextZoom/hard','Common（6集均值）','Union14M（7集均值）','OST（2集均值）']
LABELS={'E0':'E0 原始 SVTRv2 Tiny','E1':'E1 LR 全参数微调','E2':'E2 HR→LR 序列 KD','E3':'E3 可靠性加权 KD','E6':'E6 完整方法','Base':'E0-Base 官方参考','Teacher':'HR 微调教师（分析）','AdaptKD':'HR 微调教师 KD（分析）','E3-correct':'E3 正确性门控','E3-confidence':'E3 置信度加权','E4':'E4 图像质量感知','E5':'E5 CTC 对齐感知'}

def family(row):
    explicit=row.get('research_family')
    if explicit in LABELS:return explicit
    name=Path(row.get('source_original',row['source'])).name
    if name=='E0-official-tiny.json' or name.startswith('tiny-official-'):return 'E0'
    if name=='reference-official-base.json' or name.startswith('base-official-'):return 'Base'
    if name.startswith(('E1-lrft-','E1-seed')):return 'E1'
    if name.startswith(('E2-rawKD-','E2-seed')):return 'E2'
    if name.startswith('T-hrft-'):return 'Teacher'
    if name.startswith('E2-adaptedKD-'):return 'AdaptKD'
    return None

def summarize(code,rows):
    if not rows:return {'family':code,'label':LABELS[code],'status':'待验证','n_seeds':0,'accuracy':None,'cer':None,'sources':[]}
    seeds=[r.get('seed',r.get('training',{}).get('seed')) for r in rows]
    # Distinct runs are summarized; Best/Last and protocols are filtered by the caller.
    assert len(seeds)==len(set(seeds)),f'Duplicate seed in {code}'
    result={'family':code,'label':LABELS[code],'status':'已完成','n_seeds':len(rows),'seeds':seeds,'checkpoint_kind':rows[0]['checkpoint_kind'],'samples_per_run':rows[0]['samples'],'sources':[{'seed':seed,'source':r.get('source_original',r['source']),'checkpoint':r['checkpoint'],'accuracy':r['accuracy'],'cer':r.get('cer')} for r,seed in zip(rows,seeds)]}
    for key in ['accuracy','cer']:
        values=[r[key] for r in rows if isinstance(r.get(key),(int,float))]
        result[key]=statistics.mean(values) if values else None
        result[key+'_std']=statistics.stdev(values) if len(values)>1 else None
    return result

def study_data(catalog,dataset):
    if dataset not in DATASETS:return {'error':'未知数据集','datasets':DATASETS}
    textzoom=dataset.startswith('TextZoom/')
    condition='lr' if textzoom else 'clean'
    protocol=('RGB bicubic 32x128 [-1,1]' if textzoom else 'official MSR test resize')+'; norm=lower_alnum'
    rows=[r for r in catalog['rows'] if r['project']=='svtrv2-distillation' and r['dataset']==dataset and r['protocol']==protocol]
    def choose(code,view=condition):
        expected='best' if code in {'E0','Base'} or (code=='Teacher' and textzoom) else 'last'
        return [r for r in rows if family(r)==code and r['condition']==view and r['checkpoint_kind']==expected]
    main=[summarize(code,choose(code)) for code in ['E0','E1','E2','E3','E6']]
    refs=[summarize('Base',choose('Base'))]
    for view in (['hr','lr'] if textzoom else ['clean']):
        item=summarize('Teacher',choose('Teacher',view));item['input']=view;item['label']+=' · HR训练→'+view.upper()+'测试';refs.append(item)
    refs.append(summarize('AdaptKD',choose('AdaptKD')))
    return {'title':'跨分辨率质量感知知识蒸馏','project':'svtrv2-distillation','dataset':dataset,'datasets':DATASETS,'condition':condition,'protocol':protocol,'generated_at':catalog['generated_at'],'main':main,'references':refs,'ablations':[summarize(code,choose(code)) for code in ['E3-correct','E3-confidence','E4','E5']], 'selection':'Last 固定30轮；E0/官方Base使用发布权重；Best仅在Proof查看，不按测试择优。','statistics':'均值 ± 种子样本标准差；同一批测试图重复评估，不是扩大测试样本数。','generalization_status':'现有 Common / Union14M / OST 为标准STR保留测试，尚不认定为已排除预训练来源重叠的独立泛化。','experiment_status':'E3-A/B 冻结规则做三种子开发复核；未启动测试、联合方法或 E4/E5/E6。'}
