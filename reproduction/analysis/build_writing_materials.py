"""Export existing results and source for writing; no inference or training."""
import ast
import collections
import csv
import hashlib
import inspect
import json
import re
import shutil
import statistics
import subprocess
import zipfile
from pathlib import Path

from reproduction.analysis.causal_audit import pairs
from reproduction.analysis.blank_audit.core import score,metrics
from reproduction.textzoom.aligned.components import official_components

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/'reproduction/results/writing-materials-20261114'
OUT=DEST/'anonymous-materials'
OLD=ROOT/'reproduction/results/paper-evidence-20261114'
CAUSAL=ROOT/'reproduction/results/causal-audit-20261114'


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(name,data):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n' if not isinstance(data,str) else data)
def csvout(name,rows):
    if not rows:return
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def anonymize(text):
    text=re.sub(r'/home/gyf/\.codex/[^\s`"<>）)]+','<PRIVATE_SESSION_RECORD>',text)
    text=text.replace('/home/gyf/svtrv2-distillation','<PROJECT_ROOT>').replace('/home/gyf','<USER_HOME>').replace('/workspace','<PROJECT_ROOT>')
    text=re.sub(r'(?<![\w])(?:10\.\d+\.\d+\.\d+|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+|192\.168\.\d+\.\d+)(?::\d+)?','<PRIVATE_HOST>',text)
    text=re.sub(r'GPU-[0-9a-fA-F-]{20,}','<GPU_ID>',text)
    text=text.replace('tonygyf','<AUTHOR>').replace('C:\\Users\\15634','<USER_HOME>')
    text=re.sub(r'(?<!\w)gyf(?!\w)','<USER>',text)
    return text


def method(run):
    code,family=run['code'],run['family'];name=run['path'].name
    known={'Aligned-E1':'E1-default','Domain-L':'DualLR-default','DPDefault-E1':'E1-default',
        'DPDefault-DualLR':'DualLR-default','DPZero-E1':'E1-dp0','DPZero-DualLR':'DualLR-dp0',
        'Domain-H':'H','Domain-HK':'HK','StageAux-S1':'S1','StageAux-S2':'S2',
        'Order-Reverse':'Reverse','Order-Mixed':'RandomMix','Order-MR':'FixedMR','End-HMH':'HMH',
        'Aligned-E3B':'E3B-Tiny-aligned','Aligned-E3B-BaseT':'E3B-Base-aligned'}
    if code in known:return known[code]
    if name=='E2-adaptedKD':return 'E2-adapted-teacher-legacy'
    if family in ['textzoom','textzoom-followup','textzoom-fd-five','textzoom-e3','textzoom-e3-repeat']:
        for prefix,label in [('E1','E1-legacy'),('E2','E2-legacy'),('E3-A','E3A-legacy'),('E3-B','E3B-legacy'),('E5-FD','E5-FD-legacy')]:
            if name.startswith(prefix):return label
    return code


def collect_test_reports():
    found=collections.defaultdict(list)
    for p in (ROOT/'reproduction/results/textzoom').rglob('*.json'):
        if p.stat().st_size>2_000_000:continue
        try:d=read(p)
        except (ValueError,UnicodeError):continue
        if not isinstance(d,dict) or not isinstance(d.get('checkpoint'),str) or not d.get('predictions_glob'):continue
        checkpoint=Path(d['checkpoint'].replace('/workspace',str(ROOT)))
        if checkpoint.name!='last.pth':continue
        files=list(p.parent.glob(d['predictions_glob']))
        if files:found[checkpoint.parent].append(files)
    old=read(ROOT/'reproduction/results/blank-audit-20261113/protocol.json')
    for r in old['task_a']:
        p=ROOT/'reproduction/results/blank-audit-20261113/test'/f"{r['code']}-seed{r['seed']}-predictions.jsonl"
        if p.exists():found[(ROOT/r['checkpoint']).parent].insert(0,[p])
    return found


def test_cases(files):
    rows={}
    for f in files:
        if '-hr-' in f.name:continue
        for line in f.read_text().splitlines():
            r=json.loads(line)
            if r.get('view',r.get('condition','lr'))!='lr' or not r['sample_id'].startswith('test/'):continue
            value=score(r['sample_id'],r['ground_truth'],r['prediction'])
            if value['sample_id'] in rows:assert rows[value['sample_id']]==value
            rows[value['sample_id']]=value
    return rows if len(rows)==4373 else None


def export_data():
    pairs.configure();index={r['folder']:r for r in read(OLD/'runs.json') if not r['diagnostic']}
    test=collect_test_reports();result=[];coverage=[];private=[];sources={}
    def source_id(paths):
        values=[]
        for p in sorted(set(paths)):
            key=str(p.relative_to(ROOT));identifier=sources.setdefault(key,f'S{len(sources)+1:04d}')
            values.append(identifier)
        return '|'.join(values)
    for number,run in enumerate(sorted(pairs.REG,key=lambda x:str(x['path'])),1):
        folder=str(run['path'].relative_to(ROOT));meta=index[folder];rid=f'R{number:04d}'
        name=method(run);cfg=run['cfg'];eligible=bool(meta['source_map'] and meta['source_compatible_commit_count'] and meta['protocol']=='official-components')
        teacher='Base' if ('Base' in run['code'] or cfg.get('teacher_size')=='base') else 'Tiny/see config' if cfg.get('kd') or 'E3B' in run['code'] or cfg.get('teacher') else 'none/see config'
        dev=pairs.cases(run['path']);devpaths=[]
        if dev is not None:
            direct=run['path']/'last-dev-predictions.jsonl'
            devpaths=[direct] if direct.exists() else pairs.REPORTS[run['path']][0]
        trows=None;tpaths=[]
        for files in test.get(run['path'],[]):
            value=test_cases(files)
            if value is not None:trows=value;tpaths=files;break
        write(f'configs/{rid}.json',anonymize(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n'))
        private.append(dict(run_id=rid,folder=folder,method=name,seed=run['seed']))
        for dataset,cases,paths in [('Dev837',dev,devpaths),('Test4373',trows,tpaths)]:
            sid=source_id(paths) if cases else ''
            coverage.append(dict(run_id=rid,method=name,original_method=run['code'],protocol=meta['protocol'],seed=run['seed'],dataset=dataset,
                available=cases is not None,main_eligible=eligible,source_hash_recorded=meta['source_map'],
                missing_reason='' if cases else 'No complete matching fixed-Last LR prediction set found; no score imputed',source_ids=sid))
            if cases is None:continue
            segments={'overall':list(cases.values())}
            if dataset=='Test4373':
                segments.update({level:[r for k,r in cases.items() if k.startswith('test/'+level+'/')] for level in ['easy','medium','hard']})
                assert [len(segments[s]) for s in ['easy','medium','hard']]==[1619,1411,1343]
            for subset,rows in segments.items():
                m=metrics(rows)
                result.append(dict(run_id=rid,method=name,original_method=run['code'],protocol=meta['protocol'],seed=run['seed'],teacher=teacher,
                    checkpoint='Last',epoch=run['done'].get('epochs'),steps=run['done'].get('global_step'),dataset=dataset,view='lr',subset=subset,
                    samples=m['samples'],correct=m['correct'],accuracy_percent=m['accuracy'],cer_percent=m['cer'],
                    substitutions=m['substitutions'],deletions=m['deletions'],insertions=m['insertions'],edits=m['edits'],
                    gt_characters=m['characters'],predicted_characters=m['predicted_characters'],source_hash_recorded=meta['source_map'],
                    main_eligible=eligible,source_ids=sid,score_exposed=True))
    csvout('data/metrics_all_available.csv',result)
    csvout('data/metrics_main_eligible.csv',[r for r in result if r['main_eligible']])
    csvout('data/coverage_and_missing.csv',coverage)
    grouped=collections.defaultdict(list)
    for r in result:grouped[(r['protocol'],r['method'],r['dataset'],r['subset'])].append(r)
    summary=[]
    for key,rows in sorted(grouped.items()):
        assert len({r['seed'] for r in rows})==len(rows),'Avoid duplicate seed aliases'
        summary.append(dict(zip(['protocol','method','dataset','subset'],key))|dict(n_seeds=len(rows),seeds='|'.join(str(r['seed']) for r in rows),
            **{k+'_'+label:func([r[k] for r in rows]) if len(rows)>1 or label=='mean' else ''
               for k in ['accuracy_percent','cer_percent','substitutions','deletions','insertions']
               for label,func in [('mean',statistics.mean),('std',statistics.stdev)]}))
    csvout('data/metrics_summary.csv',summary)
    # Keep the five-seed factorial apart from three-seed method comparisons.
    main_groups=collections.defaultdict(list)
    for r in result:
        if r['main_eligible'] and r['seed'] in [42,43,44]:
            main_groups[r['method'],r['dataset'],r['subset']].append(r)
    csvout('data/main_common_seeds_42_43_44.csv',[r for rr in main_groups.values()
        if {r['seed'] for r in rr}=={42,43,44} for r in rr])
    csvout('data/dp_factorial_five_seeds.csv',[r for r in result if r['main_eligible'] and
        r['method'] in ['E1-default','DualLR-default','E1-dp0','DualLR-dp0']])
    for rel in ['paired-differences.csv','key-paired-results.csv','gradient-summary.csv','ctc-collapse-group-summary.csv']:
        write('data/'+rel,anonymize((CAUSAL/rel).read_text()))
    write('data/paired-intervals.json',anonymize(json.dumps(read(CAUSAL/'paired-database.json')['groups'],ensure_ascii=False,indent=2)+'\n'))
    csvout('data/source_index.csv',[dict(source_id=sid,relative_path=key,sha256=sha(ROOT/key)) for key,sid in sources.items()])
    (DEST/'internal-provenance.json').write_text(json.dumps(dict(runs=private,sources=sources),ensure_ascii=False,indent=2)+'\n')
    return result,coverage,summary


def export_reports_and_code():
    reports={
      '01_论文证据地图.md':OLD/'论文证据地图.md',
      '02_公式与协议说明.md':ROOT/'reproduction/docs/paper-evidence-methods-20261114.md',
      '03_中文综合因果审计报告.md':CAUSAL/'中文综合审计报告.md',
      '04_Blank综合总结.md':ROOT/'reproduction/results/blank-audit-20261113/中文综合总结.md',
      '05_文献方法对照.md':CAUSAL/'literature/文献方法对照.md'}
    for name,path in reports.items():write('reports/'+name,anonymize(path.read_text()))
    files=['reproduction/textzoom/train.py','reproduction/textzoom/reliability.py','reproduction/textzoom/dlrg.py',
      'reproduction/textzoom/train_dlrg.py','reproduction/textzoom/drop_path/consistency_loss.py',
      'reproduction/textzoom/drop_path/consistency_train.py','reproduction/textzoom/length_intervention/loss.py',
      'reproduction/textzoom/moment_kd/loss.py','reproduction/textzoom/conditional_kd/loss.py',
      'reproduction/textzoom/aligned/components.py','reproduction/textzoom/domain_transfer/train.py',
      'reproduction/textzoom/aligned/train.py','reproduction/textzoom/data.py','reproduction/textzoom/evaluate.py',
      'openrec/optimizer/__init__.py','openrec/optimizer/lr.py','openrec/preprocess/parseq_aug.py',
      'openrec/preprocess/auto_augment.py','openrec/preprocess/rec_aug.py','tools/data/ratio_dataset_tvresize.py',
      'openrec/losses/__init__.py','openrec/losses/ctc_loss.py','openrec/losses/smtr_loss.py']
    snapshots=[]
    for rel in files:
        path=ROOT/rel;assert path.exists(),rel
        write('code/'+rel,path.read_text());snapshots.append(dict(source_file=rel,sha256=sha(path),scope='Current exact source snapshot; historical variants require matching recorded source hashes'))
    csvout('code/source_snapshot_sha256.csv',snapshots)
    write('code/LICENSE',(ROOT/'LICENSE').read_text())
    snippets=[]
    wanted={'reproduction/textzoom/train.py':['ctc','sequence_kd'],
      'reproduction/textzoom/reliability.py':['sequence_confidence','weighted_mean','reliability'],
      'reproduction/textzoom/dlrg.py':['occurrence_distributions','character_loss'],
      'reproduction/textzoom/drop_path/consistency_loss.py':['symmetric_kl']}
    for rel,names in wanted.items():
        text=(ROOT/rel).read_text();lines=text.splitlines()
        for node in ast.parse(text).body:
            if isinstance(node,ast.FunctionDef) and node.name in names:
                begin=min([node.lineno]+[d.lineno for d in node.decorator_list]);snippet='\n'.join(lines[begin-1:node.end_lineno])
                snippets.extend([f'## {rel} · {node.name}（原文件第{begin}行）','', '```python',snippet,'```',''])
    write('code/精确损失代码摘录.md','# 精确损失代码摘录\n\n原样摘录；DLRG的forward-backward等依赖在完整源文件中。不要把采样转写长度分母改写为greedy长度。\n\n'+'\n'.join(snippets))
    write('protocol/tiny_official_config.yml',(ROOT/'weights/tiny/config.yml').read_text())
    for p in (OLD/'figures').glob('*'):
        if p.suffix in ['.pdf','.png']:
            target=OUT/'figs'/p.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    record=read(CAUSAL/'literature/method-audit.json')['rows']
    csvout('bibliography/records_48.csv',[{k:r.get(k,'') for k in ['key','title','year','venue','DOI','url','code','classification','metadata_status']} for r in record])
    write('bibliography/README.md','48项是审计清单，不是48项已全部完成书目核实的BibTeX。无DOI/正式链接、年份/venue待核实或缺全文的记录必须保留TODO，不自动写入refs.bib。\n')


def export_runtime():
    model,_,decoder,cfg=official_components()
    import torch
    from openrec.preprocess import parseq_aug
    layers=[dict(name=name,type=type(m).__name__,probability=float(getattr(m,'drop_prob',0.)))
        for name,m in model.named_modules() if hasattr(m,'drop_prob') or name.endswith('.drop_path')]
    bn=[dict(name=name,type=type(m).__name__,features=m.num_features,eps=m.eps,momentum=m.momentum,track_running_stats=m.track_running_stats)
        for name,m in model.named_modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
    dropout=[dict(name=name,type=type(m).__name__,p=m.p) for name,m in model.named_modules() if isinstance(m,torch.nn.Dropout)]
    no_decay=model.no_weight_decay() if hasattr(model,'no_weight_decay') else ()
    groups=[dict(name=name,shape=str(list(p.shape)),weight_decay=0. if p.ndim<=1 or name.endswith('.bias') or any(nd in name for nd in no_decay) else .05)
        for name,p in model.named_parameters() if p.requires_grad]
    csvout('protocol/drop_path_per_module.csv',layers);csvout('protocol/batchnorm_modules.csv',bn)
    csvout('protocol/optimizer_parameter_groups.csv',groups)
    adam_defaults=inspect.signature(torch.optim.AdamW).parameters
    cycle_defaults=inspect.signature(torch.optim.lr_scheduler.OneCycleLR).parameters
    write('protocol/runtime_metadata.json',dict(device='CPU model construction only; no forward, no optimizer, no GPU',torch_version=torch.__version__,
        batch=128,epochs=30,steps=3900,logical_batches_per_epoch=130,train_samples=16522,dev_samples=837,
        optimizer=dict(name='AdamW',peak_lr=.00065*128/1024,weight_decay=.05,betas=list(adam_defaults['betas'].default),eps=adam_defaults['eps'].default,
            betas_eps_source='PyTorch AdamW defaults: not overridden in archived config'),
        scheduler=dict(name='OneCycleLR',pct_start=1.5/30,warmup_epochs=1.5,cycle_momentum=False,
            anneal_strategy=cycle_defaults['anneal_strategy'].default,div_factor=cycle_defaults['div_factor'].default,
            final_div_factor=cycle_defaults['final_div_factor'].default,source='Inspected installed PyTorch defaults, official wrapper'),
        augmentation=dict(name='PARSeqAugPIL',magnitude=5,num_layers=3,operators=list(parseq_aug._RAND_TRANSFORMS),
            selection='Uniform operator weights; three distinct operators; specific realization deterministic per epoch/seed/image',
            paired_policy='Main LR augmented; HR not given identical augmentation. Rejected official resize uses original LR fallback rather than resampling membership.'),
        msr=dict(ratio='clip(round(native_LR_W/native_LR_H),1,12)',shape_order='H,W',
            buckets=[[64,64],[48,96],[40,112]],dynamic='H32,W32*integer_ratio for ratio>=4',padding=False,
            source='Exact code in official paired adapter and upstream resizer; approximate aspect preservation, not generic letterboxing'),
        sgm=cfg['Architecture']['Decoder']['gtc_decoder'],supervision=cfg['Loss'],drop_path=layers,
        drop_path_zero_override='DPZero sets every instantiated DropPath.drop_prob to0; Identity layers remain0',batchnorm=bn,dropout=dropout,
        precision=dict(train='BF16 autocast',ctc='FP32 log_softmax/CTC',evaluation='FP32',clip_global_norm=5),
        vocabulary=dict(classes=len(decoder.character),blank=0),
        caution='Official components with TextZoom paired/batching adapter, not original pretraining reproduction; numerical determinism not guaranteed.'))


def export_protocols_and_decisions():
    names=['base-curriculum/protocol.json','drop-path-factorial/protocol.json','drop-path-factorial/consistency-protocol.json',
      'length-intervention/protocol.json','moment-kd/protocol.json','conditional-kd/protocol.json',
      'staged-aux-repeat/protocol.json','order-repeat/protocol.json','e3-repeat/locked-repeat-protocol.json',
      'fd-five/locked-protocol.json','tag/locked-protocol.json','dlrg/locked-protocol.json']
    rules=[]
    for rel in names:
        p=ROOT/'reproduction/results/textzoom'/rel;d=read(p)
        write('protocol/archived/'+rel.replace('/','__'),anonymize(json.dumps(d,ensure_ascii=False,indent=2)+'\n'))
        keys=[k for k in d if any(x in k for x in ['pass','criterion','decision','success','primary','continu','stop','expansion'])]
        rules.append(dict(protocol=rel,recorded_rules=json.dumps({k:d[k] for k in keys},ensure_ascii=False),
            temporal_status='Archived rule; chronology/source status must be cited specifically, not asserted uniformly for all historical candidates',sha256=sha(p)))
    csvout('data/archived_decision_rules.csv',rules)
    db=read(CAUSAL/'paired-database.json')['groups'];decisions=[]
    settings=[('KD-Reverse-Base','Order-Reverse',.3,2,3),('KD-Reverse-Tiny','Order-Reverse',.3,2,3),
      ('KD-HMH-Base','End-HMH',.3,2,3),('KD-S1-Base','StageAux-S1',.3,2,3),
      ('Consistency-DualLR','Domain-L',.15,2,3),('StageAux-S1','Domain-H',.3,3,3),('StageAux-S2','StageAux-S1',.3,3,3),
      ('Moment-Reverse-Base','KD-Reverse-Base',.3,2,3)]
    for candidate,control,threshold,count,seeds in settings:
        match=[g for g in db if g['candidate']==candidate and g['control']==control and len(g['seeds'])==seeds]
        assert len(match)==1,(candidate,control)
        s=match[0]['statistics'];passed=s['cer_improvement_pp']>=threshold and s['cer_improved_seeds']>=count and s['word_improvement_pp']>=0
        decisions.append(dict(candidate=candidate,control=control,seeds=str(match[0]['seeds']),cer_improvement_pp=s['cer_improvement_pp'],
            word_improvement_pp=s['word_improvement_pp'],cer_improved_seeds=s['cer_improved_seeds'],
            rule=f'mean CER improvement >= {threshold}pp; at least {count}/{seeds} CER directions; mean word accuracy nondeclining',
            outcome='met point-estimate continuation rule; not statistical proof' if passed else 'not met',scope='Existing fixed-Last Dev; exploratory; criteria differ across rounds'))
    csvout('data/decision_outcomes.csv',decisions)
    # A mechanism screening gate is not the same as a performance-success gate.
    default=next(g['statistics'] for g in db if g['candidate']=='registered Default Dual/E1 five-seed')
    zero=next(g['statistics'] for g in db if g['candidate']=='DPZero-DualLR' and g['control']=='DPZero-E1')
    gate=(default['word_improvement_pp']>=.3 or default['cer_improvement_pp']>=.15) and abs(zero['word_improvement_pp'])<=.15
    decisions.append(dict(candidate='DropPath2x2-Dev-mechanism-gate',control='registered factorial',seeds='[42,43,44,123,2024]',
        cer_improvement_pp=default['cer_improvement_pp'],word_improvement_pp=default['word_improvement_pp'],
        cer_improved_seeds=default['cer_improved_seeds'],rule='Default word gain>=0.3pp OR CER improvement>=0.15pp; dp0 absolute word gap<=0.15pp',
        outcome='met point-estimate screen; mechanism not established' if gate else 'not met',scope='Mechanism screen, not a dual-metric method-success rule; Test review separately not passed'))
    csvout('data/decision_outcomes.csv',decisions)
    by_candidate={r['candidate']:r for r in decisions}
    aliases={'S1':'StageAux-S1','S2':'StageAux-S2'}
    main_rows=list(csv.DictReader((OUT/'data/metrics_summary.csv').open()))
    catalog=[]
    for r in main_rows:
        if r['dataset']!='Dev837' or r['subset']!='overall':continue
        result=by_candidate.get(aliases.get(r['method'],r['method']))
        catalog.append(dict(method=r['method'],protocol=r['protocol'],seeds=r['seeds'],
            recorded_binary_rule=result['rule'] if result else 'No uniformly applicable binary pass threshold established here; see archived protocol and TODO',
            outcome=result['outcome'] if result else 'Reference or exploratory result; do not retroactively label as having failed a common preregistered rule',
            rules_index='archived_decision_rules.csv',outcomes_index='decision_outcomes.csv'))
    csvout('data/method_decision_catalog.csv',catalog)
    write('protocol/解释与未决事项.md','''# 写作解释与未决事项

1. 53次无运行时源码哈希的正式运行全部保留，在本包主表资格列为False；只能进入披露明确的历史附录。另有25次带哈希的旧协议运行也不与P1主表混排。
2. 不将“恢复MSR后变化”写成MSR独立因果效应：SGM、监督损失、优化器/调度也有变化。
3. Dev/Test排名反转是数据集间性能差异，不能单独定量证明选择过拟合；多重搜索/暴露记录单独披露。
4. 不是所有历史方法都有同一个双指标预设门槛。archived_decision_rules保留实际记录，decision_outcomes只评估有清楚对应规则的比较；其他保留TODO。DropPath机制的点估计门槛与性能方法门槛不同，不能混为“全部失败”。
5. 本轮不补推理课程Test。coverage_and_missing明确哪些Last已有完整Test及哪些缺失；禁止把缺失填0、拿Dev代Test或拿Best代Last。
6. 匿名代码仅本地准备，未建立或公开远程仓库；本包是写作材料，不是完整可执行匿名开源发布。权重和数据未打包，原命令/执行commit未保存的不得补造。
7. 主表资格不等于盲测资格。全部既有Dev/Test/ESTR分数均按已暴露处理；归一化ASCII字母数字评分的总字符数与原始字符串不同。
8. 双盲副本去掉主机路径、内网IP、用户名及GPU标识；原始记录不修改。公开前仍需人工匿名审查，包括链接和元数据。
9. S1对H通过了当时的开发集继续消融门槛；DropPath通过点估计机制筛选门槛。两者不等于统计/泛化确认，但也不能改写成“所有变体均未通过各自标准”。
10. 长度矩源码已考虑连续重复压缩；不是简单求和nonblank概率。其期望不等于贪心转写长度，失败原因不能写成“实现忘了CTC折叠”。采样KD分母也必须与教师greedy置信度分母分开。
''')
    write('protocol/consistency_calibration.json',anonymize((ROOT/'reproduction/results/textzoom/drop-path-factorial/consistency-calibration.json').read_text()))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows,coverage,summaries=export_data();export_reports_and_code();export_runtime();export_protocols_and_decisions()
    write('protocol/ICDAR2027官方核对.json',dict(checked='2026-11-14',abstract='2027-02-26 23:59 AoE',full_paper='2027-03-05 23:59 AoE',
        format='Springer LNCS',page_limit='17 including figures and references',review='double blind',
        dates_source='https://icdar2027.org/important-dates',requirements_source='https://icdar2027.org/call-for-papers',
        limits='Website snapshot facts; recheck before submission. Prior flyers/aggregators show conflicting older dates.'))
    write('README.md','''# 论文写作材料包（现存结果，无新增实验）

优先读取：

1. `data/metrics_all_available.csv`：逐方法、逐种子、分协议、固定Last的Dev/Test词准、CER、S/D/I。`metrics_main_eligible.csv`只含有源码证据的官方组件协议；`coverage_and_missing.csv`标记缺测。`metrics_summary.csv`给均值与样本标准差，不混合协议。
2. `reports/`：所需五份报告全文，只有身份标识被替换；不要把阶段性分析写成最终因果机制。
3. `code/精确损失代码摘录.md`及`code/reproduction/...`：K4、教师置信度、DLRG、一致性及相关损失完整源文件；摘录保持原式。

附带：`protocol/`真实Tiny组件配置、逐层DropPath、BN与AdamW分组，归档决策规则；`figs/`四张证据图的PDF/PNG；`bibliography/records_48.csv`待核实的文献清单；`data/paired-intervals.json`与逐种子配对差值。

指标百分数均0–100，变化单位pp；CER=总(S+D+I)/总GT字符数。样本标准差ddof=1；单种子SD留空。Test overall为4373，easy/medium/hard为1619/1411/1343；Dev为837。缺测只写在coverage，不冒充零分。

同一个Last检查点被不同队列复用时合并其别名，如Aligned-E1与DPDefault-E1、Domain-L与DPDefault-DualLR；原始方法名和run_id仍保留，不能把复用当独立重复。只含LR评估，不混入HR教师分数。

这是匿名写作准备副本，尚未公开仓库、未新增测试、未编译论文。内部来源索引保留在包外，不修改历史实验。53次缺源码哈希运行不进入主表但未删除；所有执行Git commit未记录的问题仍披露。
''')
    # Standard-library table exporter: no hand-typed numbers or new dependencies.
    write('tables_from_csv.py','''import csv,collections,statistics
from pathlib import Path
def cell(rs,key):
 x=[float(r[key]) for r in rs]
 return f'{statistics.mean(x):.3f}' + (f' ± {statistics.stdev(x):.3f}' if len(x)>1 else ' (single seed)')
out=[]
for title,name in [('Common seeds 42/43/44','main_common_seeds_42_43_44.csv'),('Five-seed DropPath factorial','dp_factorial_five_seeds.csv')]:
 rows=list(csv.DictReader((Path('data')/name).open()));groups=collections.defaultdict(list)
 for r in rows:
  if r['subset']=='overall':groups[(r['method'],r['dataset'])].append(r)
 out += ['## '+title,'','| Method | Dataset | Seeds | Word Acc (%) | CER (%) |','|---|---|---|---|---|']
 for (method,dataset),rs in sorted(groups.items()):
  out.append(f"| {method} | {dataset} | {','.join(r['seed'] for r in rs)} | {cell(rs,'accuracy_percent')} | {cell(rs,'cer_percent')} |")
 out.append('')
Path('tables_generated.md').write_text('\\n'.join(out)+'\\n')
''')
    # Assertions are the exporter check; these do not evaluate models.
    assert len(coverage)==344
    assert sum(r['main_eligible'] for r in coverage if r['dataset']=='Dev837')==94
    assert sum(not r['source_hash_recorded'] for r in coverage if r['dataset']=='Dev837')==53
    assert len({(r['run_id'],r['dataset'],r['subset']) for r in rows})==len(rows)
    for r in rows:
        assert r['edits']==r['substitutions']+r['deletions']+r['insertions']
        assert abs(r['accuracy_percent']-100*r['correct']/r['samples'])<1e-9
    lookup={(r['method'],r['seed'],r['dataset'],r['subset']):r for r in rows if r['protocol']=='official-components'}
    renamed={'Aligned-E1':'E1-default','Domain-L':'DualLR-default','Domain-H':'H','StageAux-S1':'S1',
        'StageAux-S2':'S2','Order-Reverse':'Reverse','Order-Mixed':'RandomMix','End-HMH':'HMH',
        'DPDefault-E1':'E1-default','DPDefault-DualLR':'DualLR-default','DPZero-E1':'E1-dp0','DPZero-DualLR':'DualLR-dp0'}
    audited=0
    for filename,dataset in [('paper-main-dev-per-seed.csv','Dev837'),('paper-test-metrics.csv','Test4373')]:
        for old in csv.DictReader((OLD/filename).open()):
            key=(renamed.get(old['code'],old['code']),int(old['seed']),dataset,old.get('difficulty','overall'))
            new=lookup[key]
            assert abs(new['accuracy_percent']-float(old['accuracy']))<1e-9
            assert abs(new['cer_percent']-float(old['cer']))<1e-9
            assert all(new[k]==int(old[k]) for k in ['substitutions','deletions','insertions'])
            audited+=1
    denied=['/home/gyf','100.88.81.10','tonygyf','C:\\Users\\15634','GPU-b7840eb5']
    for p in OUT.rglob('*'):
        if p.is_file() and p.suffix not in ['.png','.pdf']:
            text=p.read_text()
            assert not any(s in text for s in denied),p
    subprocess.run(['python','tables_from_csv.py'],cwd=OUT,check=True)
    manifest={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='MANIFEST.json'}
    write('MANIFEST.json',dict(files=manifest,generator_sha256=sha(__file__),metrics_rows=len(rows),coverage_rows=len(coverage),
        matches_existing_audit_table_rows=audited,
        available_dev_runs=sum(r['available'] for r in coverage if r['dataset']=='Dev837'),
        available_test_runs=sum(r['available'] for r in coverage if r['dataset']=='Test4373'),
        no_training=True,no_new_inference=True,private_index_excluded=True,anonymization='automated local identifiers check; human pre-submission review still needed'))
    archive=DEST/'writing-materials-anonymous.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,'writing-materials/'+str(p.relative_to(OUT)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps(read(OUT/'MANIFEST.json')|{'files':len(manifest),'archive_bytes':archive.stat().st_size},ensure_ascii=False))


if __name__=='__main__':main()
