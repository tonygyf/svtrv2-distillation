"""Audit and report the finite Dev837 exploration; no model inference or test selection."""
import collections,csv,json,math,statistics
import numpy as np
import torch
from scipy.stats import binomtest
from reproduction.textzoom import comprehensive_audit as audit
from reproduction.textzoom.explore70.run import ROOT,OUT,JOBS,folder,guard,progress
from reproduction.textzoom.explore70.quality import assign_quality
from reproduction.textzoom.endpoint_suite import folder_for
from reproduction.textzoom.aligned.components import official_components,optimizer_for
from reproduction.textzoom.e3_pilot import read,save,sha
from reproduction.textzoom.paired_comparison import intervals

CODES=['Aligned-E1','Domain-L','StageAux-S1','Order-Reverse','Order-Mixed','End-HMH','AQ-Rank','AQ-Shuffle']
NAMES={'Aligned-E1':'E1单LR','Domain-L':'双LR','StageAux-S1':'S1正向','Order-Reverse':'反向','Order-Mixed':'随机混合','End-HMH':'HMH','AQ-Rank':'训练难度自适应','AQ-Shuffle':'等曝光打乱'}
PAIRS=[('End-HMH',c) for c in ['StageAux-S1','Domain-L','Order-Reverse']]+[('AQ-Rank',c) for c in ['AQ-Shuffle','Domain-L','Order-Mixed','End-HMH','Aligned-E1']]

def events(path):return [json.loads(s) for s in (path/'events.jsonl').read_text().splitlines()]
def export(name,rows):
    with (OUT/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)

def audit_new(code,seed,model,cfg,lrs):
    path=folder(code,seed);config=audit.read(path/'config.json');done=audit.read(path/'completed.json');audit.record(path/'events.jsonl');rows=events(path)
    val=[r for r in rows if r['event']=='validation'];ep=[r for r in rows if r['event']=='transfer_epoch'];train=[r for r in rows if r['event']=='train']
    reference=folder_for('StageAux-S1',seed);ref=read(reference/'config.json');old=events(reference);oe=[r for r in old if r['event']=='transfer_epoch']
    assert done['epochs']==30 and done['global_step']==3900 and done['exposures']==495660 and done['supervised_views']==991320 and not done['smoke']
    assert done['inference_parameters']==5128255 and done['student_updated'] and done['teacher_unchanged'] is None
    assert len(ep)==len(val)==30 and len(train)==390 and [r['step'] for r in train]==list(range(10,3901,10))
    for key in ['student_initial_sha256','batch_size','train_samples','dev_samples','official_loss','official_optimizer','official_scheduler','effective_peak_lr','data_audit_sha256']:
        assert config[key]==ref[key],key
    assert config['official_loss']==cfg['Loss']
    for p,h in config['source_sha256'].items():assert audit.record(ROOT/p)==h,p
    assert [(r['sample_order_sha256'],r['augmented_input_sha256']) for r in ep]==[(r['sample_order_sha256'],r['augmented_input_sha256']) for r in oe]
    assert all(math.isfinite(r['grad_norm']) and r['grad_norm']>0 and abs(r['lr']-lrs[r['step']])<1e-14 and r['kd_loss']==r['kd_coefficient']==0 for r in train)
    bad=set(read(ROOT/'reproduction/results/textzoom/comprehensive-audit-20261108/data-integrity.json')['ctc_infeasible']['train'])
    assert all(set(r['infeasible_ids'])==bad and r['samples']==16522 and r['supervised_views']==33044 and r['primary_weight_sum']==r['auxiliary_weight_sum']==8261 for r in ep)
    if code=='End-HMH':
        expected=read(folder('End-HMH',42)/'config.json')|dict(seed=seed,output=str(path));assert config==expected
        assert [r['metrics'] for r in val[:20]]==[r['metrics'] for r in old if r['event']=='validation'][:20]
        assert [r['auxiliary_input_sha256'] for r in ep[:20]]==[r['auxiliary_input_sha256'] for r in oe[:20]]
        keys=['ctc_loss','sgm_loss','supervised_loss','auxiliary_supervised_loss','grad_norm','lr']
        ot=[r for r in old if r['event']=='train'];assert [[r[k] for k in keys] for r in train[:260]]==[[r[k] for k in keys] for r in ot[:260]]
    else:
        audit.record(path/'quality-trace.npz');trace=np.load(path/'quality-trace.npz');assignment=trace['assignments'];scores=trace['scores']
        assert assignment.shape==scores.shape==(30,16522) and len(set(trace['sample_ids']))==16522
        assert set(trace['sample_ids'])=={f"{s}/{r['index']:09d}" for s,r in __import__('reproduction.textzoom.aligned.components',fromlist=['OfficialPairs']).OfficialPairs('train').items}
        for index,r in enumerate(ep):
            prior=scores[index-1] if index else np.full(16522,np.nan)
            np.testing.assert_array_equal(assignment[index],assign_quality(prior,seed,index+1,config['policy']))
            assert r['score_source_epoch']==index and r['score_observed']==16520 and r['unscored_count']==2
            assert r['assignment_sha256']==__import__('hashlib').sha256(assignment[index].tobytes()).hexdigest()
            assert r['auxiliary_domain_counts']=={k:int((assignment[index]==j).sum()) for j,k in enumerate(['HR','MR','LR'])}
            assert {trace['sample_ids'][i] for i in np.where(~np.isfinite(scores[index]))[0]}==bad
        assert all(int((assignment==k).sum())==165220 for k in range(3))
    best=max(range(30),key=lambda i:val[i]['metrics']['accuracy']);checks={}
    for kind,index in [('last',29),('best',best)]:
        audit.record(path/(kind+'.pth'));ck=torch.load(path/(kind+'.pth'),map_location='cpu',weights_only=False)
        assert ck['epoch']==index+1 and ck['global_step']==val[index]['step'] and ck['scheduler']['last_epoch']==val[index]['step'] and ck['config']==config
        states=ck['optimizer']['state'];assert len(states)==203 and all(float(s['step'])==val[index]['step'] for s in states.values())
        assert all(torch.isfinite(s[k]).all() for s in states.values() for k in ['exp_avg','exp_avg_sq'])
        assert ck['state_dict'].keys()==model.state_dict().keys() and all(torch.isfinite(p).all() for p in ck['state_dict'].values())
        changed=[n for n,p in model.named_parameters() if not torch.equal(p,ck['state_dict'][n])]
        assert all(any(n.startswith(prefix) for n in changed) for prefix in ['encoder.','decoder.ctc_decoder.','decoder.gtc_decoder.'])
        checks[kind]=dict(epoch=index+1,step=ck['global_step'],sha256=sha(path/(kind+'.pth')));del ck
    assert done['last']==val[-1]['metrics']
    result=dict(status='passed',code=code,seed=seed,epochs=30,steps=3900,encoder_ctc_sgm_updated=True,initialization_and_primary_stream_matched=True,teacher_absent=True,
        official_learning_rates_matched=True,finite_sampled_gradients=True,CTC_infeasible_ids=sorted(bad),checks=checks,selector_replayed=code.startswith('AQ-'),common_prefix20_verified=code=='End-HMH',no_test_inference=True)
    save(OUT/f'audit-{code}-seed{seed}.json',result);return result

def main():
    guard();assert all((folder(c,s)/'completed.json').exists() for c,s in JOBS)
    model,_,_,cfg=official_components();opt,scheduler=optimizer_for(model,cfg,30,130);lrs={}
    for step in range(1,3901):opt.step();scheduler.step();lrs[step]=opt.param_groups[0]['lr']
    audited=[audit_new(c,s,model,cfg,lrs) for c,s in JOBS]
    dev=audit.read(ROOT/'reproduction/results/textzoom/comprehensive-audit-20261108/dev-image-features.json');cases={};metrics=[];inputs=[]
    for code in CODES:
        for seed in ([42] if code.startswith('AQ-') else [42,43,44]):
            path=folder(code,seed) if code.startswith(('AQ-','End-')) else folder_for(code,seed);audit.record(path/'events.jsonl');val=[r for r in events(path) if r['event']=='validation']
            for kind,r in [('last',val[-1]),('best',max(val,key=lambda r:r['metrics']['accuracy']))]:
                cp,stat=audit.prediction_cases(path,kind,r['metrics'],dev);cases[code,seed,kind]=cp
                metrics.append(dict(code=code,seed=seed,kind=kind,epoch=r['epoch'],accuracy=stat['accuracy'],cer=stat['cer'],correct=stat['correct'],edits=stat['edits']))
                if (code,seed) in JOBS:
                    report=dict(experiment=NAMES[code]+f' seed{seed}',seed=seed,checkpoint_kind=kind,checkpoint=str(path/(kind+'.pth')),
                        input_protocol='official MSR nativeLR ratio; official SGM paired auxiliary training',normalization='lower_alnum',predictions_file=str(path/f'{kind}-dev-predictions.jsonl'),
                        rows=[dict(dataset='TextZoom/开发集837',condition='lr',**r['metrics'],correct=stat['correct'])],selection='Exploratory Dev837; fixed Last primary; not independent test')
                    save(OUT/f'{code}-seed{seed}-{kind}.json',report)
    summary={}
    for kind in ['last','best']:
        summary[kind]=[]
        for code in CODES:
            selected=[r for r in metrics if r['kind']==kind and r['code']==code];row=dict(code=code,n=len(selected),seeds=[r['seed'] for r in selected])
            for key in ['accuracy','cer']:
                values=[r[key] for r in selected];row[key+'_mean']=statistics.mean(values);row[key+'_std']=statistics.stdev(values) if len(values)>1 else None
            summary[kind].append(row)
    comparisons=[];paired=[]
    for candidate,control in PAIRS:
        seeds=[s for s in [42,43,44] if (candidate,s,'last') in cases and (control,s,'last') in cases];edits=[];words=[];per=[]
        for seed in seeds:
            a,b=cases[candidate,seed,'last'],cases[control,seed,'last'];keys=sorted(a);lengths=np.array([a[k]['length'] for k in keys]);de=np.array([b[k]['edits']-a[k]['edits'] for k in keys]);dw=np.array([int(a[k]['correct'])-int(b[k]['correct']) for k in keys]);edits.append(de);words.append(dw)
            new=int((dw==1).sum());lost=int((dw==-1).sum());types={k:sum(b[s]['edit_types'][k]-a[s]['edit_types'][k] for s in keys) for k in ['replace','delete','insert']}
            row=dict(seed=seed,word_gain_pp=100*float(dw.mean()),cer_improvement_pp=100*float(de.sum()/lengths.sum()),new_correct=new,lost_correct=lost,edit_types=types,mcnemar_p=float(binomtest(new,new+lost,.5).pvalue) if new+lost else 1.)
            per.append(row);paired.append(dict(comparison=candidate+'/'+control,**{k:v for k,v in row.items() if k!='edit_types'},**{k+'_reduction':v for k,v in types.items()}))
        stats=intervals(np.array(edits),np.array(words),lengths,resamples=10000,seed=20261108);comparisons.append(dict(key=candidate+'/'+control,per_seed=per,statistics=stats,seeds=seeds))
    # Neither policy may get an extra forward or different first-epoch initialization.
    a,b=[events(folder(c,42)) for c in ['AQ-Rank','AQ-Shuffle']]
    va,vb=[[r for r in rows if r['event']=='validation'] for rows in [a,b]];assert va[0]['metrics']==vb[0]['metrics']
    ta,tb=[[r for r in rows if r['event']=='train' and r['epoch']==1] for rows in [a,b]];assert ta==tb
    qa,qb=[np.load(folder(c,42)/'quality-trace.npz')['assignments'] for c in ['AQ-Rank','AQ-Shuffle']]
    assert all(np.array_equal(np.bincount(x,minlength=3),np.bincount(y,minlength=3)) for x,y in zip(qa,qb))
    rank=next(r for r in metrics if r['code']=='AQ-Rank' and r['kind']=='last');reached=[f"{r['code']} seed{r['seed']}" for r in metrics if (r['code'],r['seed']) in JOBS and r['kind']=='last' and r['accuracy']>=70]
    conclusion=('本轮固定Last达到70%的新运行：'+', '.join(reached)) if reached else '本轮4次新训练的固定Last均未达到70%；预算已结束，不自动追加变体。'
    qr=next(r for r in comparisons if r['key']=='AQ-Rank/AQ-Shuffle')['per_seed'][0]
    conclusion+=f" 自适应相对打乱对照CER改善{qr['cer_improvement_pp']:.3f}pp，但词准变化{qr['word_gain_pp']:+.3f}pp；尚未形成全面收益。HMH删除改善未跨种子重复。"
    conclusion+=' 所有成绩属于旧Dev837探索，不能宣称独立泛化。'
    result=dict(rows=metrics,summary=summary,comparisons=comparisons,conclusion=conclusion,audits=audited,independent_validation=read(OUT/'independent-validation-register.json'))
    save(OUT/'comparison.json',result);export('metrics.csv',metrics);export('paired-differences.csv',paired)
    lines=['# Dev837质量辅助探索：固定四次训练总结','',conclusion,'','本轮真实LR全程监督，官方Tiny/MSR/SGM、30轮3900步、主辅0.5/0.5不变；未使用KD或改变部署结构。质量选择仅依赖上一轮训练CTC，额外分数计算也施加于打乱对照。','',
        '## HMH三种子复核','','|方法|词准确率均值±SD %|CER均值±SD %|','|---|---:|---:|']
    for r in summary['last']:
        if r['n']==3:lines.append(f"|{NAMES[r['code']]}|{r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}|{r['cer_mean']:.3f} ± {r['cer_std']:.3f}|")
    lines+=['','## 同seed42的新机制对照','','|方法|Last词准 %|Last CER %|','|---|---:|---:|']
    for r in metrics:
        if r['kind']=='last' and r['seed']==42:lines.append(f"|{NAMES[r['code']]}|{r['accuracy']:.3f}|{r['cer']:.3f}|")
    lines+=['','## 配对增量与不确定性','','正数为候选改善。三种子与837图交叉重采样；单种子区间只描述已训练模型的样本不确定性。所有区间未消除开发集反复选择或场景相关偏差。','',
        '|候选/对照|种子数|词准变化 pp|CER改善 pp|CER改善种子|CER探索95%区间|','|---|---:|---:|---:|---:|---|']
    for r in comparisons:
        s=r['statistics'];lines.append(f"|{r['key']}|{len(r['seeds'])}|{s['word_improvement_pp']:+.3f}|{s['cer_improvement_pp']:+.3f}|{s['cer_improved_seeds']}/{len(r['seeds'])}|{[round(v,3) for v in s['crossed_seed_image_ci95']['cer']]}|")
    lines+=['','## 删除错误是否重复','','|HMH对S1种子|替换减少|删除减少|插入减少|词准变化 pp|','|---|---:|---:|---:|---:|']
    for r in next(r for r in comparisons if r['key']=='End-HMH/StageAux-S1')['per_seed']:
        t=r['edit_types'];lines.append(f"|{r['seed']}|{t['replace']}|{t['delete']}|{t['insert']}|{r['word_gain_pp']:+.3f}|")
    lines+=['','## 结果解释与研究取舍','',
        '【已验证】HMH相对S1的词准三个种子均正向，平均+0.358pp；但CER仅1/3种子改善，均值只改善0.031pp。删除减少数为10、-9、-2，合计反而增加1次删除，不能继续把seed42的删除改善当成稳定机制。反向课程三种子均值仍高于HMH，均值排名也不等于统计显著。','',
        f"【初步信号】训练难度选择相对等曝光打乱减少15个编辑，新增正确{qr['new_correct']}图、丢失正确{qr['lost_correct']}图，完整词净少2图。按固定编辑路径，删除减少7、插入减少10、替换增加2；说明本轮可见收益落在部分字符错误，而没有转化为整词提高。其CER配对区间跨零，不能称为已验证的稳定收益。",
        '【研究判断】先保留反向课程作为词准候选、双LR作为强对照。自适应质量选择保留为未确认的CER候选；不把“训练CTC难度”直接等同于“最有用的HR辅助信息”。暂停依据HMH设计删除错误专用模块。下一轮若继续，应先登记复核与独立来源方案，不能因未到70%就继续添加损失、延长轮数或排列。','',
        '【已验证】四次新运行通过初始化、源码、优化器、梯度、LR、MSR时间步容量和数据划分核验；新策略每轮分配可由上一轮训练分数精确重放，第一轮与打乱对照相同。所有样本保留，两个CTC不可行训练ID仍按官方zero_infinity处理。','',
        '【限制】排序反映增强后训练CTC难度，不是经过校准的物理图像质量；缺失分数以中位难度排序。全局质量曝光相同，但每个样本与每个microbatch的域比例不固定，BatchNorm和增强交互不能排除。随机混合旧基线则约束每图各10次，不能把二者差值全部归因于唯一机制。','',
        '【证据不足】CTC删除分解依赖一条最短编辑路径；本轮未测逐帧blank后验，不能把删除变化解释为blank原因。HMH改变最后阶段及总曝光，仍不能证明普遍最优顺序。达到70%也只是探索工程目标，不等于方法或论文成功。','',
        '## 验证数据保护与下一步','','已将固定revision的[ESTR作者数据集](https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset)真实夜景60条下载到隔离目录，未运行任何模型，model_inference_allowed=false。图像/标注对应和60条字典支持已核验，未发现与TextZoom原始编码文件重合。其为跨照明候选，不是充分的真实LR泛化集；场景/预训练重叠和其他项目暴露仍待审查。合成LSTR来自已知基准，不被包装成新独立来源。','',
        '本轮预算到此停止。先判断自适应相对等曝光打乱与双LR是否提供有意义的增量，再决定是否值得另行登记复核；不依据本轮好看的分组设计新损失，不自动扩大种子或排列。独立候选资格通过且方案冻结后才允许评分。','',
        '文件：metrics.csv含全部Best/Last；paired-differences.csv含逐种子得失和编辑变化；quality-trace.npz在新运行目录，保存每轮分配和训练分数；audit-*.json保存四次运行核验；原历史结果未覆盖。']
    (OUT/'中文实验总结.md').write_text('\n'.join(lines)+'\n')
    for p,row in audit.INPUTS.items():assert sha(ROOT/p)==row['sha256'],p
    save(OUT/'evidence-manifest.json',dict(files=audit.INPUTS,all_rechecked_unchanged=True));guard();progress('complete')
    print(conclusion,flush=True)
    for r in summary['last']:print(NAMES[r['code']],r['n'],r['accuracy_mean'],r['cer_mean'],flush=True)

if __name__=='__main__':main()
