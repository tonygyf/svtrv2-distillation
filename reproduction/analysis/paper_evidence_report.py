"""Paper evidence map, legacy U-protocol appendix and standalone paper figures."""
import csv
import gc
import gzip
import json
from pathlib import Path
import statistics
import torch
import yaml
from reproduction.analysis import paper_evidence as audit

ROOT, OUT = audit.ROOT, audit.OUT


def legacy():
    rows=[]
    for method in ['none','kd','rld','skd','rld_skd']:
        final=audit.read(ROOT/f'reproduction/results/full-{method}.json')
        for stage in [1,2]:
            directory=ROOT/f'reproduction/runs/full/{method}/stage{stage}'
            done=audit.read(directory/'completed.json')
            p=directory/'latest.pth';h=audit.sha(p); ck=torch.load(p,map_location='cpu',weights_only=False)
            cfgpath=directory/'config.yml';audit.sha(cfgpath);cfg=yaml.safe_load(cfgpath.read_text())
            assert ck['epoch']==done['epochs']==20 and ck['global_step']==done['global_step']
            differences=[]
            def compare(a,b,prefix=''):
                if isinstance(a,dict) and isinstance(b,dict):
                    for key in sorted(set(a)|set(b)):compare(a.get(key),b.get(key),(prefix+'.'+key).lstrip('.'))
                elif a!=b:differences.append(dict(path=prefix,checkpoint=a,export=b))
            compare(ck['config'],cfg)
            row=dict(method=method,stage=stage,seed=done['seed'],epoch=ck['epoch'],step=ck['global_step'],
                checkpoint=audit.relative(p),sha256=h,checkpoint_config_matches_export=ck['config']==cfg,
                only_runtime_out_channels_difference=all(d['path']=='Architecture.Decoder.out_channels' for d in differences),
                final_report_hash_matches=(final['checkpoint_sha256']==h) if stage==2 else None,
                teacher_end_state_check=done.get('teacher_unchanged'),protocol='U-Union14M-same-input')
            if stage==2:assert row['final_report_hash_matches']
            row['config_differences']=json.dumps(differences,ensure_ascii=False)
            rows.append(row);del ck;gc.collect()
    audit.export('legacy-union14m-stages.csv',rows)
    audit.save('legacy-union14m-stages.json',dict(rows=rows,trajectories=5,stage_checkpoints=10,
        teacher_check_caveat='Some early stage1 teacher_unchanged=false fields mean end-state hashing was not performed, as documented in reproduction/docs/protocol.md; not evidence of observed teacher mutation.',
        scope='Single seed42, random Tiny initialization, same-image Base teacher,20epoch CTC then20epoch SGM. Separate from172 TextZoom runs.'))
    return rows


def checklist(summary):
    rows=[
      (1,'正式实验与Git版本','部分可追溯','source-commit-links.json; runs.csv',
       '119次正式TextZoom运行有源码SHA，均找到兼容提交；53次缺运行时源码SHA，210份配置均未记录执行commit。不能将兼容提交当执行提交。'),
      (2,'损失公式与实现','实现核对完成','reproduction/docs/paper-evidence-methods-20261114.md',
       '分别注明采样转写CE、置信度、帧KL、长度矩、条件门控及U协议RLD/SKD；文献新颖性和原论文逐公式等价性另行核查。'),
      (3,'教师学生权重来源','当前文件核验完成','weight-provenance.json',
       '官方Tiny/Base检查点和配置SHA与历史manifest一致；记录下载脚本。不能从文件SHA推断训练语料独立。'),
      (4,'旧协议和官方组件协议','核对完成','runs.csv; upstream-scope.json; methods文档',
       'P0/PG/P1/U分别建账；官方组件不等于完整官方预训练。主表仅P1且同种子/预算。'),
      (5,'Train/Dev/Test及选择暴露','使用记录核对完成，独立性未解决','data-exposure.json',
       '当前编码哈希交集0；既有RGB/MSR审计与有限预训练扫描有范围限制。Dev/Test/ESTR均有分数暴露。'),
      (6,'种子、Last和Best','核验完成','checkpoints.csv; legacy-union14m-stages.csv',
       '344个TextZoom Last/Best均存在，配置及日志轮次一致；另核验U协议10个latest。不把五种子和三种子均值混作同一表格行。'),
      (7,'逐样本S/D/I重算','现存预测核验完成','prediction-recounts.csv',
       '713文件/670388条记录重算，无已有字段不一致。含重复评估，不代表同等数量独立实验。最小编辑路径可多解。'),
      (8,'ESTR来源及重叠风险','来源核验完成，泛化资格有限','data-exposure.json',
       '固定HF revision，60张原图及归档SHA复核；分数已暴露、场景ID不足、完整预训练源重叠未排除。'),
      (9,'正文/附录表格','已建立可复算表','paper-main-dev-summary.csv; paper-test-metrics.csv; paper-calibration-metrics.csv',
       '正文P1三种子表、五种子机制表单列；P0/PG/U及未通过候选放附录。')]
    audit.save('nine-item-checklist.json',[dict(id=i,item=t,status=s,evidence=e,limit=l) for i,t,s,e,l in rows])
    return rows


def teacher_groups():
    normalize=lambda text: ''.join(c for c in text.lower() if c in 'abcdefghijklmnopqrstuvwxyz0123456789')
    teachers={}
    for size in ['tiny','base']:
        p=ROOT/f'reproduction/results/error-attribution-20261113/dev-Teacher-{size}-seedNone-hr.jsonl.gz'
        audit.sha(p)
        with gzip.open(p,'rt') as f:teachers[size]={r['sample_id']:r for r in map(json.loads,f)}
    pairs=[('KD-Reverse-Base','Order-Reverse','base'),('KD-Reverse-Tiny','Order-Reverse','tiny'),
           ('KD-HMH-Base','End-HMH','base'),('KD-S1-Base','StageAux-S1','base')]
    rows=[]
    for code,control,size in pairs:
        for seed in [42,43,44]:
            data=[]
            for model in [code,control]:
                p=ROOT/f'reproduction/results/blank-audit-20261113/dev/{model}-seed{seed}-raw-predictions.jsonl'
                audit.sha(p);data.append({r['sample_id']:r for r in map(json.loads,p.read_text().splitlines())})
            a,b=data;teacher=teachers[size];assert a.keys()==b.keys()==teacher.keys()
            for correct in [True,False]:
                keys=[k for k in a if (normalize(teacher[k]['prediction'])==normalize(teacher[k]['ground_truth']))==correct]
                assert all(a[k]['ground_truth']==b[k]['ground_truth']==teacher[k]['ground_truth'] for k in keys)
                chars=sum(a[k]['characters'] for k in keys)
                new=sum(a[k]['correct'] and not b[k]['correct'] for k in keys)
                lost=sum(b[k]['correct'] and not a[k]['correct'] for k in keys)
                rows.append(dict(code=code,control=control,teacher=size,seed=seed,teacher_correct=correct,samples=len(keys),
                    new_correct=new,lost_correct=lost,net_correct=new-lost,
                    cer_improvement_pp=100*sum(b[k]['edits']-a[k]['edits'] for k in keys)/chars,
                    deletion_change=sum(a[k]['deletions']-b[k]['deletions'] for k in keys)))
    audit.export('teacher-correctness-pairs.csv',rows)
    audit.save('teacher-correctness-pairs.json',dict(rows=rows,
        scope='Posthoc Dev837 FP32 teacher HR greedy correctness, not all BF16 training-time outputs;3 correlated seeds; not causal utility ground truth.'))


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    target=OUT/'figures';target.mkdir(exist_ok=True)
    a=audit.read(ROOT/'reproduction/results/blank-audit-20261113/test-comparison.json')
    b=audit.read(ROOT/'reproduction/results/blank-audit-20261113/blank-comparison.json')
    labels=['Reverse/Base','Reverse/Tiny','HMH/Base','S1/Base','Same-image KL']
    codes=['KD-Reverse-Base','KD-Reverse-Tiny','KD-HMH-Base','KD-S1-Base','Consistency-DualLR']
    controls=['Order-Reverse','Order-Reverse','End-HMH','StageAux-S1','Domain-L']
    lookup={(r['code'],r['variant']):r for r in b['summary'] if r['dataset']=='dev'}
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,metric,title in zip(axes,['deletions','cer'],['Deletion count (Dev837)','CER (%) (Dev837)']):
        x=np.arange(len(codes))
        for offset,variant,label in [(-.25,'raw','Uncalibrated'),(0,'calibrated','Train-only blank calibration'),(.25,'control','Matched no-KD')]:
            entries=[lookup[c,'raw' if variant=='control' else variant] for c in (controls if variant=='control' else codes)]
            means=[r[metric+'_mean'] for r in entries];std=[r[metric+'_std'] for r in entries]
            if metric=='deletions':ax.bar(x+offset,means,.24,yerr=std,capsize=2,label=label)
            else:ax.errorbar(x+offset,means,yerr=std,fmt='o',capsize=3,label=label)
        ax.set(xticks=x,xticklabels=labels,title=title);ax.tick_params(axis='x',rotation=22);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.08),ncol=3,fontsize=9)
    fig.savefig(target/'blank-calibration.pdf',bbox_inches='tight');fig.savefig(target/'blank-calibration.png',dpi=220,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.3),layout='constrained')
    selected=[p for p in a['comparisons'] if p['difficulty'] is None]
    names=['Default: Dual - E1','DropPath=0: Dual - E1','Consistency - Dual (3 seeds)']
    for i,p in enumerate(selected):
        s=p['statistics'];point=s['cer_improvement_pp'];lo,hi=s['conditional_image_ci95']['cer']
        ax.errorbar(point,i,xerr=[[point-lo],[hi-point]],fmt='o',capsize=4,color='tab:blue')
    ax.axvline(0,color='black',lw=1);ax.set(yticks=range(3),yticklabels=names,xlabel='CER improvement (percentage points)',title='Exposed Test4373: fixed Last review\n95% paired-image intervals, conditional on fitted models')
    fig.savefig(target/'test-paired-review.pdf');fig.savefig(target/'test-paired-review.png',dpi=220);plt.close(fig)
    # More deletions despite lower mean blank is an endpoint counterexample, not a causal mechanism.
    fig,ax=plt.subplots(figsize=(6,4.5),layout='constrained')
    for code,label in [('Domain-L','Dual LR'),('Consistency-DualLR','Same-image KL')]:
        chosen=[r for r in b['rows'] if r['dataset']=='dev' and r['code']==code and r['variant']=='raw']
        ax.scatter([100*r['blank_mean'] for r in chosen],[r['deletions'] for r in chosen],label=label,s=50)
        for r in chosen:ax.annotate(str(r['seed']),(100*r['blank_mean'],r['deletions']),xytext=(5,3),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Mean blank posterior (%)',ylabel='Deletion count',title='Dev837: mean blank is not a sufficient explanation');ax.legend()
    fig.savefig(target/'blank-counterexample.pdf');fig.savefig(target/'blank-counterexample.png',dpi=220);plt.close(fig)
    groups=audit.read(OUT/'teacher-correctness-pairs.json')['rows'];fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,key,title in zip(axes,['net_correct','cer_improvement_pp'],['Net correct words (3-seed mean)','CER improvement (pp, 3-seed mean)']):
        values=np.array([[statistics.mean(r[key] for r in groups if r['code']==code and r['teacher_correct']==correct)
                          for correct in [True,False]] for code in codes[:4]])
        extent=max(.01,float(np.abs(values).max()));im=ax.imshow(values,cmap='RdBu',vmin=-extent,vmax=extent,aspect='auto')
        ax.set(xticks=[0,1],xticklabels=['Correct','Incorrect'],yticks=range(4),yticklabels=labels[:4],xlabel='HR teacher greedy prediction')
        ax.set_title(title,fontsize=11)
        for i in range(4):
            for j in range(2):ax.text(j,i,f'{values[i,j]:+.2f}',ha='center',va='center',color='black',bbox=dict(facecolor='white',alpha=.7,edgecolor='none',pad=1))
        fig.colorbar(im,ax=ax,shrink=.7)
    fig.savefig(target/'teacher-correctness.pdf',bbox_inches='tight');fig.savefig(target/'teacher-correctness.png',dpi=220,bbox_inches='tight');plt.close(fig)


def report(legacy_rows,checks):
    summary=audit.read(OUT/'inventory-summary.json');counts=audit.read(OUT/'prediction-recounts.json')
    main=list(csv.DictReader((OUT/'paper-main-dev-summary.csv').open()))
    claims=[
      dict(claim='所考察的12个教师KD与3个同图一致性Dev配对均增加删除',grade='已验证观察',
           evidence='blank-audit-20261113/blank-comparison.json，raw vs matched noKD',
           boundary='15组共享框架、数据、课程和种子，不是15次独立研究，更不是所有CTC分布匹配规律'),
      dict(claim='教师KD增加删除是因为平均blank必然升高',grade='不支持统一解释',
           evidence='一致性mean blank73.354% < Dual76.495%，三个种子均下降且删除增加',
           boundary='不能排除局部峰值、重复折叠或训练梯度的其他机制'),
      dict(claim='blank单常数校准能降低删除',grade='已验证解码干预',
           evidence='train1024拟合b后Dev15/15删除下降，同时替换和插入均上升',
           boundary='没有一组达到相对对应无KD的Dev CER改善0.15pp，不构成已证实新方法'),
      dict(claim='辅助分支收益已证明来自DropPath',grade='证据不足',
           evidence='Dev点估计符合模式；Test双前向CER反而恶化0.049pp，交互接近0',
           boundary='只写开发集关联及未复现结果，不把统计不确定称为效果不存在'),
      dict(claim='所有知识蒸馏在低分辨率OCR上无效',grade='不可支持',
           evidence='主线仅一个识别器族、一套TextZoom微调预算与有限定制目标',
           boundary='U协议RLD/SKD、P0与P1不同；ESTR原Tiny KD积极信号仍保留'),
      dict(claim='当前已定位CTC蒸馏失效因果根因',grade='不可支持',
           evidence='去长度除法和blank解码干预仅部分改变错误，长度矩未恢复净收益',
           boundary='论文采用行为分析与受控干预边界，不在标题中宣称找到全部失败机制')]
    audit.save('claim-evidence-map.json',claims)
    text=['# 论文证据地图与写作准入审计（2026-11-14）','',
      '建议采用路线A的收敛版本：**低分辨率CTC识别中采样转写蒸馏与同图一致性的错误组成和干预边界**。当前适合写经验分析，不能将“失效原因”表述为已找到完整因果根因。本文全部结论追溯本地源码/原始记录，不作录用档次预测或最新文献查新。','',
      '## 一、审计覆盖与完整性','',
      f"- TextZoom：{summary['configured_runs']}份配置，其中{summary['formal_runs']}次正式运行、{summary['diagnostic_runs']}次短跑/诊断；不是210种算法。正式运行P1官方组件94次、P0/旧CTC68次、PG几何9次、残差旧协议1次。",
      '- 344个TextZoom Last/Best均存在；内嵌配置、检查点轮次/步数与验证事件一致，无不匹配。另核验初始Union14M五条双阶段轨迹、10个latest检查点；其导出YAML与内嵌配置的唯一差别是官方运行时注入Decoder.out_channels，详见legacy-union14m-stages.csv。',
      '- 119次正式TextZoom有源码哈希且均找到兼容Git提交；53次没有运行时源码哈希。全部配置没有保存执行Git commit，因此只能建立版本兼容链，不能伪造准确执行提交。',
      '- 1个旧诊断cap-active的源码哈希不匹配当前版本且没有找到兼容提交；它是诊断记录，排除出论文主表，不删历史。',
      f"- 重算{counts['files']}份现存预测，共{counts['prediction_rows_recomputed']:,}条。词正确性、编辑数及现有S/D/I等字段零不一致。包含Best/Last、再评估、校准及重复数据，不能计为同数量独立样本。",
      '- 全程CPU，未启动GPU推理/训练，未修改历史源码/权重/日志/预测。审计输入逐文件哈希见input-manifest.json；本补充报告输入另列。','',
      '## 二、九项证据清单','', '| 项 | 状态 | 结论 |','|---|---|---|']
    for i,t,s,e,l in checks:text.append(f'| {i}. {t} | {s} | {l} |')
    text += ['', '## 三、正文与附录分配', '',
      '| 位置 | 内容 | 数据来源及限制 |','|---|---|',
      '| 正文设置 | P1的Tiny/Base、MSR/SGM、采样转写目标、固定Last、归一化口径 | methods文档与权重manifest；强调配对微调适配，不声称完整官方训练复现 |',
      '| 正文表1 | P1同种子三种子：E1/双LR/固定HR/S1/Reverse/HMH/混合及四组KD | paper-main-dev-summary.csv；Dev已大量选择，课程作为匹配对照而非贡献主线 |',
      '| 正文表2 | 12组教师KD + 3组一致性：S/D/I与逐图得失 | 原预测重算，按各自同种子无KD比较；不混用不同课程baseline |',
      '| 正文错误分组图 | 教师HR预测正确/错误组的词净得失和CER | teacher-correctness-pairs.csv；事后FP32分组，不是训练期逐步可靠性或因果效用 |',
      '| 正文表3 | 长度除法、长度矩及blank干预 | Norm/Moment三种子、train1024拟合；区分训练损失干预与解码干预 |',
      '| 正文表4/补充 | DropPath五种子2×2与Test4373统一复核 | 单列5种子；Test未复现，不包装为机制贡献 |',
      '| 补充 | ESTR60跨低光描述 | 原Tiny KD积极信号保留；60图、已暴露、无盲测资格 |',
      '| 历史负结果附录 | P0/P G字符、特征、课程、R/A及各单种子候选 | runs.csv分协议；禁止与P1共同排名，禁止把单种子当确认 |',
      '| 历史独立附录 | U协议原始RLD/SKD等五条轨迹 | same-input Union14M、随机初始化、20+20轮、seed42，与TextZoom KD不是相同目标 |','',
      '下表仅展示P1已完成的三种子Dev固定Last；全量逐种子S/D/I见CSV。','',
      '| 方法 | 词准% ± SD | CER% ± SD |','|---|---:|---:|']
    for r in main:text.append(f"| {r['code']} | {float(r['accuracy_mean']):.3f} ± {float(r['accuracy_std']):.3f} | {float(r['cer_mean']):.3f} ± {float(r['cer_std']):.3f} |")
    text += ['', '## 四、论断准入', '', '| 论断 | 证据等级 | 必须写出的边界 |','|---|---|---|']
    for r in claims:text.append(f"| {r['claim']} | {r['grade']} | {r['boundary']} |")
    text += ['', '## 五、必须纠正的写作细节', '',
      '1. KD分母为每条**随机采样转写长度**；教师贪心长度只用于另一个置信度模块。K4目标带长度重加权，不是原CTC论文规定或精确序列交叉熵，也不能称直接复现标准论文KD。',
      '2. MR是已缩放HR的3/16下采样/上采样，不是HR与LR像素混合；真实LR主分支全程保留的P1课程与旧替换域课程分开。',
      '3. 94次P1使用官方组件，但逻辑batch128、形状微批、固定30轮、数据适配、增强拒绝回退是项目适配。输入源码相同不代表全训练协议相同。',
      '4. SGM训练辅助保留，推理原Tiny；双LR为同一个增强张量两次随机前向。P1监督中CTC权重0.1，主辅监督各0.5，但KD项未额外乘0.5。',
      '5. 词准和CER只保留ASCII字母数字并小写；Dev11个、Test4个、Train114个GT归一化后为空。保留原主口径，提供既有敏感性分析；空字符串不等于全blank路径。',
      '6. Best按Dev词准首次最大选择，不保证CER最优；Last固定预算。多种子不构成新的测试样本，图像区间不覆盖全部种子/场景/选择不确定性。',
      '7. 15/15删除偏移是相关实验中的重复观察；一致性模型的平均blank反而较低，不能宣称统一的平均blank升高机制。',
      '8. 主任务是TextZoom低分辨率；不要把Introduction写成已经解决真实低照度STR。ESTR是补充数据，官方Test以及Common/Union14M/OST分数也已被查看。','',
      '## 六、数据来源与剩余风险', '',
      '当前Train16522/Dev837/Test4373的编码图片哈希交集为0；既有像素与MSR输入审计也无跨划分精确重复。此前扫描本地3,224,143张过滤预训练图，编码/RGB完全相同匹配为0；一次缩放匹配属于白图退化碰撞。它不排除场景、来源、重新编码近重复或官方其他预训练阶段的重叠。',
      'ESTR仓库lumimusta/Low-light_Scene_Text_Dataset，固定revision619e3c1d3bb27135da785b77d3c414a946e37000，60张原图及归档哈希均核验。早期sealed登记只是历史快照，后续exposure-ledger证明已正式测评。不得将“目录叫sealed”当当前独立测试资格。','',
      '## 七、最小缺口与写作顺序', '',
      '- 现在可做：按正文表和证据卡写设置、行为观察、两项负干预及局限；使用生成的PDF图，保留所有负结果。无需新增损失或扩大训练矩阵。',
      '- 文献缺口：在投稿前单独核查采样转写/序列KD、CTC尖峰与blank、长度重加权和随机一致性的直接先行工作。当前仅做代码事实审计，不声称相关工作查新或创新性已确认。',
      '- 若要在正文声称“教师KD在官方测试集亦无收益”：现有统一Test复核只覆盖2×2及一致性，不能代替12个教师KD的匹配测试。应先固定这12个Last及对应Reverse/HMH/S1九个无KD Last，再统一推理；本轮没有自动开展这21个评估。',
      '- 若要声称跨模型/跨来源规律：需要另一个明确独立来源和/或识别架构，当前证据不够。可以选择收窄论文范围，无需为了填表无限训练。',
      '- 不可追溯的53个旧运行不补造commit，作为历史探索标明缺失；为新实验保存运行commit与完整依赖哈希属于后续流程改进，不改旧事实。','',
      '## 八、可直接使用的附件', '',
      '- 方法说明：reproduction/docs/paper-evidence-methods-20261114.md。',
      '- 主表：paper-main-dev-summary.csv、paper-main-dev-per-seed.csv；校准/Test导出见同目录。',
      '- 图：figures/blank-calibration.pdf、figures/test-paired-review.pdf、figures/blank-counterexample.pdf、figures/teacher-correctness.pdf。',
      '- 审计明细：runs.csv、checkpoints.csv、source-commit-links.json、prediction-recounts.csv、data-exposure.json、claim-evidence-map.json。',
      '- 这些表和图可用于当前实证写作；不构成已达到某会议/期刊录用标准的保证。']
    (OUT/'论文证据地图.md').write_text('\n'.join(text)+'\n')


def main():
    torch.set_num_threads(2)
    legacy_rows=legacy();summary=audit.read(OUT/'inventory-summary.json');checks=checklist(summary)
    teacher_groups();figures();report(legacy_rows,checks)
    audit.sha(ROOT/'reproduction/docs/paper-evidence-methods-20261114.md')
    audit.sha(Path(__file__));audit.sha(ROOT/'reproduction/analysis/paper_evidence.py')
    audit.save('report-input-manifest.json',{audit.relative(p):m for p,m in audit.OBSERVED.items()})
    audit.save('paper-evidence-completed.json',dict(status='complete',no_training=True,no_model_inference=True,
        textzoom_formal_runs=172,textzoom_checkpoint_files=344,legacy_stage_checkpoints=10,
        prediction_files=713,prediction_rows=670388,missing_runtime_commits_disclosed=True,
        methods_documented=True,figures=4,nine_evidence_items_reviewed=True,unresolved_qualification_limits_disclosed=True))


if __name__=='__main__':main()
