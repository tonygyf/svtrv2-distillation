"""Pair crops with their own clean view; resample original scenes, not word crops."""
from collections import Counter, defaultdict
import json
import numpy as np
from protocol import OUT,SEED,digest,save

MODELS=['glare-svtr','glare-smtr','glare-parseq','glare-context','zero-mask']
LABELS=['0','(0,10%]','(10,30%]','(30,60%]','>60%']

def evidence(base,model,manifest):
    folder=base/model
    info=json.loads((folder/'result.json').read_text())
    assert digest(manifest)==info['manifest_sha256']
    f=folder/'predictions.jsonl'
    assert digest(f)==info['predictions_sha256']
    return [json.loads(x) for x in f.read_text().splitlines()]

def aggregate(rows,values):
    """Ratio of sums, with percentile scene-clustered interval and usable replicates."""
    by=defaultdict(lambda:np.zeros(2))
    for r in rows:
        by[r['scene']]+=values(r)
    if not by:
        return None
    data=np.stack(list(by.values()))
    num,den=data.sum(0)
    if den<=0:
        return None
    rng=np.random.default_rng(SEED)
    weights=rng.multinomial(len(data),[1/len(data)]*len(data),size=5000)
    a,b=(weights@data).T
    ratios=a[b>0]/b[b>0]
    return dict(value=num/den,ci95=np.quantile(ratios,[.025,.975]).tolist(),
                numerator=num,denominator=den,scenes=len(data),valid_bootstrap=len(ratios))

def analyze(base):
    manifest=base/'glare.json'
    images=json.loads(manifest.read_text())['records']
    meta={r['id']:r for r in images}
    result={}
    for model in MODELS:
        if not (base/model/'result.json').is_file():
            continue
        rows=evidence(base,model,manifest)
        assert len(rows)==len(meta)*(2 if model=='zero-mask' else 1)
        controls={}
        if model=='zero-mask':
            controls={r['id']:r for r in rows if not r['masked']}
            rows=[r for r in rows if r['masked']]
        assert set(meta)=={r['id'] for r in rows}
        for r in rows:
            r['scene']=meta[r['id']]['scene']
        clean={r['pair_id']:r for r in rows if not r['severity']}
        augmented=[r for r in rows if r['severity']]
        score={}
        for bucket in ['clean',*range(5)]:
            g=list(clean.values()) if bucket=='clean' else [r for r in augmented if r['bucket']==bucket]
            s=dict(n=len(g),scenes=len({r['scene'] for r in g}),acc=aggregate(g,lambda r:(r['correct'],1)),
                   similarity=aggregate(g,lambda r:(r['one_minus_ned'],1)),delta=aggregate(g,lambda r:(
                       int(r['correct'])-int(clean[r['pair_id']]['correct']),1)))
            if model in ('glare-context','zero-mask'):
                def effect(r):
                    if model=='glare-context':
                        return int(r['ar_correct'])-int(r['correct']),1
                    return int(r['correct'])-int(controls[r['id']]['correct']),1
                s['effect']=aggregate(g,effect)
            score[bucket]=s
        part=dict(buckets=score,source_sha256=digest(base/model/'result.json'))
        if model=='glare-svtr':
            observed=[r for r in augmented if r['ctc_aligned']]
            positive=[r for r in augmented if r['uniform_mass_new_saturation']>0]
            h1=lambda r:(r['errors_in_saturated_columns'],r['expected_uniform_error_hits'])
            part.update(total_edits=sum(len(r['edits']) for r in augmented),
                located=sum(r['aligned_edits'] for r in observed),aligned_crops=len(observed),
                total_crops=len(augmented),h1=aggregate(observed,h1),
                h1_initially_correct=aggregate([r for r in observed if clean[r['pair_id']]['correct']],h1),
                h3=aggregate(positive,lambda r:(r['attention_mass_new_saturation'],r['uniform_mass_new_saturation'])))
        result[model]=part
    return result,Counter(r.get('geometry','bbox') for r in images if not r['severity'])

def val(obj,scale=1):
    if obj is None: return '—'
    low,high=obj['ci95']
    return f"{scale*obj['value']:.2f} [{scale*low:.2f}, {scale*high:.2f}]"

def write(base):
    result,geom=analyze(base)
    ready=len(result)==len(MODELS)
    save(base/'analysis/glare.json',dict(complete=ready,geometry=geom,methods=result,report_sha256=digest(__file__)))
    text=['# B 线眩光诊断','',f'冻结推理已完成 {len(result)}/{len(MODELS)} 项。原图 188 张，1,386 个词块，每个词块有原图及三个眩光强度。区间按原场景有放回抽样 5,000 次。','',
          f'裁图方式及独立词块数：{dict(geom)}。分桶依据为标注多边形内相对干净图新增的饱和面积。','']
    if 'glare-svtr' in result:
        s=result['glare-svtr']
        text.extend([f"SVTRv2-B 错字落在饱和列的富集比 **{val(s['h1'])} 倍**，计划阈值 2 倍。原图识别正确的词块单列为 {val(s['h1_initially_correct'])} 倍。",
          f"三个眩光版本中 {s['aligned_crops']}/{s['total_crops']} 块可强制对齐，共定位 {s['located']}/{s['total_edits']} 个编辑错误。CTC 对齐是模型估计，插字归到相邻字符边界。",
          f"最后一个全局混合层，对新增饱和区分配的注意力质量与其面积之比为 {val(s['h3'])} 倍，仅统计存在新增饱和像素的词块。",''])
    for model,s in result.items():
        text.extend(['## '+model,'','| 新增饱和面积 | 观测数 / 场景数 | 整词准确率 % [95% 区间] | 相对同图干净版 pp | 1−NED | 配对开关变化 pp |','|---|---:|---:|---:|---:|---:|'])
        for bucket,r in s['buckets'].items():
            text.append(f"| {'干净原图' if bucket=='clean' else LABELS[bucket]} | {r['n']} / {r['scenes']} | {val(r['acc'],100)} | {val(r['delta'],100)} | {val(r['similarity'])} | {val(r.get('effect'),100)} |")
        text.extend(['',f"[逐图预测](../{model}/predictions.jsonl)",''])
    text.extend(['PARSeq 上下文开关使用同一份权重，关闭迭代细化，两种解码只切换是否读取已预测字符。表中准确率为并行无前缀解码，开关差值为自回归减并行。zero-mask 为最后一层屏蔽减原版。','',
        '零样本数的桶缺少可估计的观察。饱和面积高低受文字位置与源图影响，配对变化用于量化同一词块的损失。短微调由研究者阅读完整诊断后决定。'])
    path=base/'analysis/B-眩光诊断.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(text)+'\n')
    tmp.replace(path)
    if ready:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained')
        for model in MODELS[:3]:
            group=result[model]['buckets']
            points=[(b,group[b]['delta']) for b in range(5) if group[b]['delta']]
            x,y=zip(*[(b,100*g['value']) for b,g in points])
            ax.plot(x,y,'o-',label=model.replace('glare-','').upper())
        ax.set_xticks(range(5),LABELS);ax.set_xlabel('Newly saturated polygon area');ax.set_ylabel('Change vs. paired clean (pp)')
        ax.axhline(0,color='.5',lw=.7);ax.legend();fig.savefig(base/'analysis/dose-response.svg');plt.close(fig)

if __name__=='__main__':
    for base in [OUT,OUT/'rectified']:
        if (base/'glare.json').exists():write(base)
