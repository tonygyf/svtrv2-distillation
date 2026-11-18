"""Summarize fixed-checkpoint diagnostics without claiming training causality."""
import csv,json,statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein
from reproduction.textzoom.data import normalize
from reproduction.textzoom.quality_analysis.analyze import OUT,RUNS,METHODS,SEEDS
from reproduction.textzoom.e3_pilot import save


def load(path):return [json.loads(l) for l in path.read_text().splitlines()]
def interval(samples):return [round(float(x),5) for x in np.quantile(samples,[.025,.975])]
def stats(xs):
 x=np.array(xs,float);return dict(mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else 0.,n=len(x))

def char_correct(gt,pred):
 gt,pred=normalize(gt),normalize(pred);ans=[True]*len(gt)
 for op in Levenshtein.editops(gt,pred):
  if op.tag in ('replace','delete'):ans[op.src_pos]=False
 return ans

def cka(x,y):
 x=x-x.mean(0);y=y-y.mean(0);xy=x.T@y
 return float((xy*xy).sum()/np.sqrt(((x.T@x)**2).sum()*((y.T@y)**2).sum()))

def main():
 gs=load(OUT/'gradients.jsonl');fs=load(OUT/'features.jsonl');vectors=np.load(OUT/'lr-global-features.npz');audit=json.loads((OUT/'checkpoint-audit.json').read_text());assert len(audit)==12
 gradients=[]
 for method in METHODS:
  for seed in SEEDS:
   for mode in ('deterministic','stochastic'):
    for quality in ('MR','HR'):
     subset=[r for r in gs if (r['method'],r['seed'],r['mode'],r['quality'])==(method,seed,mode,quality)]
     for region in ('global','encoder','feature_rearrangement','ctc_classifier','sgm'):
      values=[r['groups'][region] for r in subset if region in r['groups'] and r['groups'][region]['cosine'] is not None]
      if values:gradients.append(dict(method=method,seed=seed,mode=mode,quality=quality,region=region,cosine=statistics.mean(v['cosine'] for v in values),
          norm_ratio=statistics.mean(v['norm_ratio'] for v in values),conflict_rate=statistics.mean(v['cosine']<0 for v in values),observations=len(values)))
 fmap={(r['method'],r['seed'],r['sample_id']):r for r in fs};dev_ids=json.loads((OUT/'manifest.json').read_text())['dev_ids'];assert len(dev_ids)==len(set(dev_ids))==256
 feature_summary=[]
 for method in METHODS:
  for seed in SEEDS:
   for pair in ('LR-MR','LR-HR','MR-HR'):
    data=[fmap[(method,seed,k)]['comparisons'][pair] for k in dev_ids]
    for metric in ('encoder_global_cos','pre_head_global_cos','mean_normalized_occurrence_shift','mean_occurrence_js'):
     valid=[r[metric] for r in data if metric in r];feature_summary.append(dict(method=method,seed=seed,pair=pair,metric=metric,**stats(valid)))
 ck=[];char=[];full=[]
 for seed in SEEDS:
  q0=np.stack([vectors[f'Q0:{seed}:{k}'] for k in dev_ids]);q2=np.stack([vectors[f'Q2:{seed}:{k}'] for k in dev_ids]);ck.append(dict(seed=seed,cka=cka(q0,q2)))
  categories=defaultdict(lambda:dict(chars=0,lr_corrected=0,lr_damaged=0))
  for key in dev_ids:
   x,y=fmap[('Q0',seed,key)],fmap[('Q2',seed,key)];assert normalize(x['ground_truth'])==normalize(y['ground_truth'])
   gt=y['ground_truth'];before=char_correct(gt,x['pred']['LR']);after=char_correct(gt,y['pred']['LR']);hr=char_correct(gt,y['pred']['HR'])
   for a,b,h in zip(before,after,hr):
    group=('Q0LR正确' if a else 'Q0LR错误')+' / '+('Q2HR正确' if h else 'Q2HR错误')
    z=categories[group];z['chars']+=1;z['lr_corrected']+=not a and b;z['lr_damaged']+=a and not b
  char.append(dict(seed=seed,groups=categories))
  maps=[]
  for method in ('Q0','Q2'):
   directory,code=METHODS[method];p=RUNS/directory/f'{code}-seed{seed}'/'last-dev-predictions.jsonl'
   maps.append({r['sample_id']:r for r in load(p)})
  a,b=maps;assert a.keys()==b.keys()
  full.append(dict(seed=seed,samples=len(a),corrected=sum(not a[k]['correct'] and b[k]['correct'] for k in a),lost=sum(a[k]['correct'] and not b[k]['correct'] for k in a),
     edits_change=sum(b[k]['edits']-a[k]['edits'] for k in a)))
 result=dict(gradients=gradients,features=feature_summary,lr_cka_q0_q2=ck,character_transitions=char,full_dev_word_transitions=full,
  caveats=['Last only; not training trajectory or causal evidence','32 train images/four batches; three DropPath draws per batch, draws are not independent images','LR gradient input has PARSeq augmentation, auxiliary MR/HR does not; quality and augmentation are confounded','256 exposed Dev images for feature/character analysis; image alignment ambiguous for repeated chars','BN frozen, so training-mode diagnostics do not include BN updates; paired RNG, not historical training paths','Mean-pooled feature cosine is not semantic quality; CTC metrics conditional on GT transcript; not pixel or true character-position alignment','Same Dev reused across seeds; no independent generalization claim'])
 save(OUT/'summary.json',result)
 for filename,rows in [('gradient-summary.csv',gradients),('feature-summary.csv',feature_summary)]:
  with (OUT/filename).open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 lines=['# Q0–Q3 最终检查点机制分析','',
  '本次只读12个Last检查点（4组×3种子），没有训练、优化器更新或修改原检查点。参数、BN缓冲与文件SHA核验通过。Best为开发词准确率选择的中间轮次，不能作为固定阶段对照；没有5/10/15/20/25轮的完整配套快照，S1 seed43 的Best恰为第20轮。',
  '', '## 主辅梯度：32张训练图、4个形状批次', '',
  '完整监督为0.1 CTC + SGM，主LR与辅助MR/HR分别反向；相同参数、样本及配对随机种子。主LR采用PARSeq增强，辅助MR/HR未采用该增强，故梯度差异同时混有质量、增强和原始配对错位因素。确定模式关闭DropPath/Dropout，随机模式每批3次固定随机路径；两者均冻结BN，且配对随机路径不同于历史训练独立前向的随机过程。下表为三个种子、各批次的均值，不能将重复路径当作独立样本。',
  '', '|模式|模型|辅助|全局余弦|编码器余弦|全局负余弦比例|全局辅/主范数比|','|---|---|---|---:|---:|---:|---:|']
 for mode in ('deterministic','stochastic'):
  for quality in ('MR','HR'):
   for method in METHODS:
    def avg(region,key):return statistics.mean(r[key] for r in gradients if (r['method'],r['mode'],r['quality'],r['region'])==(method,mode,quality,region))
    lines.append(f"|{mode}|{method}|{quality}|{avg('global','cosine'):.3f}|{avg('encoder','cosine'):.3f}|{avg('global','conflict_rate'):.1%}|{avg('global','norm_ratio'):.3f}|")
 lines+=['','## 跨质量特征：固定Dev256，三个种子','','先对编码器二维输出与CTC头前序列分别做全局平均，再计算样本内跨质量余弦；不是逐像素对齐，也不是性能分数。下表还用真实转写条件下的CTC前后向后验估计字符出现位置，将时间坐标归一化到[0,1]；这些是潜在对齐位置，不是字符边框。','','|模型|LR–HR 编码器余弦|LR–HR 头前余弦|字符出现位置平均偏移|字符分布JS|','|---|---:|---:|---:|---:|']
 for method in METHODS:
  def favg(metric):return statistics.mean(r['mean'] for r in feature_summary if (r['method'],r['pair'],r['metric'])==(method,'LR-HR',metric))
  lines.append(f"|{method}|{favg('encoder_global_cos'):.4f}|{favg('pre_head_global_cos'):.4f}|{favg('mean_normalized_occurrence_shift'):.4f}|{favg('mean_occurrence_js'):.4f}|")
 lines+=['', 'Q0/Q2 同一LR图的编码器全局特征线性CKA（按seed）：'+', '.join(f"{r['seed']}={r['cka']:.4f}" for r in ck)+'。CKA相近或不同本身不等于识别能力变化。',
 '', '## 错误转移', '', '|seed|Q2相对Q0纠正完整词|Q2丢失原正确词|字符编辑数变化|','|---:|---:|---:|---:|']
 for r in full:lines.append(f"|{r['seed']}|{r['corrected']}|{r['lost']}|{r['edits_change']:+}|")
 lines+=['','上述词级统计来自全部Dev837。字符级分组基于Dev256，每个字符按一种最优Levenshtein路径归类；重复字符或多条等价编辑路径存在歧义。']
 for r in char:
  lines += ['',f"seed {r['seed']}："]
  for group,v in sorted(r['groups'].items()):lines.append(f"- {group}：{v['chars']}个字符；Q2纠正{v['lr_corrected']}，新增错误{v['lr_damaged']}。")
 lines+=['','## 解释边界','',
  '- 12个Last均是第30轮；Best轮次不一致且按开发集选择。没有同一模型中途快照，无法重建质量切换时的梯度或表征轨迹。',
  '- 四个批次只是快速机制线索；不同随机路径、批次、seed都应单独查看。余弦、CKA、JS的差异不是导致词准变化的因果证明。',
  '- Q0/Q2共享Dev图像且Dev被反复使用；本分析不能证明独立泛化，也不应用于挑测试集模型。',
  '- 可复用原始逐批梯度、逐图特征与哈希审计见本目录JSONL、CSV和checkpoint-audit.json。']
 (OUT/'中文机制分析.md').write_text('\n'.join(lines)+'\n')
 print('\n'.join(lines),flush=True)

if __name__=='__main__':main()
