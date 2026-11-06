"""CPU-only scientific exports of completed APCRD attribution results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parents[2]/'reproduction/results/textzoom/apcrd-attribution'
a=json.loads((base/'analysis.json').read_text());assert a['status']=='complete'
rows=a['aggregate'];labels=['E1','E3-B','Schedule','Schedule+cap','Full APCRD'];x=np.arange(5)
fig,axes=plt.subplots(1,3,figsize=(16,4.8),layout='constrained')
for ax,key,label in [(axes[0],'cer','Last CER (%) / lower is better'),(axes[1],'accuracy','Last word accuracy (%) / higher is better')]:
 means=np.array([r[key+'_mean'] for r in rows]);sd=np.array([r[key+'_std'] for r in rows])
 ax.bar(x,means,yerr=sd,capsize=4,width=.65,color=['#82969e','#247d83','#8db7ba','#dba554','#bc6d69'])
 for i,m in enumerate(means):ax.text(i,m+sd[i]+.08,f'{m:.3f}',ha='center',fontsize=8)
 ax.set_xticks(x,labels,rotation=25);ax.set_ylabel(label);ax.set_ylim(0,max(means+sd)+2);ax.set_title('Three paired seeds / mean ± seed SD')
contrasts=a['comparisons'][:3]
for i,r in enumerate(contrasts):
 values=np.array(r['cer_per_seed_pp']);axes[2].scatter(np.full(3,i)+[-.07,0,.07],values,color='#247d83',s=30)
 lo,hi=r['crossed_seed_image_ci95']['cer'];mean=r['cer_improvement_pp']
 axes[2].errorbar(i+.14,mean,yerr=[[max(0,mean-lo)],[max(0,hi-mean)]],fmt='D',color='#aa4f48',capsize=4)
axes[2].axhline(0,color='#555',linestyle='--',linewidth=1);axes[2].set_xticks(range(3),['Schedule vs E3-B','Cap vs schedule','Projection vs cap'],rotation=25);axes[2].set_ylabel('CER improvement (pp) / positive is better');axes[2].set_title('Paired seeds + crossed image/seed 95% CI')
for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('APCRD attribution / same initialization, data order and budget / reused TextZoom dev',fontsize=12)
fig.savefig(base/'APCRD-attribution.png',dpi=220);fig.savefig(base/'APCRD-attribution.svg')
p=base/'APCRD-attribution.svg';p.write_text('\n'.join(l.rstrip() for l in p.read_text().splitlines())+'\n')
print('Saved APCRD-attribution.png and .svg')
