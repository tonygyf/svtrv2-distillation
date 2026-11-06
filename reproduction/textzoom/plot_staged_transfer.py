"""Static export of the locked C comparison; plotting only, no inference."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parents[2]/'reproduction/results/textzoom/staged-transfer'
a=json.loads((base/'analysis.json').read_text());assert a['status']=='complete'
rows=a['aggregate'];x=np.arange(len(rows));fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
means=[r['last_cer_percent_mean'] for r in rows];sd=[r['last_cer_percent_std'] for r in rows]
axes[0].bar(x,means,yerr=sd,capsize=4,color=['#82969e','#247d83','#8db7ba','#dba554','#bc6d69'],width=.65)
for i,m in enumerate(means):axes[0].text(i,m+sd[i]+.15,f'{m:.3f}',ha='center',fontsize=9)
axes[0].set_xticks(x,[r['code'] for r in rows],rotation=20);axes[0].set_ylabel('Last CER (%) — lower is better');axes[0].set_ylim(0,max(means)+max(sd)+2);axes[0].set_title('Mean ± seed SD (n = 5)')
contrasts=a['comparisons'][:3]
for i,r in enumerate(contrasts):
 values=np.asarray(r['cer_per_seed_pp']);axes[1].scatter(np.full(5,i)+np.linspace(-.08,.08,5),values,s=27,color='#247d83',alpha=.8)
 lo,hi=r['crossed_seed_image_ci95']['cer'];mean=r['cer_improvement_pp']
 axes[1].errorbar(i+.16,mean,yerr=[[mean-lo],[hi-mean]],fmt='D',color='#aa4f48',capsize=4,markersize=5)
axes[1].axhline(0,color='#555',linewidth=1,linestyle='--');axes[1].set_xticks(range(3),['Relay vs '+r['baseline'] for r in contrasts],rotation=20);axes[1].set_ylabel('CER improvement (pp) — positive is better');axes[1].set_title('Paired seeds; diamond = mean + crossed 95% CI')
for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('C: staged transfer — reused TextZoom dev / actual LR / fixed Last',fontsize=12)
fig.savefig(base/'C-staged-transfer.png',dpi=220);fig.savefig(base/'C-staged-transfer.svg')
svg=base/'C-staged-transfer.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
print('Saved C-staged-transfer.png and .svg')
