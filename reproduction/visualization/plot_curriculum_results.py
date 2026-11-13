"""Export the two completed evaluations as separate scientific figures."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
NAMES={'Official-tiny':'Published Tiny','Official-base':'Published Base','Aligned-E1':'LR supervised',
       'Domain-L':'Double LR','StageAux-S1':'HR-MR-LR','Order-Reverse':'LR-MR-HR','End-HMH':'HR-MR-HR',
       'AQ-Rank':'Adaptive quality','AQ-Shuffle':'Matched shuffle','KD-Reverse-Base':'Reverse + Base KD',
       'KD-Reverse-Tiny':'Reverse + Tiny KD','KD-HMH-Base':'HMH + Base KD','KD-S1-Base':'S1 + Base KD'}


def plot(path,estr=False):
    data=json.loads(path.read_text());assert data['status']=='complete'
    rows=data['summary'] if estr else data['summary']['last']
    fig,axes=plt.subplots(1,2,figsize=(15,6),layout='constrained')
    x=np.arange(len(rows));labels=[NAMES[r['code']] for r in rows]
    for ax,key,title in zip(axes,['accuracy','cer'],['Word accuracy (%) ↑','CER (%) ↓']):
        values=[r[key+'_mean'] for r in rows];errors=[r[key+'_std'] or 0 for r in rows]
        ax.bar(x,values,yerr=errors,capsize=3,color=['#287e83' if not r['code'].startswith('KD-') else '#bd6b30' for r in rows])
        ax.set_xticks(x,labels,rotation=45,ha='right');ax.set_title(title)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        for i,value in enumerate(values):ax.text(i,value+errors[i]+max(values)*.015,f'{value:.2f}',ha='center',fontsize=8)
        ax.set_ylim(0,max(v+e for v,e in zip(values,errors))*1.15 if max(values)>0 else 1)
    title='ESTR real-nighttime crops (n=60)' if estr else 'TextZoom reused Dev837, fixed epoch-30 Last (3 paired seeds)'
    fig.suptitle(title+'\nError bars: seed SD; not confidence intervals',fontsize=13)
    target=path.parent/'model-comparison'
    for suffix in ['png','pdf','svg']:fig.savefig(target.with_suffix('.'+suffix),dpi=180)
    plt.close(fig)
    print(target,flush=True)


if __name__=='__main__':
    estr=ROOT/'reproduction/results/estr/fixed-20261113/comparison.json'
    curriculum=ROOT/'reproduction/results/textzoom/base-curriculum/comparison.json'
    if estr.exists():plot(estr,True)
    if curriculum.exists():plot(curriculum)
