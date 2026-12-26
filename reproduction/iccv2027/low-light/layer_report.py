import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def render():
    root=Path(json.loads(Path(__file__).with_name('evidence.json').read_text())['archive'])
    data=json.loads((root/'dark-probe/result.json').read_text())['layer_stats']
    out=root/'analysis'
    records=[];lines=[]
    for name,v in data.items():
        if '.blocks.' not in name:continue
        _,stage,_,block,norm=name.split('.')
        kind='conv' if int(stage)==0 or (int(stage)==1 and int(block)<2) else 'attention'
        for k,row in v['levels'].items():
            q=row['cos_by_sigma_quartile']
            records.append([name,kind,k,v['clean_sigma']['p10'],v['clean_sigma']['p25'],v['clean_sigma']['p50'],row['median_sigma'],*q,all(a<b for a,b in zip(q,q[1:]))])
        lines.append((name,kind,v))
    with (out/'layer-quartiles.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['layer','mixer','k','clean_p10','clean_p25','clean_p50','median_sigma','cos_q1','cos_q2','cos_q3','cos_q4','strictly_increasing']);w.writerows(records)
    fig,axes=plt.subplots(1,2,figsize=(11,8),layout='constrained')
    for ax,norm in zip(axes,['norm1','norm2']):
        g=[(n.split('.')[1]+'.'+n.split('.')[3]+' '+kind,v) for n,kind,v in lines if n.endswith(norm)]
        values=np.array([[v['levels'][k]['cos_by_sigma_quartile'][-1]-v['levels'][k]['cos_by_sigma_quartile'][0] for k in ['4','8','20','50']] for _,v in g])
        im=ax.imshow(values,cmap='RdBu_r',vmin=-.24,vmax=.24,aspect='auto')
        ax.set_yticks(range(len(g)),[n for n,v in g]);ax.set_xticks(range(4),['4','8','20','50']);ax.set_title('Post-mixer LN' if norm=='norm1' else 'Post-MLP LN');ax.set_xlabel('Darkening factor k')
    fig.colorbar(im,ax=axes,label='Cosine similarity Q4 minus Q1')
    fig.savefig(out/'layer-quartiles.svg')
    print([(k,n,sum(r[-1] for r in records if r[0].endswith(n) and r[2]==k)) for k in ['4','20'] for n in ['norm1','norm2']])
if __name__=='__main__':render()
