"""Standalone scientific plot from fixed diagnostic arrays; no example cherry-picking."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
def main():
    p=ROOT/'reproduction/results/textzoom/agrd-diagnostics';d=np.load(p/'examples.npz');fig,axes=plt.subplots(6,6,figsize=(16,10),constrained_layout=True)
    max_r=max(d['raw_norm'].max(),d['aligned_norm'].max())
    for i in range(6):
        for j,key in enumerate(['lr','hr','mask','raw_norm','aligned_norm','dx']):
            ax=axes[i,j];v=d[key][i]
            if key in ['lr','hr']:ax.imshow(np.clip((v.transpose(1,2,0)+1)/2,0,1))
            else:ax.imshow(v,aspect='auto',cmap='coolwarm' if key=='dx' else 'magma',vmin=-2 if key=='dx' else 0,vmax=2 if key=='dx' else 1 if key=='mask' else max_r)
            ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(['LR','HR','CTC sensitivity (mean)','Raw residual RMS','Matched residual RMS','Match dx (grid units)'][j],fontsize=10)
            if j==0:ax.set_ylabel(str(d['words'][i]),fontsize=10)
    fig.suptitle('Fixed first six development examples; sensitivity is not glyph ground truth',fontsize=13)
    fig.savefig(p/'examples.png',dpi=170);fig.savefig(p/'examples.svg');plt.close(fig)
    svg=p/'examples.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
if __name__=='__main__':main()
