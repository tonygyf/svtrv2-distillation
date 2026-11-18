"""Frozen five-fold partition of the full eligible TextZoom training pool."""
import hashlib
from collections import defaultdict
import numpy as np
from PIL import Image
from reproduction.common import ROOT
from reproduction.textzoom.data import image, normalize
from reproduction.textzoom.e3_pilot import read, save, sha

OUT=ROOT/'reproduction/results/textzoom/oof-20261118'
SEEDS=(42,43,44,123,2024)


def key(source,row):
    return f"{source}/{row['index']:09d}"


def main():
    audit=ROOT/'reproduction/results/textzoom/data-audit.json'
    data=read(audit)['splits']
    rows=[(source,row) for source in ('train1','train2') for row in data[source]
          if row['partition'] in ('train','dev')]
    parents=list(range(len(rows)))
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:
            parents[max(a,b)]=min(a,b)
    exact={}
    buckets=defaultdict(list)
    for i,(source,row) in enumerate(rows):
        signature=normalize(row['word'])
        for view in ('lr','hr'):
            im=image(source,row['index'],view)
            decoded=(im.size,hashlib.sha256(im.tobytes()).hexdigest())
            union(i,exact.setdefault(decoded,i))
            tiny=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
            bits=np.packbits((tiny[:,1:]>tiny[:,:-1]).ravel())
            code=int.from_bytes(bits.tobytes(),'big')
            if not signature or code in (0,(1<<64)-1):
                continue
            # Five buckets guarantee a candidate match for a Hamming radius of four.
            candidates=set()
            for j in range(5):
                bucket=buckets[(signature,view,j,(code>>(13*j))&8191)]
                candidates.update(bucket)
                bucket.append((i,code))
            for previous,other in candidates:
                if (code^other).bit_count()<=4:
                    union(i,previous)
    groups=defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    rng=np.random.default_rng(1811)
    order=[members for members in groups.values()]
    rng.shuffle(order)
    order.sort(key=len,reverse=True)
    counts=[0]*5
    records=[]
    for group,members in enumerate(order):
        fold=counts.index(min(counts))
        counts[fold]+=len(members)
        for i in members:
            source,row=rows[i]
            records.append(dict(sample_id=key(source,row),group=group,fold=fold))
    assert len(records)==len({r['sample_id'] for r in records})==17359
    save(OUT/'folds.json',dict(counts=counts,records=sorted(records,key=lambda x:x['sample_id']),
         data_audit_sha256=sha(audit),grouping='Exact decoded RGB across views, plus same-normalized-transcript per-view dHash Hamming radius 4. Scene IDs unavailable.'))
    print(counts,'groups',len(groups),'non-singleton',sum(len(x)>1 for x in groups.values()),flush=True)


if __name__=='__main__':
    main()
