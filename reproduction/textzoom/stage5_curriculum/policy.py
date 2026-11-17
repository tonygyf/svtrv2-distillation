"""Exact quotas within geometry/word-length strata, using train feedback only."""
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from reproduction.textzoom.aligned.components import OfficialPairs,collate

POLICIES=('random','static','dynamic')
WARMUP=5


class Allocation:
    def __init__(self,items,buckets,seed,policy):
        assert policy in POLICIES
        self.seed,self.policy=seed,policy
        self.ids=[f"{s}/{r['index']:09d}" for s,r in items]
        self.index={k:i for i,k in enumerate(self.ids)}
        self.lengths=np.array([len(r['train_label']) for _,r in items])
        self.scores=np.full(len(items),np.nan);self.static_scores=None
        self.levels=np.zeros(len(items),np.int64)
        self.groups=[]
        for _,indices in sorted(buckets.items()):
            for length_group in (0,1,2):
                members=[i for i in indices if min(2,(self.lengths[i]-1)//4)==length_group]
                if members:self.groups.append(np.array(members))

    def plan(self,epoch):
        rng=np.random.default_rng(self.seed+epoch*1000003)
        if epoch>WARMUP:
            assert np.isfinite(self.scores).all()
            if self.static_scores is None:self.static_scores=self.scores.copy()
        for indices in self.groups:
            # Quotas are identical for every policy, including small-stratum remainders.
            levels=np.sort(np.arange(len(indices))%3)[::-1]
            if epoch<=WARMUP or self.policy=='random':order=rng.permutation(indices)
            else:
                score=self.static_scores if self.policy=='static' else self.scores
                # Easier observed examples receive stronger perturbations.
                order=indices[np.lexsort((indices,score[indices]))]
            self.levels[order]=levels
        return self.levels.copy()

    def observe(self,ids,losses):
        for key,loss in zip(ids,losses):
            i=self.index[key];v=float(loss)/max(1,self.lengths[i])
            assert np.isfinite(v)
            self.scores[i]=v if np.isnan(self.scores[i]) else .7*self.scores[i]+.3*v

    def state_dict(self):return dict(scores=self.scores,static_scores=self.static_scores)
    def load_state_dict(self,state):self.scores=state['scores'];self.static_scores=state['static_scores']


def degrade(x,level,seed):
    if level==0:return x
    scale,sigma={1:(.85,.01),2:(.65,.025)}[int(level)]
    h,w=x.shape[-2:]
    y=F.interpolate(x[None],(max(2,round(h*scale)),max(2,round(w*scale))),mode='bilinear',align_corners=False)
    y=F.interpolate(y,(h,w),mode='bilinear',align_corners=False)[0]
    generator=torch.Generator().manual_seed(seed)
    y=y+torch.randn(x.shape,generator=generator,dtype=x.dtype)*sigma*2
    return y.clamp(-1,1)


class CurriculumPairs(OfficialPairs):
    def __init__(self,seed=42):
        super().__init__('train',seed=seed);self.levels=np.zeros(len(self),np.int64)
    def __getitem__(self,index):
        row=super().__getitem__(index);level=int(self.levels[index])
        row['lr']=degrade(row['lr'],level,(self.seed*1000003+self.epoch*200003+index)%2**32)
        row['severity']=level;return row


def curriculum_collate(rows):
    result=collate(rows);index={r['id']:r for r in rows}
    for group in result:group['severity']=[index[k]['severity'] for k in group['id']]
    return result
