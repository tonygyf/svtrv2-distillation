import random
import numpy as np
import torch
from reproduction.textzoom.stage5_curriculum.policy import Allocation,degrade


def main():
    items=[('train1',dict(index=i+1,train_label='a'*(i%12+1))) for i in range(120)]
    buckets={(32,128):list(range(90)),(48,96):list(range(90,120))}
    controls=[Allocation(items,buckets,42,p) for p in ('random','static','dynamic')]
    for epoch in range(1,9):
        levels=[c.plan(epoch) for c in controls]
        if epoch<=5:assert all(np.array_equal(levels[0],x) for x in levels[1:])
        for group in controls[0].groups:
            assert all(np.array_equal(np.bincount(levels[0][group],minlength=3),np.bincount(v[group],minlength=3)) for v in levels[1:])
        for c in controls:c.observe(c.ids,np.arange(120)+1 if epoch<=5 else (120-np.arange(120))*100)
    assert not np.array_equal(levels[1],levels[2]),'Static and dynamic did not exercise score changes'
    x=torch.linspace(-1,1,3*32*128).reshape(3,32,128)
    ts=torch.get_rng_state();rs=random.getstate();ns=np.random.get_state()
    assert torch.equal(x,degrade(x,0,1))
    assert torch.equal(degrade(x,2,42),degrade(x,2,42))
    assert not torch.equal(degrade(x,1,42),degrade(x,2,42))
    assert torch.equal(ts,torch.get_rng_state()) and rs==random.getstate() and np.array_equal(ns[1],np.random.get_state()[1])
    print('Stage5 quota, warmup, deterministic degradation and RNG checks passed')

if __name__=='__main__':main()
