import torch
from .policy import Reliability


def main():
    rows=[dict(sample_id='a',correlation_after=.5),dict(sample_id='b',correlation_after=.9)]
    fixed,adaptive=(Reliability(rows,m) for m in ('fixed','adaptive'))
    assert fixed.weights(['a','b'])==adaptive.weights(['a','b'])
    p=torch.tensor([.1,.2],requires_grad=True);w=torch.tensor(fixed.weights(['a','b']))
    loss=(p*w).sum()/w.sum();loss.backward()
    assert torch.allclose(p.grad,w/w.sum())
    adaptive.observe(['a','b'],[.1,.3],[True,True])
    assert adaptive.weights(['a','b'])==fixed.weights(['a','b']), 'Weights must be lagged'
    adaptive.finish_epoch();w=adaptive.weights(['a','b'])
    assert w[0]/.5>w[1]/.9 and all(0<v<=1 for v in w)
    old=w;copy=Reliability(rows,'adaptive');copy.load_state_dict(adaptive.state_dict());assert copy.weights(['a','b'])==old
    assert not torch.tensor(w).requires_grad
    print('PASS: first epoch matched, lagged detached weighting, normalized gradient, finite bounded weights, resume state')

if __name__=='__main__':main()
