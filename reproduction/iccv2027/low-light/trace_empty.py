"""Localize the archived empty CTC decode on the first frozen Dev example."""
import json
import torch
from dark_probe import example
from infer import load
from protocol import OUT,save

with torch.inference_mode():
    m,_,decode=load('svtr','cuda')
    baseline=json.loads((OUT/'dark-probe/result.json').read_text())
    row=json.loads((OUT/'valid.json').read_text())['records'][0]
    norms={n:x for n,x in m.encoder.named_modules() if isinstance(x,torch.nn.LayerNorm)}
    default={n:x.eps for n,x in norms.items()}
    names=list(norms); last=names[-((len(names)+2)//3):]
    x=example(row,1).cuda()
    def test(selected,trace=False):
        for n,layer in norms.items():
            layer.eps=baseline['layer_stats'][n]['clean_sigma']['p10']**2 if n in selected else default[n]
        activations={}
        def observe(name):
            def hook(_m,_args,out):
                t=out[0] if isinstance(out,tuple) else out
                if torch.is_tensor(t):
                    activations[name]=[float(t.min()),float(t.max()),int(t.isnan().sum()),int(t.isinf().sum())]
            return hook
        hooks=[layer.register_forward_hook(observe(n)) for n,layer in m.named_modules() if n] if trace else []
        probs=m(x)
        for h in hooks:h.remove()
        ids=probs.argmax(-1)
        return dict(pred=decode(probs)[0][0],blank_frames=int((ids==0).sum()),frames=ids.numel(),
                    mean_blank_probability=float(probs[:,:,0].mean()),layers=activations)
    result={key:test(seq,True) for key,seq in [('default',[]),('last',last),('all',names)]}
    result['single']={n:test([n]) for n in last}
    result['prefix']={n:test(last[:i+1]) for i,n in enumerate(last)}
    result['restore_one']={n:test([k for k in last if k!=n]) for n in last}
    save(OUT/'trace-empty.json',dict(id=row['id'],gt=row['gt'],setting='p10',data=result))
