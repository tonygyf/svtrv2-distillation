import argparse
import json
from pathlib import Path
import torch
from dark_probe import example
from infer import load,finish,record
from protocol import OUT,ROOT,save,digest,stats

def run(device):
    here=Path(__file__).resolve().parent
    path=here/'rescan-protocol.json'
    spec=json.loads(path.read_text())
    assert digest(path)==(here/'rescan-protocol.sha256').read_text().split()[0]
    manifest=OUT/'valid.json'
    assert digest(manifest)==spec['manifest']
    ref=OUT/'dark-probe/predictions.jsonl'
    assert digest(ref)==spec['baseline_predictions']
    archived={(r['id'],r['k']):r for line in ref.open() if (r:=json.loads(line))['k'] in (1,20)}
    samples=json.loads(manifest.read_text())['records']
    smoke={r['id'] for r in [r for r in samples if all(archived[r['id'],k]['pred'] for k in (1,20))][:100]}
    model,_,decode=load('svtr',device)
    ln=model.encoder.get_submodule(spec['layer'])
    sigma=spec['sigma_clean']; original=ln.eps
    rows=[]; preflight=[]
    def evaluate(item,k,check):
        image=example(item,k).to(device)
        ln.eps=original
        base=model(image)
        if check:
            assert decode(base)[0][0]==archived[item['id'],k]['pred']
        for c in spec['c']:
            ln.eps=(c*sigma)**2
            probs=model(image)
            assert torch.isfinite(probs).all()
            word,conf=decode(probs)[0]
            if check:
                preflight.append(dict(id=item['id'],k=k,c=c,word=word,max_delta=float((base-probs).abs().max())))
            else:
                rows.append(record(item['id'],item['gt'],word,conf,k=k,c=c))
    for item in samples:
        if item['id'] in smoke:
            for k in (1,20):evaluate(item,k,True)
    save(OUT/'preflight.json',preflight)
    assert len(preflight)==800 and all(r['word'] and r['max_delta']>0 for r in preflight)
    for i,item in enumerate(samples):
        for k in (1,20):evaluate(item,k,False)
        if (i+1)%500==0:print(i+1,flush=True)
    scores={}
    passed=[]
    for c in spec['c']:
        scores[c]={}
        for k in (1,20):
            g=[r for r in rows if r['k']==k and r['c']==c]
            b=[archived[r['id'],k] for r in g]
            assert len(g)==5000
            count=sum(r['correct'] for r in g)-sum(r['correct'] for r in b)
            scores[c][k]=dict(**stats(g),baseline=stats(b),delta_pp=count/50,empty=sum(not r['pred'] for r in g))
        if scores[c][1]['delta_pp']>=-.2 and scores[c][20]['delta_pp']>=1:passed.append(c)
    finish('rescan-conv0',rows,dict(scores=scores,passing_c=passed,protocol_sha256=digest(path),code=digest(__file__)),
           'svtr',device,'U14M training-side 5000 Dev')
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--device',required=True)
    with torch.inference_mode():run(cli.parse_args().device)
