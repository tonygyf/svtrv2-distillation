"""D L0 only. Error labels always refer to the same released semi-AR prediction."""
import argparse
import itertools
import json
import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein
from sklearn.metrics import roc_auc_score
import torch
from diagnostics import darken
from infer import finish,image_tensor,load,record
from protocol import ROOT,OUT,SVTR,digest,norm


def inputs(domain):
    if domain=='textzoom':
        from reproduction.textzoom.data import Pairs,image
        rows=Pairs('dev').items
        assert len(rows)==837
        for split,row in rows:
            assert split in ('train1','train2')
            yield f"{split}/{row['index']}",row['word'],image(split,row['index'],'lr')
    else:
        manifest=OUT/('glare.json' if domain=='glare' else 'valid.json')
        for r in json.loads(manifest.read_text())['records']:
            if domain=='glare' and not r['severity']:
                continue
            path=ROOT/r['file']
            assert digest(path)==r['sha256']
            with Image.open(path) as im:
                pic=im.convert('RGB')
            if domain=='dark':
                pic=darken(pic,20,int(r['pixel_sha256'][:8],16)+20)
            yield r['id'],r['gt'],pic


def risk_summary(errors,scores):
    y=np.array(errors,dtype=float)
    scores=np.array(scores)
    if np.all(y==y[0]):
        return dict(auroc=None,aurc=None)
    # Sweep from low predicted risk to high. Average risk over ties.
    order=np.argsort(scores,kind='stable')
    y,scores=y[order],scores[order]
    parts=np.split(y,np.where(np.diff(scores)!=0)[0]+1)
    expected=np.concatenate([np.full(len(p),p.mean()) for p in parts])
    return dict(auroc=float(roc_auc_score(y,scores)),aurc=float(np.mean(np.cumsum(expected)/np.arange(1,len(y)+1))))


def probe(domain,device):
    model,cfg,post=load('mdiff',device)
    decoder=model.decoder
    assert decoder.semiar and decoder.sampler_step==3
    modes={'semi_ar':decoder.forward_semi_autoregressive_decoding,'parallel':decoder.forward_parallel_decoding,
           'low_conf':decoder.forward_low_confidence_decoding}
    rows=[]
    for sid,gt,pic in inputs(domain):
        features=model.encoder(image_tensor(pic,'mdiff',cfg['Eval']['loader']['max_ratio'])[None].to(device))
        outputs={m:fn(features).float() for m,fn in modes.items()}
        words={m:post(v)[0][0] for m,v in outputs.items()}
        # Include EOS when present. A post-EOS padding distribution has no meaning.
        probs={}
        for m,values in outputs.items():
            p=values[0].clamp_min(1e-9)
            assert torch.isfinite(p).all() and torch.allclose(p.sum(-1),torch.ones_like(p[:,0]),atol=1e-4)
            eos=torch.where(p.argmax(-1)==0)[0]
            probs[m]=p[:int(eos[0])+1] if len(eos) else p
        p=probs['semi_ar']
        top=p.max(-1).values
        risks=dict(negative_log_sequence=float(-top.log().sum()),one_minus_min=float(1-top.min()),
                   mean_entropy=float(-(p*p.log()).sum(-1).mean()))
        ds,ks=[],[]
        for m,n in itertools.combinations(modes,2):
            a,b=norm(words[m]),norm(words[n])
            ds.append(Levenshtein.distance(a,b)/max(1,len(a),len(b)))
            length=min(len(probs[m]),len(probs[n]))
            a,b=probs[m][:length],probs[n][:length]
            ks.append(float(.5*((a-b)*(a.log()-b.log())).sum(-1).mean()))
        risks.update(pair_ned=float(np.mean(ds)),pair_kl=float(np.mean(ks)))
        rows.append(record(sid,gt,words['semi_ar'],float(top.mean()),modes=words,risks=risks))
    assert len(set(r['id'] for r in rows))==len(rows)
    metrics={k:risk_summary([not r['correct'] for r in rows],[r['risks'][k] for r in rows]) for k in risks}
    best=max(metrics[k]['auroc'] for k in ('negative_log_sequence','one_minus_min','mean_entropy'))
    delta=metrics['pair_ned']['auroc']-best
    manifest=(SVTR/'reproduction/results/textzoom/data-audit.json' if domain=='textzoom'
              else OUT/('glare.json' if domain=='glare' else 'valid.json'))
    finish('disagreement-'+domain,rows,dict(metrics=metrics,primary='pair_ned',delta_auroc=delta,
           domain_threshold_met=delta>=.05,source_sha256=digest(manifest),analysis_sha256=digest(__file__)),
           'mdiff',device,domain+'-dev')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('domain',choices=('textzoom','glare','dark'))
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=cli.parse_args()
    with torch.inference_mode():
        probe(args.domain,args.device)
