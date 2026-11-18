"""Measure the effect of LR-only stem BN moments on fixed dual-view checkpoints."""
import argparse
import json

import numpy as np
import torch
from torch import nn
from reproduction.analysis.blank_audit.core import score, metrics
from reproduction.analysis.blank_audit.infer import batches, write_predictions
from reproduction.analysis.blank_audit.registry import sample_records
from reproduction.common import ROOT
from reproduction.textzoom.aligned.components import official_components
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.textzoom.evaluate import decode_logits

OUT = ROOT/'reproduction/results/textzoom/dual-bn-review'
RUNS = ROOT/'reproduction/runs/textzoom-domain'
REF = ROOT/'reproduction/results/textzoom/dual-count-test'
SEEDS = (42,43,44)


def prepare():
    train = sample_records('train')
    indexes = np.random.default_rng(42).choice(len(train),2048,replace=False)
    chosen = sorted([train[i] for i in indexes],key=lambda r:r['sample_id'])
    save(OUT/'calibration.json',chosen)
    save(OUT/'protocol.json',dict(seeds=SEEDS,calibration_sha256=sha(OUT/'calibration.json'),
         fit='global LR-only train moments, sequentially for each stem BatchNorm; no gradient',
         baseline='Domain-H fixed epoch30 Last',eval=['Dev837','TextZoom Test4373'],
         checkpoints={str(seed):sha(RUNS/f'Domain-H-seed{seed}/last.pth') for seed in SEEDS},
         test_manifest_sha256=sha(REF/'test-manifest.json')))


@torch.inference_mode()
def calibrate(model, groups):
    stem = model.encoder.pope
    layers = [m for m in stem.modules() if isinstance(m,nn.BatchNorm2d)]
    assert len(layers)==2
    changes=[]
    for bn in layers:
        total = torch.zeros_like(bn.running_mean,dtype=torch.float64)
        squares = torch.zeros_like(total)
        pixels = 0
        def collect(module, inputs):
            nonlocal pixels
            x=inputs[0].double()
            total.add_(x.sum((0,2,3)))
            squares.add_(x.square().sum((0,2,3)))
            pixels += x.shape[0]*x.shape[2]*x.shape[3]
        h=bn.register_forward_pre_hook(collect)
        try:
            for _,x in groups:
                stem(x.cuda())
        finally:
            h.remove()
        mean=total/pixels
        var=(squares/pixels-mean.square()).clamp_min(0)
        changes.append(dict(mean_rms=float((mean-bn.running_mean).square().mean().sqrt()),
                            log_std_rms=float((.5*(var+bn.eps).log()-.5*(bn.running_var+bn.eps).log()).square().mean().sqrt())))
        bn.running_mean.copy_(mean)
        bn.running_var.copy_(var)
    return changes


@torch.inference_mode()
def evaluate(model, decoder, records, dataset):
    result=[]
    for rows,x in batches(records,dataset):
        logits=model(x.cuda())
        assert torch.isfinite(logits).all()
        result.extend(score(r['sample_id'],r['ground_truth'],p)
                      for r,p in zip(rows,decode_logits(logits,decoder.character),strict=True))
    result.sort(key=lambda r:r['sample_id'])
    assert len(result)==len({r['sample_id'] for r in result})==len(records)
    return result


def run(seed):
    p=read(OUT/'protocol.json')
    path=RUNS/f'Domain-H-seed{seed}'
    assert sha(path/'last.pth')==p['checkpoints'][str(seed)]
    assert sha(OUT/'calibration.json')==p['calibration_sha256']
    assert sha(REF/'test-manifest.json')==p['test_manifest_sha256']
    model,_,decoder,_=official_components()
    state=torch.load(path/'last.pth',map_location='cpu',weights_only=False)
    assert state['epoch']==30 and state['global_step']==3900
    model.load_state_dict(state['state_dict'],strict=True)
    del state
    model.cuda().eval()
    changes=calibrate(model,batches(read(OUT/'calibration.json'),'train'))
    report={}
    for ds,records,original in [
        ('dev',sample_records('dev'),path/'last-dev-predictions.jsonl'),
        ('test',read(REF/'test-manifest.json'),REF/'predictions'/f'双路原头-seed{seed}.jsonl'),
    ]:
        rows=evaluate(model,decoder,records,ds)
        previous=sorted((score(r['sample_id'],r['ground_truth'],r['prediction']) for r in
                         map(json.loads,original.read_text().splitlines())),key=lambda r:r['sample_id'])
        assert [(r['sample_id'],r['ground_truth']) for r in rows]==[(r['sample_id'],r['ground_truth']) for r in previous]
        a,b=metrics(rows),metrics(previous)
        write_predictions(OUT/f'{ds}-seed{seed}.jsonl',rows)
        report[ds]=dict(calibrated=a,original=b,delta={key:a[key]-b[key] for key in
                        ('accuracy','cer','deletions','substitutions','insertions')})
    save(OUT/f'seed{seed}.json',dict(bn_moment_changes=changes,**report))
    print(seed,report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--seed',type=int,choices=SEEDS)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
    else:
        run(args.seed)
