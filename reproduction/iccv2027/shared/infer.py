"""Week-one frozen release models. Common is an explicitly registered calibration."""
import argparse
import io
import json
import logging
import math
import random
from copy import deepcopy
from collections import defaultdict

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.transforms import functional as TF, InterpolationMode
from openrec.modeling import build_model
from openrec.postprocess import build_post_process
from openrec.preprocess.resize import SliceResize, LongResize
from reproduction.common import ctc_model, seed_everything
from tools.data import build_dataloader
from protocol import BASE, OUT, ROOT, SEED, SMTR, SVTR, digest, norm, repeats, save, score, stats

PRETRAIN = {'svtr': SVTR/'weights/base','mdiff': ROOT/'assets/mdiff4str_base',
            **{m:SMTR/f'artifacts/assets/{m}' for m in ['smtr','ctc']}}
COMMON = ['IC13_857','SVT','IIIT5k','IC15_1811','SVTP','CUTE80']
EXPECTED = [857,647,3000,1811,645,288]


def load(name, device):
    base = PRETRAIN[name]
    if name=='svtr':
        model,cfg,post = ctc_model('base',base/'best.pth')
    else:
        cfg = yaml.safe_load((base/'config.yml').read_text())
        post = build_post_process(deepcopy(cfg['PostProcess']),deepcopy(cfg['Global']))
        arch = deepcopy(cfg['Architecture'])
        arch['Decoder']['out_channels'] = post.get_character_num()
        model = build_model(arch)
        states = torch.load(base/'best.pth',map_location='cpu',weights_only=True)
        model.load_state_dict(states.get('state_dict',states),strict=True)
    cfg['Global']['distributed'] = False
    return model.eval().to(device), cfg, post


def record(sid,gt,pred,confidence,**fields):
    return dict(id=sid,gt=gt,pred=pred,confidence=float(confidence) if math.isfinite(confidence) else None,
                **score(gt,pred),**fields)


def common(name,model,cfg,post,device):
    assert name in ('svtr','mdiff')
    reference = [99.2,98.3,99.1,91.6,97.1,98.6] if name=='mdiff' else [
        float(v) for v in (SVTR/'weights/base/svtrv2_smtr_gtc_rctc.csv').read_text().splitlines()[0].split(',')[:6]]
    rows,groups = [],{}
    for dataset,expected,ref in zip(COMMON,EXPECTED,reference,strict=True):
        local = deepcopy(cfg)
        local['Eval']['dataset'].update(name='RatioDataSetTVResizeTest',data_dir_list=[str(SVTR/'data/evaluation'/dataset)])
        local['Eval']['loader'].update(num_workers=0,shuffle=False,drop_last=False)
        loader = build_dataloader(local,'Eval',logging.getLogger('w1'))
        assert len(loader.dataset)==expected
        group = []
        # OpenOCR __getitem__ can substitute a random ID when label encoding fails.
        # Read the original record and call its official image resizer directly.
        ds=loader.dataset
        for indices in loader.batch_sampler:
            inputs,labels=[],[]
            for _,_,idx,ratio in indices:
                shard,fid=map(int,ds.data_idx_order_list[idx])
                txn=ds.lmdb_sets[shard]['txn']
                gt=txn.get(f'label-{fid:09d}'.encode()).decode()
                with Image.open(io.BytesIO(txn.get(f'image-{fid:09d}'.encode()))) as im:
                    tensor=ds.resize_norm_img({'image':im.convert('RGB')},int(ratio),padding=False)
                assert tensor is not None,(dataset,fid)
                inputs.append(tensor['image'])
                labels.append((fid,gt))
            decoded=post(model(torch.stack(inputs).to(device)))
            for (pred,conf),(fid,gt) in zip(decoded,labels,strict=True):
                group.append(record(f'{dataset}/{fid}',gt,pred,conf,subset=dataset))
        assert len({r['id'] for r in group})==len(group)==expected
        s = stats(group)
        groups[dataset] = dict(**s,reference_pp=ref,delta_pp=100*s['correct']-ref)
        rows.extend(group)
        print(dataset,groups[dataset],flush=True)
    avg = sum(g['correct'] for g in groups.values())*100/6
    reference_mean = 97.30 if name=='mdiff' else sum(reference)/6
    return rows, dict(groups=groups,macro_pp=avg,delta_pp=avg-reference_mean,
                      passed=abs(avg-reference_mean)<=.3,reference_macro_pp=reference_mean)


def image_tensor(image,name,cap):
    w,h = image.size
    ratio = min(cap,max(1,round(w/h)))
    if name in ('ctc','smtr'):
        data = LongResize(max_ratio=cap,padding=False)({'image':np.asarray(image)[:,:,::-1],'gen_ratio':ratio})
        return torch.from_numpy(data['image'].copy())
    width,height = [(64,64),(96,48),(112,40),(128,32)][ratio-1] if ratio<=4 else (ratio*32,32)
    pixels = TF.resize(image,(height,width),InterpolationMode.BICUBIC)
    return TF.normalize(TF.to_tensor(pixels),[.5]*3,[.5]*3)


def dataset_items(suite):
    if suite=='ltb':
        base = SMTR/'artifacts/ltb-dev'
        source = base/'manifest.json'
        rows = [dict(id=r['id'],gt=r['text'],file=str(base/r['file']),sha256=r['sha256'],
                     **repeats(norm(r['text']))) for r in json.loads(source.read_text())['samples']]
    else:
        source = OUT/(suite+'.json')
        rows = json.loads(source.read_text())['records']
    return source,rows


def dev(name,model,cfg,post,device,suite,limit):
    source,items = dataset_items(suite)
    rows = []
    ia = name=='smtr' and suite in ('ltb','pairs')
    if ia:
        from modules import guard_ia
        guard_ia(model.decoder)
        model.decoder.max_len,model.decoder.infer_aug = 203,True
    probe=None
    if name=='svtr' and suite=='glare':
        from glare_diag import GlareProbe
        probe=GlareProbe(model,items)
    cap = cfg['Eval']['loader'].get('max_ratio',12)
    for i,item in enumerate(items[:limit] if limit else items):
        path = ROOT/item['file']
        assert digest(path)==item['sha256']
        with Image.open(path) as im:
            image = im.convert('RGB')
        if ia:
            random.seed(42+i)
            data=SliceResize([3,32,128],padding=False,max_ratio=12)({'image':np.asarray(image)[:,:,::-1]})
            batch=torch.from_numpy(data['image'].copy())
        else:
            batch=image_tensor(image,name,cap)[None]
        raw = model(batch.to(device))
        pred,conf = post(raw)[0]
        result = record(item['id'],item['gt'],pred,conf,**{k:v for k,v in item.items()
                        if k not in ('id','gt','file','sha256')})
        if name=='svtr' and suite=='glare':
            probe.positions(raw,post,item,result)
            result['ctc_path'] = raw[0].argmax(-1).tolist()
            result['ctc_symbols'] = [post.character[t] for t in result['ctc_path']]
        rows.append(result)
    assert len({r['id'] for r in rows})==len(rows)
    return rows, dict(**stats(rows),manifest_sha256=digest(source),ia=ia,max_ratio=12 if ia else cap)


def finish(key,rows,summary,name,device,split,limit=0):
    folder = OUT/key
    folder.mkdir(exist_ok=True,parents=True)
    f = folder/'predictions.jsonl'
    tmp = f.with_suffix('.tmp')
    with tmp.open('w') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(f)
    cfg=PRETRAIN[name]/'config.yml'
    save(folder/'result.json',dict(model=name,split=split,sample_count=len(rows),seed=SEED,device=device,
        config_sha256=digest(cfg),checkpoint_sha256=digest(PRETRAIN[name]/'best.pth'),
        dictionary_sha256=digest(SVTR/'tools/utils/EN_symbol_dict.txt') if name != 'ctc' else 'builtin-36',
        code_sha256={p:digest(ROOT/p) for p in ('infer.py','protocol.py')},predictions_sha256=digest(f),
        limited=limit,**summary))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('suite',choices=['common','ltb','glare','pairs'])
    cli.add_argument('model',choices=PRETRAIN)
    cli.add_argument('--device',default='cuda')
    cli.add_argument('--limit',default=0,type=int)
    args=cli.parse_args()
    seed_everything(SEED)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model,cfg,post=load(args.model,args.device)
    with torch.inference_mode():
        if args.suite=='common':
            assert not args.limit
            rows,summary=common(args.model,model,cfg,post,args.device)
        else:
            rows,summary=dev(args.model,model,cfg,post,args.device,args.suite,args.limit)
    key=f'{args.suite}-{args.model}' if not args.limit else f'smoke/{args.suite}-{args.model}'
    finish(key,rows,summary,args.model,args.device,args.suite,args.limit)
