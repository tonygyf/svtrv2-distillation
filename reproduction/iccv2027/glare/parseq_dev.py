import argparse
import inspect
import json
import sys
from pathlib import Path
from PIL import Image
import torch
from torchvision.transforms import functional as TF,InterpolationMode
from protocol import OUT,ROOT,SEED,digest,save,stats
from infer import record

repo=ROOT/'assets/parseq'
sys.path.insert(0,str(repo))
sys.path.insert(0,str(Path('/opt/iccv/parseq') if Path('/opt/iccv/parseq').is_dir() else ROOT/'assets/parseq-deps'))
from strhub.data.utils import Tokenizer
from strhub.models.parseq.model import PARSeq
from strhub.models.utils import _get_config


def evaluate(device,limit,context_probe=False):
    config=_get_config('parseq')
    tok=Tokenizer(config['charset_train'])
    keys=inspect.signature(PARSeq).parameters
    model=PARSeq(num_tokens=len(tok),**{k:config[k] for k in keys if k!='num_tokens'})
    path=ROOT/'assets/parseq-bb5792a6.pt'
    sha=digest(path)
    assert sha.startswith('bb5792a6')
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    model.eval().to(device)
    manifest=OUT/'glare.json'
    items=json.loads(manifest.read_text())['records']
    rows=[]
    for r in items[:limit] if limit else items:
        p=ROOT/r['file']
        assert digest(p)==r['sha256']
        with Image.open(p) as im:
            pic=TF.resize(im.convert('RGB'),config['img_size'],InterpolationMode.BICUBIC)
        x=TF.normalize(TF.to_tensor(pic),[.5]*3,[.5]*3)[None].to(device)
        if context_probe:
            model.refine_iters=0
            model.decode_ar=True
            ar_words,_=tok.decode(model(tok,x).softmax(-1))
            model.decode_ar=False
        words,confidence=tok.decode(model(tok,x).softmax(-1))
        rows.append(record(r['id'],r['gt'],words[0],confidence[0].mean().item(),pair_id=r['pair_id'],
                           severity=r['severity'],bucket=r['bucket'],scene=r['scene']))
        if context_probe:
            rows[-1]['ar_correct']=record(r['id'],r['gt'],ar_words[0],0)['correct']
            rows[-1]['ar_pred']=ar_words[0]
    out=OUT/('smoke' if limit else '')/('glare-context' if context_probe else 'glare-parseq')
    out.mkdir(parents=True,exist_ok=True)
    f=out/'predictions.jsonl'
    with f.open('w') as stream:
        for r in rows:
            stream.write(json.dumps(r,ensure_ascii=False)+'\n')
    save(out/'result.json',dict(**stats(rows),model='PARSeq',seed=SEED,split='glare-dev',
          sha256=sha,manifest_sha256=digest(manifest),predictions_sha256=digest(f),script_sha256=digest(__file__),
          configs={p:digest(repo/'configs'/p) for p in ['main.yaml','experiment/parseq.yaml','charset/94_full.yaml','model/parseq.yaml']}))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('suite',choices=['glare'])
    cli.add_argument('--device',default='cuda')
    cli.add_argument('--limit',type=int,default=0)
    cli.add_argument('--context-probe',action='store_true')
    args=cli.parse_args()
    with torch.inference_mode():
        evaluate(args.device,args.limit,args.context_probe)
