"""Check C's tag sensitivity on independent training images before the 5k Dev probe."""
from collections import defaultdict
from io import BytesIO
import json
import sqlite3
import lmdb
import torch
from PIL import Image
from protocol import OUT,ROOT,SVTR,digest,save
from infer import load,image_tensor,record
from diagnostics import darken
from analyze import paired


def main():
    manifest=OUT/'valid.json'
    dev=json.loads(manifest.read_text())
    excluded={r['pixel_sha256'] for r in dev['records']}
    db=sqlite3.connect('file:/study/assets/split-census/population.sqlite?mode=ro',uri=True)
    # Reverse the fixed within-stratum shuffle order to take independent training-side examples.
    # Balance brightness here for diagnostic power; Dev retains its natural proportions.
    groups=defaultdict(list)
    for pixel,src,idx,gt,tag in db.execute('select pixel,src,idx,gt,tags from pop where conflict=0 order by rank desc'):
        b=tag.split('/')[1]
        if pixel not in excluded and len(groups[b])<128:
            groups[b].append((pixel,src,idx,gt,tag))
        if sum(map(len,groups.values()))==384:
            break
    db.close()
    model,_,post=load('svtr','cpu')
    envs={p.name:lmdb.open(str(p),readonly=True,lock=False) for p in sorted((SVTR/'data/Union14M-L-LMDB-Filtered').glob('filter_train_*'))}
    rows=[]
    for group in groups.values():
        for pixel,src,idx,gt,tags in group:
            with envs[src].begin() as tx:
                data=tx.get(f'image-{idx:09d}'.encode())
            pic=Image.open(BytesIO(data)).convert('RGB')
            readings=[]
            for k in (1,20):
                frame=pic if k==1 else darken(pic,k,int(pixel[:8],16)+k)
                pred,conf=post(model(image_tensor(frame,'svtr',12)[None]))[0]
                readings.append(record(f'{src}/{idx}',gt,pred,conf,k=k))
            rows.append(dict(id=f'{src}/{idx}',pixel=pixel,tags=tags,paired=readings))
    assert len({r['pixel'] for r in rows})==384
    result={}
    for i,key in enumerate(('difficulty','brightness','illumination_spread','contrast','native_height')):
        result[key]={}
        for v in sorted({r['tags'].split('/')[i] for r in rows}):
            subset=[r['paired'] for r in rows if r['tags'].split('/')[i]==v]
            result[key][v]=paired([a['correct'] for a,b in subset],[b['correct'] for a,b in subset])
    out=OUT/'training-tag-sensitivity'
    out.mkdir(exist_ok=True)
    f=out/'predictions.jsonl'
    f.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    save(out/'result.json',dict(n=384,device='cpu',split='training only, disjoint from 5k Dev',
        sampling='128 per brightness group, other tag distributions conditional on sampling',
        intervention='paired clean vs dark-v1 k20',difference='dark minus clean, pp',
        results=result,checkpoint_sha256=digest(SVTR/'weights/base/best.pth'),config_sha256=digest(SVTR/'weights/base/config.yml'),
        dev_sha256=digest(manifest),script_sha256=digest(__file__),predictions_sha256=digest(f)))


if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.inference_mode():
        main()
