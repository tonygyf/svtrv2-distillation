"""Position-level B-H1 and last global mixer's B-H3 diagnostics for the frozen CTC baseline."""
import json
import cv2
import numpy as np
from pathlib import Path
import torch
from torch.nn import functional as F
from diagnostics import ctc_locations
from protocol import ROOT,norm,digest


class GlareProbe:
    def __init__(self,model,items):
        self.clean={r['pair_id']:ROOT/r['file'] for r in items if r['severity']==0}
        self.ann={a['id']:a for a in json.loads(Path('/glare/clean/totaltext_dev.json').read_text())['annotations']}
        name,module=[(n,m) for n,m in model.encoder.named_modules() if n.endswith('.mixer.attn_drop')][-1]
        self.layer=name
        self.handle=module.register_forward_hook(self.observe)

    def observe(self,module,inputs,out):
        self.keys=out.detach().float().mean((0,1,2))

    def positions(self,raw,post,item,result):
        gt=item['gt']
        # Force the actual encoder alphabet first; map normalized edit coordinates back to its symbols.
        chars=[c for c in gt if c in post.dict]
        visible=[i for i,c in enumerate(chars) if norm(c)]
        targets=[post.dict[c] for c in chars]
        aligned=ctc_locations(raw[0].clamp_min(1e-20).log().cpu().numpy(),targets)
        valid=aligned is not None and len(visible)==len(norm(gt))
        saturated=set(item['sat_cols'])
        width=item['width']
        in_column=[]
        if valid and visible:
            for tag,src,_ in result['edits']:
                i=min(src,len(visible)-1)
                x=aligned[visible[i]]
                # Insertions are assigned to the boundary between their two neighbours.
                if tag=='insert' and 0<src<len(visible):
                    x=(aligned[visible[src-1]]+x)/2
                in_column.append(min(width-1,int(x*width)) in saturated)
        clean=cv2.imread(str(self.clean[item['pair_id']]))
        crop=cv2.imread(str(ROOT/item['file']))
        if 'polygon_mask' in item:
            path=ROOT/item['polygon_mask']
            assert digest(path)==item['mask_sha256']
            mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        else:
            a=self.ann[item['pair_id']]
            x,y=map(int,a['bbox'][:2])
            mask=np.zeros(crop.shape[:2],np.uint8)
            polys=[(np.array(p).reshape(-1,2)-[max(x,0),max(y,0)]).astype(np.int32) for p in a['segmentation']]
            cv2.fillPoly(mask,polys,1)
        new=mask.astype(bool)&(crop>=250).all(2)&~(clean>=250).all(2)
        assert np.flatnonzero(new.any(0)).tolist()==item['sat_cols']
        w=raw.shape[1]
        assert len(self.keys)%w==0
        fraction=F.adaptive_avg_pool2d(torch.from_numpy(new.astype('float32'))[None,None],
                                       (len(self.keys)//w,w)).flatten().to(self.keys.device)
        result.update(ctc_aligned=valid,errors_in_saturated_columns=sum(in_column),
                      aligned_edits=len(in_column),expected_uniform_error_hits=len(in_column)*len(saturated)/width,
                      layer=self.layer,attention_mass_new_saturation=float(self.keys@fraction),
                      uniform_mass_new_saturation=float(fraction.mean()))
