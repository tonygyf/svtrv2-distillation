"""CPU-only preprocessing parity audit; no training or test inference."""
import collections,json
import torch
from reproduction.common import ROOT
from reproduction.textzoom.data import Pairs,image
from reproduction.textzoom.geometry.data import shape_for,as_tensor
from openrec.preprocess.resize import RecTVResizeRatio
from reproduction.textzoom.e3_pilot import save,sha

def main():
    official=RecTVResizeRatio(padding=False,max_ratio=12);results={}
    for part in ['train','dev']:
        shapes=collections.Counter();changes=collections.Counter();infeasible=[];differences=[];checked=0;max_error=0.
        items=Pairs(part).items
        for n,(split,row) in enumerate(items):
            im=image(split,row['index'],'lr');base=shape_for(*im.size,'ratio');safe=shape_for(*im.size,'safe_ratio')
            shapes[str(base)]+=1
            if base!=safe:changes[f'{base}->{safe}']+=1
            s=row['train_label'];minimum=len(s)+sum(a==b for a,b in zip(s,s[1:]))
            if minimum>base[1]//4:infeasible.append({'sample_id':f"{split}/{row['index']:09d}",'label_length':len(s),'minimum_ctc_steps':minimum,'official_shape':base})
            # Cover all shape groups and an evenly spaced subset without GPU use.
            if n%max(1,len(items)//64)==0 or shapes[str(base)]==1:
                expected=official({'image':im})['image'];actual=as_tensor(im,base)
                assert tuple(expected.shape)==tuple(actual.shape)
                error=float((expected-actual).abs().max());max_error=max(max_error,error);checked+=1
                if error>1e-6:differences.append({'sample_id':f"{split}/{row['index']:09d}",'max_error':error})
        results[part]={'samples':len(items),'official_shape_counts':dict(shapes),'adapted_shape_changes':dict(changes),'official_ctc_infeasible':infeasible,'parity_images':checked,'max_tensor_error':max_error,'tensor_differences_above_1e_6':differences}
    save(ROOT/'reproduction/results/textzoom/geometry/msr-audit.json',{'scope':'CPU input audit only; no test inference','official_operator':'RecTVResizeRatio(padding=False,max_ratio=12)','official_resize_sha256':sha(ROOT/'openrec/preprocess/resize.py'),'textzoom_entry_sha256':sha(ROOT/'reproduction/textzoom/data.py'),'results':results})
    print(json.dumps(results))
if __name__=='__main__':main()
