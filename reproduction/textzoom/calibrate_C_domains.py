"""Choose two intermediate resolutions by fixed train-only teacher CTC difficulty."""
import fcntl,itertools
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader,Subset
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs,normalize
from reproduction.textzoom.train import digest,encode,ctc
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.e3_pilot import save
OUT=ROOT/'reproduction/results/textzoom/staged-transfer'
def main():
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);seed_everything(20261106)
        model,_,decode=ctc_model('tiny',ROOT/'weights/tiny/best.pth');model=model.cuda().eval().requires_grad_(False);before=digest(model);cache={};hook=model.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()))
        heights=[16,12,10,8,7,6,5,4];totals={key:{'samples':0,'ctc':0.,'correct':0} for key in ['HR','LR']+heights}
        ds=Pairs('train');ids=torch.randperm(len(ds),generator=torch.Generator().manual_seed(20261106))[:1024].tolist()
        with torch.no_grad():
            for batch in DataLoader(Subset(ds,ids),batch_size=128,shuffle=False,num_workers=4):
                hr,lr=batch['hr'].cuda(),batch['lr'].cuda();labels,lengths=encode(batch['train_label'],decode.character,'cuda')
                for key in totals:
                    if key=='HR':x=hr
                    elif key=='LR':x=lr
                    else:x=F.interpolate(F.interpolate(hr,size=(key,key*4),mode='bicubic',align_corners=False,antialias=True),size=(32,128),mode='bicubic',align_corners=False,antialias=True).clamp(-1,1)
                    model(x);logits=cache.pop('logits');r=totals[key];r['samples']+=len(x);r['ctc']+=float(ctc(logits,labels,lengths).sum());r['correct']+=sum(normalize(p)==normalize(g) for p,g in zip(decode_logits(logits,decode.character),batch['word']))
        rows=[{'level':str(k),'size':None if isinstance(k,str) else [k,k*4],'mean_label_CTC':r['ctc']/r['samples'],'accuracy_percent':100*r['correct']/r['samples'],'samples':r['samples']} for k,r in totals.items()];lookup={r['level']:r for r in rows};lo=lookup['HR']['mean_label_CTC'];hi=lookup['LR']['mean_label_CTC'];assert hi>lo
        targets=[lo+(hi-lo)/3,lo+2*(hi-lo)/3]
        options=[(a,b) for a,b in itertools.permutations(rows[2:],2) if lo<a['mean_label_CTC']<b['mean_label_CTC']<hi and a['size'][0]>b['size'][0]]
        assert options,'No valid train-only intermediate bridge'
        best=min(options,key=lambda pair:sum((pair[i]['mean_label_CTC']-targets[i])**2 for i in range(2)))
        assert digest(model)==before and all(p.grad is None for p in model.parameters());hook.remove()
        save(OUT/'domain-calibration.json',{'status':'complete','partition':'train_only','samples':1024,'selection_seed':20261106,'candidate_heights':heights,'criterion':'closest pair to1/3 and2/3 of teacher mean GT CTC gap from HR to actualLR, with strict mean difficulty and descending resolution; no dev/model outcome','target_CTC':targets,'selected_sizes':[r['size'] for r in best],'selected_rows':list(best),'all_rows':rows,'teacher_unchanged':True})
        print('C_DOMAIN_CALIBRATION',[(r['size'],r['mean_label_CTC'],r['accuracy_percent']) for r in best],flush=True)
if __name__=='__main__':main()
