"""Posthoc dev teacher probes and training-budget diagnostics; no training or test."""
import fcntl,json,math,statistics
import torch
from torch.utils.data import DataLoader
from rapidfuzz.distance import Levenshtein
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs,normalize
from reproduction.textzoom.train import ctc,encode,digest
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.staged_transfer import domain
from reproduction.textzoom.e3_pilot import read,save

OUT=ROOT/'reproduction/results/textzoom/staged-transfer'

@torch.inference_mode()
def probe(model,decode,level):
    cache={};hook=model.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()));before=digest(model)
    correct=errors=chars=n=0;loss=0.
    for b in DataLoader(Pairs('dev'),batch_size=128,shuffle=False,num_workers=4):
        hr,lr=b['hr'].cuda(),b['lr'].cuda();labels,lengths=encode(b['train_label'],decode.character,'cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):model(domain(hr,lr,level))
        logits=cache.pop('logits');loss+=float(ctc(logits,labels,lengths).sum());preds=decode_logits(logits,decode.character)
        for p,g in zip(preds,b['word']):
            p,g=normalize(p),normalize(g);correct+=p==g;errors+=Levenshtein.distance(p,g);chars+=len(g);n+=1
    hook.remove();assert n==837 and digest(model)==before
    return {'samples':n,'input_level':level,'word_accuracy_percent':100*correct/n,'CER_percent':100*errors/chars,'mean_label_CTC':loss/n,'teacher_state_sha256':before}

def main():
    with (ROOT/'logs/textzoom-suite.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);seed_everything(20261106)
        summary=read(OUT/'summary.json');assert summary['status']=='complete'
        model,_,decode=ctc_model('tiny',ROOT/'weights/tiny/best.pth');model=model.cuda().eval().requires_grad_(False)
        rows=[]
        for level in [0,2]:rows.append({'teacher':'original official Tiny','seed':None,**probe(model,decode,level)})
        for seed in [42,43,44,123,2024]:
            state=torch.load(ROOT/f'reproduction/runs/textzoom-staged-transfer/C-RelayKD-seed{seed}/last.pth',map_location='cpu',weights_only=False)
            model.load_state_dict(state['teacher_state_dict']);assert digest(model)==state['teacher_hash']==state['boundary_hashes']['20']
            for level in [0,2]:rows.append({'teacher':'Relay stage3 teacher = Student step2600','seed':seed,**probe(model,decode,level)})
            del state
        groups=[]
        for code in ['C-Sup','C-FixedKD','C-RelayKD']:
            records=[]
            for seed in [42,43,44,123,2024]:
                path=ROOT/f'reproduction/runs/textzoom-staged-transfer/{code}-seed{seed}/events.jsonl'
                records.extend(json.loads(x) for x in path.read_text().splitlines())
            for stage in [1,2,3]:
                r=[x for x in records if x['event']=='train' and x['stage']==stage]
                groups.append({'code':code,'stage':stage,'logged_points':len(r),'logged_grad_norm_mean':statistics.mean(x['grad_norm'] for x in r),'logged_fraction_grad_norm_gt5':statistics.mean(x['grad_norm']>5 for x in r),'mean_CTC':statistics.mean(x['ctc_loss'] for x in r),'mean_KD':statistics.mean(x['kd_loss'] for x in r)})
        rates=[1e-4*(1+math.cos(math.pi*s/3900))/2 for s in range(3900)]
        result={'status':'complete','scope':'posthoc reused development teacher probes, bf16 teacher forward matching KD; no new training or test inference; not causal identification or algorithm selection','teacher_rows':rows,'sampled_training_statistics':groups,'LR_update_budget':{'true_LR_steps':1300,'total_steps':3900,'first_true_LR_update_rate':rates[2600],'true_LR_fraction_of_sum_learning_rates':sum(rates[2600:])/sum(rates),'interpretation':'Learning-rate sum is a descriptive proxy, not an AdamW effective-step equivalence.'}}
        save(OUT/'failure-diagnostics.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
