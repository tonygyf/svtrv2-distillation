"""Training-only HR/LR beam mining and exact CTC sequence-margin targets."""
import argparse,collections,json,multiprocessing
from concurrent.futures import ProcessPoolExecutor
import torch
from torch.utils.data import DataLoader
from reproduction.common import ROOT,ctc_model,seed_everything
from reproduction.textzoom.data import Pairs,normalize
from reproduction.textzoom.train import encode,digest
from reproduction.textzoom.ccsd import decode_beam_pair,valid_negative,log_prob
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.e3_pilot import save,sha
OUT=ROOT/'reproduction/results/textzoom/ccsd';CACHE=ROOT/'reproduction/runs/textzoom-ccsd/diagnostics/candidates.jsonl'

def main():
    global CACHE
    parser=argparse.ArgumentParser();parser.add_argument('--partition',choices=['train','dev'],default='train');args=parser.parse_args()
    if args.partition=='dev':CACHE=CACHE.with_name('dev-candidates.jsonl')
    OUT.mkdir(parents=True,exist_ok=True);CACHE.parent.mkdir(parents=True,exist_ok=True);seed_everything(20261106)
    teacher,_,decode=ctc_model('tiny',ROOT/'weights/tiny/best.pth');teacher=teacher.cuda().eval().requires_grad_(False);before=digest(teacher);hook={}
    handle=teacher.decoder.fc.register_forward_hook(lambda m,i,o:hook.update(logits=o.detach()))
    ds=Pairs(args.partition);total=covered=pairs=teacher_correct=negative_margin=negative_lr_margin=0;source_counts=collections.Counter();edits=collections.Counter();length_changes=collections.Counter();gap_sum=0.;examples=[]
    temp=CACHE.with_suffix('.tmp')
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool,temp.open('w') as stream:
        for batch in DataLoader(ds,batch_size=128,shuffle=False,num_workers=4):
            with torch.no_grad():
                teacher(batch['hr'].cuda());hr=hook.pop('logits');teacher(batch['lr'].cuda());lr=hook.pop('logits')
            hp=hr.log_softmax(-1).cpu().numpy();lp=lr.log_softmax(-1).cpu().numpy();beams=list(pool.map(decode_beam_pair,zip(hp,lp),chunksize=8));gt,gt_lengths=encode(batch['train_label'],decode.character,'cuda')
            with torch.no_grad():gh=log_prob(hr,gt,gt_lengths);gl=log_prob(lr,gt,gt_lengths)
            proposals=[];owners=[];texts=[];sources=[]
            for i,(hb,lb) in enumerate(beams):
                generated={}
                for origin,beam in [('hr',hb),('lr',lb)]:
                    for tokens,_ in beam:
                        word=''.join(decode.character[c] for c in tokens)
                        if valid_negative(word,batch['train_label'][i],hr.shape[1],set(decode.character[1:])):generated.setdefault(word,set()).add(origin)
                for word,origin in generated.items():owners.append(i);texts.append(word);sources.append(sorted(origin))
            if texts:
                labels,lengths=encode(texts,decode.character,'cuda');owner=torch.tensor(owners,device='cuda')
                with torch.no_grad():nh=log_prob(hr[owner],labels,lengths);nl=log_prob(lr[owner],labels,lengths)
            by_image=collections.defaultdict(list)
            for j,(i,text,origin) in enumerate(zip(owners,texts,sources)):
                by_image[i].append({'text':text,'teacher_margin':float((gh[i]-nh[j])/gt_lengths[i]),'initial_LR_margin':float((gl[i]-nl[j])/gt_lengths[i]),'HR_logp':float(nh[j]),'LR_logp':float(nl[j]),'source':origin})
            predictions=decode_logits(hr,decode.character)
            for i,key in enumerate(batch['id']):
                # Highest exact LR probability per evaluation-distinct transcription.
                selected=[];seen=set()
                for row in sorted(by_image[i],key=lambda r:r['LR_logp'],reverse=True):
                    canonical=normalize(row['text'])
                    if canonical in seen:continue
                    seen.add(canonical);selected.append(row)
                    if len(selected)==4:break
                record={'sample_id':key,'train_label':batch['train_label'][i],'teacher_HR_prediction':predictions[i],'teacher_GT_logp':float(gh[i]),'initial_LR_GT_logp':float(gl[i]),'negatives':selected}
                assert all(__import__('math').isfinite(r['teacher_margin']) for r in selected)
                stream.write(json.dumps(record,ensure_ascii=False)+'\n');total+=1;covered+=bool(selected);teacher_correct+=normalize(predictions[i])==normalize(batch['word'][i])
                for row in selected:
                    pairs+=1;negative_margin+=row['teacher_margin']<0;negative_lr_margin+=row['initial_LR_margin']<0;gap_sum+=row['teacher_margin']-row['initial_LR_margin'];source_counts['+'.join(row['source'])]+=1
                    edits[str(__import__('rapidfuzz').distance.Levenshtein.distance(normalize(row['text']),normalize(batch['word'][i])))]+=1;length_changes[str(len(row['text'])-len(batch['train_label'][i]))]+=1
                if len(examples)<8:examples.append(record)
            print('MINED',total,len(ds),'coverage',covered/total,flush=True)
    handle.remove();assert total==len(ds) and total==(16522 if args.partition=='train' else 837) and pairs>0 and digest(teacher)==before and all(p.grad is None for p in teacher.parameters());temp.replace(CACHE)
    save(OUT/('candidate-audit.json' if args.partition=='train' else 'dev-candidate-audit.json'),{'status':'complete','partition':args.partition,'samples':total,'covered_samples':covered,'coverage_percent':100*covered/total,'pairs':pairs,'mean_negatives_per_image':pairs/total,'teacher_correct_percent':100*teacher_correct/total,'teacher_negative_margin_fraction':negative_margin/pairs,'initial_LR_negative_margin_fraction':negative_lr_margin/pairs,'mean_HR_minus_LR_margin':gap_sum/pairs,'candidate_sources':dict(source_counts),'edit_distances':dict(edits),'negative_length_minus_GT':dict(length_changes),'cache_sha256':sha(CACHE),'teacher_state_sha256':before,'teacher_unchanged':True,'examples':examples,'policy':'raw GT and candidate CTC log probability difference divided by common GT length; negative teacher margins retained; no reliability gate','beam':'width8, frame top5 nonblank plus prefix last token; no LM; full95class exact CTC rescoring'})
if __name__=='__main__':main()
