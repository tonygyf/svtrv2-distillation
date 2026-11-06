"""Check cache quantization against diagnostic fp32 baselines; no fitting or tuning."""
import torch,numpy as np
from reproduction.common import ROOT,ctc_model
from reproduction.textzoom.agrd import raw_logits
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.data import normalize
from reproduction.textzoom.e3_pilot import read,save
from rapidfuzz.distance import Levenshtein
OUT=ROOT/'reproduction/results/textzoom/agrd-diagnostics'
def main():
    d=torch.load(ROOT/'reproduction/runs/textzoom-agrd/diagnostics/dev.pth',map_location='cpu',weights_only=False);m,_,dec=ctc_model('tiny',ROOT/'reproduction/runs/textzoom/E1-lrft/last.pth');m=m.cuda().eval().requires_grad_(False);cases=[]
    with torch.no_grad():
        for start in range(0,len(d['ids']),64):
            logits=raw_logits(m.decoder,d['student'][start:start+64].cuda().float())
            for p,g in zip(decode_logits(logits,dec.character),d['words'][start:start+64]):cases.append({'correct':int(normalize(p)==normalize(g)),'errors':Levenshtein.distance(normalize(p),normalize(g)),'characters':len(normalize(g))})
    baseline=100*sum(r['errors'] for r in cases)/sum(r['characters'] for r in cases);rows=[]
    for r in read(OUT/'probe-summary.json')['rows']:
        if r['target']!='sensitive':continue
        delta=np.array([a['errors']-b['errors'] for a,b in zip(cases,r['student_cases'])]);lengths=np.array([a['characters'] for a in cases]);rng=np.random.default_rng(20261106);values=[]
        for _ in range(100):
            ids=rng.integers(len(cases),size=(100,len(cases)));values+=list(100*delta[ids].sum(1)/lengths[ids].sum(1))
        rows.append({'probe':r['probe'],'CER_gain_vs_same_cached_baseline_pp':baseline-r['student_compensated']['cer_percent'],'paired_image_CI95':np.quantile(values,[.025,.975]).tolist()})
    save(OUT/'quantization-audit.json',{'status':'complete','fp32_E1_CER':read(OUT/'dev-diagnostic.json')['metrics']['student_lr']['cer_percent'],'fp16_cache_E1_CER':baseline,'sensitive_predictions':rows,'interpretation':'Prediction effect compared to same cached-feature baseline; reused dev, conditional on fitted probes, not cross-seed evidence.'});print('CACHE_AUDIT',baseline,rows)
if __name__=='__main__':main()
