import hashlib,json,csv,time
from pathlib import Path
from reproduction.common import ROOT

OUT=ROOT/'reproduction/results/causal-audit-20261114'
def read(p):return json.loads(Path(p).read_text())
def save(name,data):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def export(name,rows):
    if not rows:return
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def protocol():
    p=OUT/'protocol.json'
    if p.exists():return read(p)
    manifest=read(ROOT/'reproduction/results/blank-audit-20261113/sample-manifest.json')
    import numpy as np
    selected=np.random.default_rng(20261114).choice(len(manifest['train1024']),128,replace=False).tolist()
    ids=sorted(manifest['train1024'][i]['sample_id'] for i in selected)
    value=dict(created_at=time.time(),no_training=True,no_optimizer_updates=True,
        pairing='Audit all configured formal TextZoom runs; distinguish exact measured inputs from unavailable legacy source hashes; report all prespecified contrasts.',
        blank_scan=dict(b_values=[0.,.1,.25,.5,.75,1.,1.5,2.,3.,5.,10.],
            datasets=['Dev837 exposed','ESTR60 exposed'],models='all27 cached models:15distribution-matching candidates and12matched noKD controls',
            selection='Descriptive counterfactual sweep only; no best-b selection or Test sweep; original training-only b remains frozen.',
            representation='Cached FP32 logits sufficient statistics: nonblank argmax, blank-maxnonblank float64 margin and blank-logsumexp(nonblank). Not full95class distributions.',
            deletion_position='Greedy-neighbor temporal gap proxy only; no GT-frame location from missing full logits; edit alignment nonuniqueness disclosed.'),
        gradient=dict(training_ids=ids,images=128,seed=20261114,augmentation_epoch=1,checkpoints='fixedLast seed42/43/44',
            cases=['Reverse noKD + virtual Base KD','Reverse Base KD','Reverse Tiny KD','Dual LR + virtual consistency','Consistency Dual LR'],
            repeats=2,supervision='Actual main+aux CTC and SGM components; also main rawCTC vsKD logit gradients',
            model_mode='Train-mode BF16 forward, autograd.grad only; restore BN buffers and verify full student/teacher digests and checkpoint SHA before/after.',
            limits='Fixed endpoint diagnostic on128train images, twoDropPath draws; not a training trajectory or proof of mediation. Per-sample logits gradients are not per-sample parameter gradients.'),
        literature='Read-only Zotero items and indexed fulltexts, separately marked public supplementary sources; no library writes.',
        continuation='Do not train any suggested method automatically; end with minimal causal intervention designs and evidence gaps.')
    save('protocol.json',value);return value
