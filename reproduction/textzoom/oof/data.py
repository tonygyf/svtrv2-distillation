from reproduction.textzoom.aligned.components import OfficialPairs
from reproduction.textzoom.e3_pilot import read, sha
from reproduction.textzoom.oof.split import OUT, key
from reproduction.common import ROOT


class FoldPairs(OfficialPairs):
    def __init__(self, fold, training, seed=42, augment=True):
        super().__init__('train' if training else 'dev',seed=seed,augment=augment)
        manifest=read(OUT/'folds.json')
        audit_file=ROOT/'reproduction/results/textzoom/data-audit.json'
        assert sha(audit_file)==manifest['data_audit_sha256']
        audit=read(audit_file)['splits']
        allowed={r['sample_id'] for r in manifest['records'] if (r['fold']!=fold)==training}
        self.items=[(src,row) for src in ('train1','train2') for row in audit[src] if key(src,row) in allowed]
        assert len(self.items)==len(allowed)
