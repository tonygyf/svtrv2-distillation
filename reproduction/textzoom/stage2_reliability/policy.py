"""Training-only registration proxy and lagged structure-residual weights."""
import numpy as np


class Reliability:
    def __init__(self, rows, mode):
        assert mode in ('fixed','adaptive')
        self.mode=mode
        self.prior={r['sample_id']:float(np.clip(r['correlation_after'],.25,1.)) for r in rows}
        self.ema={};self.pending={};self.scale=1.

    def weights(self, keys):
        return [self.prior[k]*(max(.25,1./(1.+self.ema[k]/self.scale)) if self.mode=='adaptive' and k in self.ema else 1.) for k in keys]

    def observe(self, keys, losses, valid):
        for k,v,keep in zip(keys,losses,valid):
            if keep:
                assert np.isfinite(v) and v>=0
                self.pending[k]=float(v)

    def finish_epoch(self):
        for k,v in self.pending.items():self.ema[k]=.9*self.ema[k]+.1*v if k in self.ema else v
        self.pending={}
        self.scale=max(float(np.mean(list(self.ema.values()))),1e-8) if self.ema else 1.

    def state_dict(self):return dict(ema=self.ema)
    def load_state_dict(self,state):
        self.ema=state['ema'];self.pending={}
        self.scale=max(float(np.mean(list(self.ema.values()))),1e-8) if self.ema else 1.
