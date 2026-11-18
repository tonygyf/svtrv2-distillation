"""Replace the first LayerNorm inside encoder Stage 2."""
from reproduction.textzoom.visual_neck.model import NeckRecognizer as Base
from reproduction.textzoom.warm_norm.model import GradualDyT


class LateDyTRecognizer(Base):
    def __init__(self, base, mode, seed):
        super().__init__(base,'baseline',seed)
        assert mode=='dyt'
        block=self.base.encoder.stages[2].blocks[0]
        block.norm1=GradualDyT(block.norm1)

    @property
    def replacement(self):
        return self.base.encoder.stages[2].blocks[0].norm1
