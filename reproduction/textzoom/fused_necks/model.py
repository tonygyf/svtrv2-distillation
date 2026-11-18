"""Append an independent LSK residual Neck after the retained SAFM Neck."""
from torch import nn
from reproduction.textzoom.visual_neck.model import NeckRecognizer as OriginalRecognizer
from reproduction.textzoom.visual_next.model import NeckRecognizer as SelectiveRecognizer


class NeckRecognizer(OriginalRecognizer):
    def __init__(self,base,mode,seed):
        nn.Module.__init__(self)
        assert mode in ('safm_lsk','safm_global')
        self.base=base
        first=OriginalRecognizer(nn.Identity(),'safm',seed).neck
        second=SelectiveRecognizer(nn.Identity(),'lsk' if mode=='safm_lsk' else 'lsk_global',seed).neck
        self.neck=nn.Sequential(first,second)
