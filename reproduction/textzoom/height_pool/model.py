"""Replace RCTC's fixed height query with a zero-initialized column adjustment."""
import copy
import torch
from torch import nn
from openrec.modeling.decoders.rctc_decoder import RCTCDecoder
from reproduction.textzoom.visual_neck.model import NeckRecognizer as Base


class HeightPool(RCTCDecoder):
    def forward(self, x, data=None):
        batch, channels, height, width = x.shape
        rows = self.w_atten_block(x.permute(0, 2, 3, 1).reshape(-1, width, channels))
        rows = rows.reshape(batch, height, width, channels)
        keys, values = self.fc_kv(rows.reshape(batch, height * width, channels)).reshape(
            batch, height * width, 2, channels).permute(2, 0, 3, 1).unbind(0)
        original = (self.char_token.tile([batch, 1, 1]) @ keys).reshape(batch, height, width)
        if self.content:
            query_input = rows.mean(dim=1)
        else:
            positions = torch.linspace(-1, 1, width, device=x.device, dtype=x.dtype)
            bins = torch.linspace(-1, 1, channels, device=x.device, dtype=x.dtype)
            query_input = (1 - (positions[:, None] - bins).abs()).clamp_min(0)[None]
        delta = self.query(query_input)[:, None]
        keys = keys.reshape(batch, channels, height, width).permute(0, 2, 3, 1)
        extra = (keys * delta).sum(dim=-1) * channels ** -.5
        attn = (original + extra).softmax(dim=1).transpose(1, 2).unsqueeze(2)
        values = values.reshape(batch, channels, height, width).permute(0, 3, 2, 1)
        feats = (attn @ values).squeeze(2)
        logits = self.fc(feats)
        if not self.training:
            return logits.softmax(dim=2)
        return (feats, logits) if self.return_feats else logits


class HeightRecognizer(Base):
    def __init__(self, base, mode, seed):
        super().__init__(base, 'baseline', seed)
        pretrained = base.decoder.ctc_decoder
        decoder = copy.deepcopy(pretrained)
        decoder.__class__ = HeightPool
        decoder.content = mode == 'content'
        channels = decoder.fc.in_features
        with torch.random.fork_rng(devices=[]):
            decoder.query = nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(decoder.query.weight)
        base.decoder.ctc_decoder = decoder

    @property
    def replacement(self):
        return self.base.decoder.ctc_decoder.query
