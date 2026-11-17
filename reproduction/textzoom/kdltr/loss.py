"""Guo et al., ACM MM 2023, Eqs. 1--8; CTC adaptation, not original decoder.

Character queries are replaced by detached GT-conditioned CTC posteriors,
independently for HR and LR. Blank is an alignment state, never EOS/a character.
The deployment model is untouched; projections belong to this training loss.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from reproduction.textzoom.dlrg import feasible, state_posteriors


class Capture:
    def __init__(self, model, ctc):
        self.values = {}
        self.handles = [
            model.encoder.register_forward_hook(lambda m, i, o: self.values.update(visual=o)),
            ctc.fc.register_forward_pre_hook(lambda m, i: self.values.update(semantic=i[0])),
            ctc.fc.register_forward_hook(lambda m, i, o: self.values.update(logits=o)),
            ctc.fc_kv.register_forward_hook(lambda m, i, o: self.values.update(kv=o)),
        ]
        self.ctc = ctc

    def pop(self):
        values, self.values = self.values, {}
        visual = values['visual']
        if visual.ndim != 4:
            raise ValueError('KD-LTR visual focus requires the native 2D encoder output')
        b, c, h, w = visual.shape
        # Exactly the native RCTC height-attention computation, read from hooks.
        keys = values.pop('kv').reshape(b, h*w, 2, c).permute(2, 0, 3, 1)[0]
        values['attention'] = (self.ctc.char_token.detach().float() @ keys.detach().float()).reshape(b, h, w).float().softmax(1).detach()
        return values


@torch.no_grad()
def alignment(logits, targets, lengths):
    states, _ = state_posteriors(logits, targets, lengths)
    weights = states[:, :, 1::2]
    return weights / weights.sum(1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def beam_revision(probabilities, lengths, topk=6, width=3, alpha=.2, threshold=.1):
    """Fixed-character-length beam, Eq.6; blank has already been removed.

    This is not the authors' EOS beam (their index0=EOS; CTC index0=blank).
    Scores stay in log space. Gate uses maximum raw path likelihood as paper.
    """
    b, length, c = probabilities.shape
    scores = probabilities.new_zeros(b, 1)
    paths = torch.empty(b, 1, 0, dtype=torch.long, device=probabilities.device)
    for j in range(length):
        lp, char = probabilities[:, j].clamp_min(1e-30).log().topk(min(width, c), dim=-1)
        active = j < lengths
        lp = torch.where(active[:, None], lp, torch.full_like(lp, -torch.inf))
        lp[:, 0] = torch.where(active, lp[:, 0], torch.zeros_like(lp[:, 0]))
        candidates = scores[:, :, None] + lp[:, None, :]
        scores, indices = candidates.flatten(1).topk(min(topk, candidates.shape[1]*candidates.shape[2]), dim=1)
        previous = indices // lp.shape[1]
        selected = char.gather(1, indices % lp.shape[1])
        paths = torch.cat((paths.gather(1, previous[:, :, None].expand(-1, -1, j)), selected[:, :, None]), -1)
    mass = scores.softmax(-1)
    revised = torch.zeros_like(probabilities)
    revised.scatter_add_(2, paths.transpose(1, 2), mass[:, None, :].expand(-1, length, -1))
    enabled = scores[:, 0] >= math.log(threshold)
    result = probabilities + (alpha * enabled[:, None, None]) * (revised - probabilities)
    return result, enabled.float().mean()


def contrastive(student, teacher, temperature=.1):
    n = len(student)
    if not n:
        return student.sum()*0
    joined = F.normalize(torch.cat((student, teacher), 0), dim=-1)
    similarities = joined @ joined.T / temperature
    similarities = similarities.masked_fill(torch.eye(2*n, device=student.device, dtype=torch.bool), -torch.inf)
    positives = (torch.arange(2*n, device=student.device) + n) % (2*n)
    return F.cross_entropy(similarities, positives)


class KDAdapter(nn.Module):
    def __init__(self, student_channels, teacher_channels):
        super().__init__()
        self.project = nn.Linear(student_channels, teacher_channels, bias=False)
        self.rnn = nn.LSTM(teacher_channels, 256, bidirectional=True, batch_first=True)
        self.semantic_fc = nn.Linear(512, 512)

    def semantic(self, x):
        return self.semantic_fc(self.rnn(x)[0])

    def forward(self, student, teacher, targets, lengths):
        sl, tl = student['logits'].float(), teacher['logits'].detach().float()
        valid = (lengths > 0) & feasible(targets, lengths, sl.shape[1]) & feasible(targets, lengths, tl.shape[1])
        zero = sl.sum()*0
        if not valid.any():
            return dict(visual=zero, semantic=zero, soft=zero, valid_fraction=zero.detach(), beam_fraction=zero.detach())
        sizes = lengths[valid]
        sw = alignment(sl[valid], targets[valid], sizes)
        tw = alignment(tl[valid], targets[valid], sizes)
        sf = self.project(student['visual'][valid].float().permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        tf = teacher['visual'][valid].detach().float()
        if sf.shape != tf.shape:
            raise ValueError('Native HR/LR feature geometry must match; no silent spatial interpolation')
        def normalize(x):
            x = x.flatten(2)
            return (x-x.mean(-1, keepdim=True))/x.std(-1, keepdim=True).clamp_min(1e-6)
        # Character-specific spatial masks: posterior over width times native height attention.
        mask = (teacher['attention'][valid][:, None] * tw.transpose(1, 2)[:, :, None, :]).amax(1).flatten(1)
        mask = mask/mask.amax(1, keepdim=True).clamp_min(1e-12)
        visual = (1-F.cosine_similarity(normalize(sf)*mask[:, None], normalize(tf)*mask[:, None], dim=-1)).mean()
        ss = torch.einsum('btl,btc->blc', sw, self.project(student['semantic'][valid].float()))
        ts = torch.einsum('btl,btc->blc', tw, teacher['semantic'][valid].detach().float())
        keep = torch.arange(ss.shape[1], device=sl.device)[None] < sizes[:, None]
        semantic = contrastive(self.semantic(ss)[keep], self.semantic(ts)[keep])
        # Full nonblank vocabulary retained, not a GT one-hot target; no frame KL.
        sz = torch.einsum('btl,btc->blc', sw, sl[valid])[..., 1:]
        tz = torch.einsum('btl,btc->blc', tw, tl[valid])[..., 1:]
        target, beam_fraction = beam_revision((tz/4).softmax(-1), sizes)
        soft = F.kl_div((sz/4).log_softmax(-1), target, reduction='none').sum(-1)[keep].mean()
        return dict(visual=visual, semantic=semantic, soft=soft, valid_fraction=valid.float().mean(), beam_fraction=beam_fraction)
