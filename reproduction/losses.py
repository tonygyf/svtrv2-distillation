"""CTC adaptations of KD, RLD (ICCV 2025), and SKD (CVPR 2026).

RLD: zju-SWJ/RLD d54578f, mdistiller/distillers/RLD.py.
SKD: paper equations 3--12; official code differs (see docs/protocol.md).
All operations on probabilities/covariances use float32 outside AMP.
"""
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def forced_align(logits, labels, lengths):
    """Batched Viterbi path constrained to the ground-truth CTC transcript.

    Both networks see exactly the same MSR image and have stride 4, so their
    time axes coincide. Each path includes blanks and repeated-character gaps.
    """
    b, t, _ = logits.shape
    max_len = int(lengths.max())
    states = torch.zeros(b, 2 * max_len + 1, dtype=torch.long, device=logits.device)
    states[:, 1::2] = labels[:, :max_len]
    indices = torch.arange(states.shape[1], device=logits.device)[None]
    valid = indices <= 2 * lengths[:, None]
    skip = (states != 0) & (states != torch.roll(states, 2, 1)) & (indices >= 2)
    logp = logits.float().log_softmax(-1)
    score = torch.full_like(states, -torch.inf, dtype=torch.float32)
    score[:, 0] = logp[:, 0, 0]
    score[:, 1] = logp[:, 0].gather(1, states[:, 1:2]).squeeze(1)
    back = []
    for frame in range(1, t):
        one = F.pad(score[:, :-1], (1, 0), value=-torch.inf)
        two = F.pad(score[:, :-2], (2, 0), value=-torch.inf).masked_fill(~skip, -torch.inf)
        best, transition = torch.stack([score, one, two]).max(0)
        score = (best + logp[:, frame].gather(1, states)).masked_fill(~valid, -torch.inf)
        back.append(transition.to(torch.uint8))
    last = 2 * lengths
    ends = torch.stack([last, last - 1], 1)
    end_scores = score.gather(1, ends)
    if not torch.isfinite(end_scores.max(1).values).all():
        raise ValueError('Transcript has no valid CTC alignment; check sequence lengths')
    position = ends.gather(1, end_scores.argmax(1, keepdim=True)).squeeze(1)
    path = torch.empty(b, t, dtype=torch.long, device=logits.device)
    path[:, -1] = states.gather(1, position[:, None]).squeeze(1)
    for frame in range(t - 2, -1, -1):
        position = position - back[frame].gather(1, position[:, None]).squeeze(1).long()
        path[:, frame] = states.gather(1, position[:, None]).squeeze(1)
    return path


def balanced_mean(values, path):
    """Equal weight to blank and text within each image, then average images."""
    means, present = [], []
    for mask in [path == 0, path != 0]:
        count = mask.sum(1)
        means.append((values * mask).sum(1) / count.clamp_min(1))
        present.append(count > 0)
    return ((means[0] + means[1]) / (present[0].float() + present[1].float()).clamp_min(1)).mean()


def ctc_feasible(labels, lengths, steps):
    positions = torch.arange(labels.shape[1] - 1, device=labels.device)[None]
    repeats = ((labels[:, 1:] == labels[:, :-1]) & (positions < lengths[:, None] - 1)).sum(1)
    return (lengths > 0) & (lengths + repeats <= steps)


def kd_frames(student, teacher, temperature=4.):
    return F.kl_div(F.log_softmax(student / temperature, -1),
                    F.softmax(teacher / temperature, -1), reduction='none').sum(-1) * temperature**2


def rld_frames(student, teacher, target, alpha=1., beta=8., temperature=4., alpha_temperature=1.):
    """Author RLD without logit standardization, unreduced per frame."""
    shape = target.shape
    s, t, y = student.flatten(0, -2), teacher.flatten(0, -2), target.flatten()
    ps, pt = (s / alpha_temperature).softmax(-1), (t / alpha_temperature).softmax(-1)
    sp = ps.gather(1, y[:, None])
    tp = pt.max(-1, keepdim=True).values
    # Log-space clamping prevents log(0) for a saturated teacher/student.
    sc = F.kl_div(torch.cat([sp, 1-sp], 1).clamp_min(1e-7).log(),
                  torch.cat([tp, 1-tp], 1), reduction='none').sum(1) * alpha_temperature**2
    mask = t >= t.gather(1, y[:, None])
    ms, mt = (s / temperature).masked_fill(mask, -1e9), (t / temperature).masked_fill(mask, -1e9)
    mc = F.kl_div(ms.log_softmax(-1), mt.softmax(-1), reduction='none').sum(1) * temperature**2
    return (alpha * sc + beta * mc).reshape(shape)


def skd_direction(student, teacher, regularization=0.1, gram_scale=1.):
    """Paper SKD; triangular solve implements covariance whitening exactly."""
    if student.shape[0] < 2:
        return student.sum() * 0
    s, t = F.normalize(student, dim=-1), F.normalize(teacher, dim=-1)
    diff = (s @ s.T - t @ t.T) / gram_scale
    centered = diff - diff.mean(0, keepdim=True)
    cov = centered.T @ centered / (diff.shape[0] - 1)
    cov = cov + regularization * torch.eye(diff.shape[0], device=diff.device, dtype=diff.dtype)
    chol = torch.linalg.cholesky(cov)
    white = torch.linalg.solve_triangular(chol, diff.T, upper=False).T
    return torch.linalg.vector_norm(white, dim=1).mean()


def distillation_loss(student, teacher, labels, lengths, method, temperature=4.):
    if student.shape != teacher.shape:
        raise ValueError(f'Teacher/student CTC axes differ: {student.shape} vs {teacher.shape}')
    with torch.autocast(device_type=student.device.type, enabled=False):
        student, teacher = student.float(), teacher.detach().float()
        valid = ctc_feasible(labels, lengths, student.shape[1])
        # MSR can yield too few frames for unusually long transcripts. Match the
        # official zero_infinity CTC policy; SGM supervision remains available.
        if not valid.any():
            return {'empty_alignment': student.sum() * 0}
        student, teacher, labels, lengths = student[valid], teacher[valid], labels[valid], lengths[valid]
        path = forced_align(teacher, labels, lengths)
        result = {}
        if method in {'kd', 'skd'}:
            result['kd'] = balanced_mean(kd_frames(student, teacher, temperature), path)
        if method in {'rld', 'rld_skd'}:
            result['rld'] = balanced_mean(rld_frames(student, teacher, path, temperature=temperature), path)
        if method in {'skd', 'rld_skd'}:
            # One vector per IMAGE, never a Gram over unrelated flattened frames.
            # Exclude blank channel and pool GT-aligned text frames only.
            text = (path != 0).unsqueeze(-1)
            denom = text.sum(1).clamp_min(1)
            s = (student[..., 1:] * text).sum(1) / denom
            t = (teacher[..., 1:] * text).sum(1) / denom
            result['direction'] = skd_direction(s, t)
        return result


class DistilledLoss(nn.Module):
    """Wrap the unchanged official CTC or CTC+SGM objective."""
    def __init__(self, supervised, teacher, method, weight=1., warmup_steps=1000):
        super().__init__()
        self.supervised = supervised
        self.teacher = teacher.eval().requires_grad_(False)
        self.method, self.weight, self.warmup_steps = method, weight, warmup_steps
        self.steps = 0
        self.teacher_logits = None
        # RCTCDecoder returns softmax in eval; capture its pre-softmax linear output.
        self.hook = teacher.decoder.fc.register_forward_hook(self.capture)

    def capture(self, module, inputs, output):
        self.teacher_logits = output.detach()

    def forward(self, predicts, batch):
        result = self.supervised(predicts, batch)
        s = predicts['ctc_pred'] if isinstance(predicts, dict) else predicts
        labels, lengths = batch[-2:]
        with torch.no_grad():
            self.teacher(batch[0])
        losses = distillation_loss(s, self.teacher_logits, labels, lengths, self.method)
        result['distill_coverage'] = ctc_feasible(labels, lengths, s.shape[1]).float().mean()
        factor = self.weight * min((self.steps + 1) / max(self.warmup_steps, 1), 1.)
        for name, loss in losses.items():
            result['distill_' + name] = loss
            result['loss'] = result['loss'] + factor * loss
        self.steps += 1
        if not torch.isfinite(result['loss']):
            raise FloatingPointError('Nonfinite training loss')
        return result
