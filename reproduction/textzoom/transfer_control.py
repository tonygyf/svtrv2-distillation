"""Transfer scheduling and first-order CTC-priority gradient control."""
import math
import torch

POLICIES = ('supervised', 'e3b', 'progressive', 'adaptive')


def kd_schedule(policy, step, batches, phases=(5, 10, 10, 5), maximum=1.):
    if policy not in POLICIES or step < 0 or batches < 1 or maximum < 0:
        raise ValueError('Invalid transfer policy or schedule')
    if policy == 'supervised':
        return 0., 0
    if policy == 'e3b':
        return maximum * min(1., (step + 1) / batches), 0
    if len(phases) != 4 or any(p < 1 for p in phases):
        raise ValueError('Four positive phase lengths required')
    warm, ramp, hold, tail = [p * batches for p in phases]
    if step < warm:
        return 0., 1
    if step < warm + ramp:
        fraction = (step - warm + 1) / ramp
        return maximum * .5 * (1 - math.cos(math.pi * fraction)), 2
    if step < warm + ramp + hold:
        return maximum, 3
    fraction = min(1., (step - warm - ramp - hold + 1) / tail)
    return maximum * .5 * (1 + math.cos(math.pi * fraction)), 4


def flatten(grads):
    return torch.cat([g.detach().reshape(-1).float() for g in grads])


@torch.no_grad()
def blend_gradients(supervised, distillation, weight, adaptive=True, ratio=1.):
    """Project only KD, preserving the supervised gradient; no second derivatives.

    This constrains raw gradients, not AdamW's preconditioned finite update.
    It does not guarantee monotonic improvement in CTC loss or dev accuracy.
    """
    if supervised.shape != distillation.shape or supervised.ndim != 1:
        raise ValueError('Matching flattened gradients required')
    if not 0 <= weight <= 1 or ratio <= 0:
        raise ValueError('Weight must be in [0,1], gradient ratio must be positive')
    if not torch.isfinite(supervised).all() or not torch.isfinite(distillation).all():
        raise FloatingPointError('Nonfinite component gradient')
    c2 = supervised.dot(supervised)
    nc, nk = c2.sqrt(), distillation.norm()
    dot = supervised.dot(distillation)
    projected = distillation
    scale = supervised.new_tensor(1.)
    if adaptive:
        projected = distillation - dot.clamp_max(0) / c2.clamp_min(1e-20) * supervised
        scale = (ratio * nc / projected.norm().clamp_min(1e-20)).clamp(max=1.)
    np = projected.norm()
    update = supervised + weight * scale * projected
    after = supervised.dot(projected)
    metrics = torch.stack([
        nc, nk, np, dot / (nc * nk).clamp_min(1e-20),
        after / (nc * np).clamp_min(1e-20), (dot < 0).float(),
        scale, weight * scale, weight * scale * np,
    ]).cpu().tolist()
    names = ['ctc_grad_norm', 'kd_grad_norm', 'projected_kd_grad_norm',
             'gradient_cosine_before', 'gradient_cosine_after', 'gradient_conflict',
             'gradient_balance', 'effective_kd_scale', 'kd_update_norm']
    return update, dict(zip(names, metrics))


def install_gradient(parameters, gradient):
    offset = 0
    for parameter in parameters:
        count = parameter.numel()
        parameter.grad = gradient[offset:offset + count].view_as(parameter)
        offset += count
    if offset != gradient.numel():
        raise ValueError('Gradient size does not match trainable parameters')


class StudentMonitor:
    """Training-only state monitor; no validation feedback enters optimization."""
    def __init__(self, decay=.95):
        self.decay = decay
        self.count = 0
        self.ctc_ema = None
        self.accuracy_ema = None

    def update(self, ctc, accuracy):
        self.count += 1
        self.ctc_ema = ctc if self.ctc_ema is None else self.decay * self.ctc_ema + (1-self.decay) * ctc
        self.accuracy_ema = accuracy if self.accuracy_ema is None else self.decay * self.accuracy_ema + (1-self.decay) * accuracy
        return {'student_ctc_ema': self.ctc_ema, 'student_train_accuracy_ema': self.accuracy_ema}

    def state_dict(self):
        return dict(self.__dict__)

    def load_state_dict(self, state):
        if state['decay'] != self.decay:
            raise ValueError('Monitor configuration changed during resume')
        self.__dict__.update(state)
