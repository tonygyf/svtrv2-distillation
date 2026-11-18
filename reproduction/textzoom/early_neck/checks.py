import json
import torch
from reproduction.textzoom.aligned.components import official_components
from reproduction.textzoom.fused_necks.model import NeckRecognizer as RetainedRecognizer
from .model import NeckRecognizer


def main():
    torch.set_num_threads(2)
    base, _, _, _ = official_components()
    base.eval()
    rows = []
    for mode in ('safm', 'plain'):
        state = torch.get_rng_state().clone()
        model = NeckRecognizer(base, mode, 42).eval()
        assert torch.equal(state, torch.get_rng_state())
        retained = RetainedRecognizer(torch.nn.Identity(), 'safm_lsk', 42).neck
        assert all(torch.equal(v, retained.state_dict()[k]) for k, v in model.neck.retained.state_dict().items())
        for h, w in [(64,64), (48,96), (40,112), (32,128), (32,384)]:
            x = torch.randn(1,3,h,w)
            with torch.inference_mode():
                expected, actual = base(x), model(x)
            assert torch.equal(expected, actual) and actual.shape[1] == w//4
        opt = torch.optim.SGD(model.neck.early.parameters(), lr=.01)
        for _ in range(3):
            opt.zero_grad()
            model.neck.early(torch.randn(2,128,8,32)).square().mean().backward()
            opt.step()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
                   for p in model.neck.early.parameters())
        rows.append(dict(mode=mode,early_parameters=sum(p.numel() for p in model.neck.early.parameters()),
                         total_neck_parameters=sum(p.numel() for p in model.neck.parameters())))
        model.handle.remove()
    assert rows[0]['early_parameters'] == rows[1]['early_parameters']
    print(json.dumps(dict(rows=rows,initial_logits_exact=True,msr_axes_preserved=True,
                         early_gradients_finite_active=True,retained_weights_exact=True)))


if __name__ == '__main__':
    main()
