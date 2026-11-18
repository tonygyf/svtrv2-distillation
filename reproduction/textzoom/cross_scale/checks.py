"""Check retained initialization, MSR time axes and shallow-path gradients."""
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
    for mode in ('freq', 'plain'):
        state = torch.get_rng_state().clone()
        model = NeckRecognizer(base, mode, 42).eval()
        assert torch.equal(state, torch.get_rng_state())
        retained = RetainedRecognizer(torch.nn.Identity(), 'safm_lsk', 42).neck
        assert all(torch.equal(v, retained.state_dict()[k]) for k, v in model.neck.retained.state_dict().items())
        for h, w in [(64, 64), (48, 96), (40, 112), (32, 128), (32, 384)]:
            x = torch.randn(1, 3, h, w)
            with torch.inference_mode():
                expected = base(x)
                actual = model(x)
            assert torch.equal(expected, actual)
            assert actual.shape[1] == w // 4 and model.shallow is None
        opt = torch.optim.SGD(model.neck.parameters(), lr=.01)
        for _ in range(3):
            opt.zero_grad()
            shallow = torch.randn(2, 128, 8, 32, requires_grad=True)
            model.neck(torch.randn(2, 256, 4, 32), shallow).square().mean().backward()
            opt.step()
        assert shallow.grad.abs().sum() > 0
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.neck.parameters())
        assert all(p.grad.abs().sum() > 0 for p in model.neck.parameters())
        rows.append(dict(mode=mode,neck_parameters=sum(p.numel() for p in model.neck.parameters()),
                         fusion_parameters=sum(p.numel() for p in model.neck.fusion.parameters())))
        model.handle.remove()
    print(json.dumps(dict(rows=rows,initial_logits_exact=True,retained_weights_exact=True,
                         rng_preserved=True,all_msr_time_axes=True,shallow_gradient=True)))


if __name__ == '__main__':
    main()
