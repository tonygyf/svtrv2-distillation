"""Verify unchanged starting function, refined shallow routing and MSR time axes."""
import json
import torch
from reproduction.textzoom.aligned.components import official_components
from reproduction.textzoom.early_neck.model import NeckRecognizer as EarlyRecognizer
from .model import NeckRecognizer


def main():
    torch.set_num_threads(2)
    base, _, _, _ = official_components()
    before = torch.get_rng_state().clone()
    model = NeckRecognizer(base, 'freq', 42).eval()
    assert torch.equal(before, torch.get_rng_state())
    reference_base, _, _, _ = official_components()
    reference = EarlyRecognizer(reference_base, 'safm', 42).eval()
    early_state = reference.neck.state_dict()
    assert all(torch.equal(model.neck.state_dict()[k], v) for k, v in early_state.items())
    observed = {}
    handle0 = base.encoder.stages[0].register_forward_hook(
        lambda module, args, output: observed.update(refined=output[0]))
    handle1 = model.neck.fusion.register_forward_pre_hook(
        lambda module, args: observed.update(fused_shallow=args[1]))
    for h, w in [(64,64), (48,96), (40,112), (32,128), (32,384)]:
        x = torch.randn(1,3,h,w)
        with torch.no_grad():
            actual, expected = model(x), reference(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual.shape[1] == w//4 and torch.isfinite(actual).all()
        assert observed['refined'] is observed['fused_shallow']
        assert model.shallow is None
    model.zero_grad(set_to_none=True)
    model(torch.randn(2,3,32,128)).square().mean().backward()
    for name in ('early', 'fusion'):
        grads = [p.grad for p in getattr(model.neck, name).parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads) > 0, name
    handle0.remove(); handle1.remove()
    print(json.dumps(dict(initial_output_exact_to_early=True, early_weights_exact=True,
        refined_tensor_feeds_encoder_and_fusion=True, rng_preserved=True,
        msr_time_axes_preserved=True, finite_nonzero_early_and_fusion_gradients=True,
        neck_parameters=sum(p.numel() for p in model.neck.parameters()))))


if __name__ == '__main__':
    main()
