"""Fixed stage-0 six-layer epsilon probe on 5,000 training-side Dev images."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dark_probe import example
from infer import PRETRAIN, finish, load, record
from protocol import OUT, ROOT, digest, stats

KEY = "stage0-all-norm1"
LEVELS = (1, 20)


def run():
    protocol_path = Path(__file__).resolve().with_name(KEY + "-protocol.json")
    spec = json.loads(protocol_path.read_text())
    frozen_digest = protocol_path.with_suffix(".sha256").read_text().split()[0]
    assert digest(protocol_path) == frozen_digest
    assert digest(__file__) == spec["script_sha256"]
    assert digest(ROOT / "diagnostics.py") == spec["degradation_code_sha256"]
    assert digest(ROOT / "dark_probe.py") == spec["preprocessing_code_sha256"]

    archive = ROOT / "archive-dark-probe"
    manifest = OUT / "valid.json"
    assert digest(manifest) == spec["manifest_sha256"]
    assert digest(archive / "result.json") == spec["archived_result_sha256"]
    assert digest(archive / "predictions.jsonl") == spec["archived_predictions_sha256"]
    assert digest(PRETRAIN["svtr"] / "best.pth") == spec["checkpoint_sha256"]
    assert digest(PRETRAIN["svtr"] / "config.yml") == spec["config_sha256"]
    records = json.loads(manifest.read_text())["records"]
    assert len(records) == len({r["id"] for r in records}) == 5000
    archived_predictions = {}
    with (archive / "predictions.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            if r["k"] in LEVELS and r["setting"] == "default":
                archived_predictions[r["id"], r["k"]] = r
    assert len(archived_predictions) == 10000
    assert all(archived_predictions[r["id"], k]["gt"] == r["gt"] for r in records for k in LEVELS)

    diagnostic_ids = sorted((r["id"] for r in records),
                            key=lambda x: hashlib.sha256(x.encode()).digest())[:500]
    diagnostic_set = set(diagnostic_ids)
    assert hashlib.sha256("\n".join(diagnostic_ids).encode()).hexdigest() == spec["diagnostics"]["ids_sha256"]
    model, _, decode = load("svtr", "cuda")
    layer_names = tuple(spec["layers"])
    layers = [model.encoder.get_submodule(name) for name in layer_names]
    assert all(isinstance(layer, torch.nn.LayerNorm) and layer.eps == spec["layers"][name]["default_epsilon"]
               for name, layer in zip(layer_names, layers))
    candidates = spec["c"]
    epsilon = {"default": [layer.eps for layer in layers],
               **{str(c): [(c * spec["layers"][name]["sigma_clean_p50"])**2 for name in layer_names]
                  for c in candidates}}

    def run_pair(images, diagnostic):
        output_tokens = []
        def collect(_, __, out):
            tokens = out.reshape(-1, out.shape[-1]).float()
            marks = torch.linspace(0, len(tokens) - 1, min(16, len(tokens)), device=out.device).long()
            output_tokens.append(tokens[marks])

        hooks = [layer.register_forward_hook(collect) for layer in layers] if diagnostic else []
        try:
            decoded = []
            for image in images:
                probs = model(image)
                assert torch.isfinite(probs).all()
                decoded.append(decode(probs)[0])
            if not diagnostic:
                return decoded, None
            assert len(output_tokens) == 12
            clean, dark = map(torch.stack, (output_tokens[:6], output_tokens[6:]))
            raw = torch.stack((dark.std(dim=-1, unbiased=False), F.cosine_similarity(dark, clean, dim=-1),
                               clean.std(dim=-1, unbiased=False)), dim=-1).cpu().numpy()
            assert np.isfinite(raw).all()
            return decoded, raw
        finally:
            for hook in hooks:
                hook.remove()

    rows = []
    raw_stats = {arm: [] for arm in epsilon}
    captured_ids = []
    for i, item in enumerate(records, 1):
        images = [example(item, k).cuda() for k in LEVELS]
        sample_id = item["id"]
        diagnose = sample_id in diagnostic_set
        if diagnose:
            captured_ids.append(sample_id)
        for arm, values in epsilon.items():
            if arm == "default" and not diagnose:
                continue
            for layer, eps in zip(layers, values):
                layer.eps = eps
            decoded, sample_stats = run_pair(images, diagnose)
            if diagnose:
                raw_stats[arm].append(sample_stats)
            if arm == "default":
                for k, (pred, _) in zip(LEVELS, decoded):
                    assert pred == archived_predictions[sample_id, k]["pred"], (sample_id, k, pred)
            else:
                for k, (pred, conf) in zip(LEVELS, decoded):
                    rows.append(record(sample_id, item["gt"], pred, conf, k=k, c=float(arm)))
        if i % 500 == 0:
            print(f"{i}/5000, paired predictions scored for all three settings", flush=True)

    assert len(captured_ids) == 500 and set(captured_ids) == diagnostic_set
    summaries = {}
    passed = []
    for c in candidates:
        scores = {}
        for k in LEVELS:
            current = [r for r in rows if r["c"] == c and r["k"] == k]
            assert len(current) == 5000
            baseline = [archived_predictions[r["id"], k] for r in current]
            count_delta = sum(int(a["correct"]) - int(b["correct"]) for a, b in zip(current, baseline))
            scores[str(k)] = dict(**stats(current), baseline=stats(baseline),
                                  delta_correct=count_delta, delta_pp=count_delta / 50)
        summaries[str(c)] = scores
        if abs(scores["1"]["delta_correct"]) <= 15 and scores["20"]["delta_correct"] >= 50:
            passed.append(c)

    diagnostics = {}
    archive_arrays = {"image_ids": captured_ids, "layer_names": layer_names}
    for arm, samples in raw_stats.items():
        array = np.stack(samples)
        archive_arrays[arm] = array
        diagnostics[arm] = {}
        for ix, name in enumerate(layer_names):
            sigma, cosine, clean_std = array[:, ix, :, :].reshape(-1, 3).T
            diagnostics[arm][name] = {
                "tokens": len(sigma), "dark_sigma_mean": float(sigma.mean()),
                "dark_sigma_p10_p50_p90": np.quantile(sigma, [0.1, 0.5, 0.9]).tolist(),
                "clean_sigma_p10_p50_p90": np.quantile(clean_std, [0.1, 0.5, 0.9]).tolist(),
                "paired_clean_cosine_mean": float(cosine.mean()),
                "paired_clean_cosine_p10_p50_p90": np.quantile(cosine, [0.1, 0.5, 0.9]).tolist(),
            }
    diagnostic_file = OUT / KEY / "token-diagnostics.npz"
    diagnostic_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(diagnostic_file, **archive_arrays)
    finish(KEY, rows, dict(
        motivated_by="layer_quartile_analysis_20261204", protocol_sha256=frozen_digest,
        manifest_sha256=spec["manifest_sha256"], baseline_archive_sha256=spec["archived_predictions_sha256"],
        replay_verified_baseline_images=500, unique_images=len(records), scores=summaries, passing_c=passed,
        epsilon={a: dict(zip(layer_names, e)) for a, e in epsilon.items()},
        diagnostics=dict(n_images=500, levels=LEVELS, archive_sha256=digest(diagnostic_file), layers=diagnostics)),
        "svtr", "cuda", "U14M training-side 5000 Dev")


if __name__ == "__main__":
    torch.set_num_threads(2)
    with torch.inference_mode():
        run()
