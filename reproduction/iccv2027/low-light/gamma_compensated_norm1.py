"""Scan gamma-compensated epsilon on the frozen six stage-0 Post-LN layers."""
from collections import defaultdict
from math import sqrt
import json
from pathlib import Path

import numpy as np
import torch
from dark_probe import example
from infer import PRETRAIN, finish, load, record
from protocol import OUT, ROOT, digest, stats

KEY = "gamma-compensated-norm1"
LEVELS = (1, 20)

@torch.inference_mode()
def run():
    source = Path(__file__).with_name(KEY + "-protocol.json")
    assert digest(source) == source.with_suffix(".sha256").read_text().split()[0]
    spec = json.loads(source.read_text())
    assert digest(__file__) == spec["script_sha256"]
    for path, field in [(ROOT/"diagnostics.py", "degradation_code_sha256"),
                        (ROOT/"dark_probe.py", "preprocessing_code_sha256"),
                        (OUT/"valid.json", "manifest_sha256"),
                        (PRETRAIN["svtr"]/"best.pth", "checkpoint_sha256"),
                        (PRETRAIN["svtr"]/"config.yml", "config_sha256")]:
        assert digest(path) == spec[field], str(path)
    baseline_path = ROOT/"archive-dark-probe/predictions.jsonl"
    assert digest(baseline_path) == spec["archived_predictions_sha256"]
    records = json.loads((OUT/"valid.json").read_text())["records"]
    assert len(records) == len({r["id"] for r in records}) == 5000
    baseline = {}
    for line in baseline_path.read_text().splitlines():
        row = json.loads(line)
        if row["k"] in LEVELS and row["setting"] == "default":
            baseline[row["id"], row["k"]] = row
    assert len(baseline) == 10000
    smoke_ids = {r["id"] for r in [r for r in records if
                 all(baseline[r["id"], k]["pred"] for k in LEVELS)][:100]}
    diagnostic_ids = set(sorted(r["id"] for r in records)[:500])
    assert len(smoke_ids) == 100
    model, _, decode = load("svtr", "cuda")
    layers = {name: model.encoder.get_submodule(name) for name in spec["layers"]}
    original = {key: layer.weight.clone() for key, layer in layers.items()}
    for key, layer in layers.items():
        assert isinstance(layer, torch.nn.LayerNorm)
        assert layer.eps == spec["layers"][key]["default_epsilon"]

    def set_arm(c):
        for name, layer in layers.items():
            prior = spec["layers"][name]
            layer.eps = (c * prior["sigma_clean_p50"])**2 if c else prior["default_epsilon"]
            layer.weight.copy_(original[name] * sqrt(1+c*c))

    def score(item, k, diagnostic):
        evidence = {}
        def hook(name, layer):
            def collect(_layer, inputs, output):
                x = inputs[0].reshape(-1, output.shape[-1]).float()
                y = output.reshape_as(x).float()
                indices = torch.linspace(0,len(x)-1,min(16,len(x)),device=x.device).long()
                sig, amp = [a[indices].std(dim=-1,unbiased=False) for a in (x,y)]
                evidence[name] = (sig.cpu().numpy(), amp.cpu().numpy())
            return layer.register_forward_hook(collect)
        handles = [hook(name, layer) for name,layer in layers.items()] if diagnostic else []
        try:
            raw = model(example(item,k).cuda())
            assert torch.isfinite(raw).all(), (item["id"], k)
            pred, conf = decode(raw)[0]
            return record(item["id"], item["gt"], pred, conf, k=k), evidence
        finally:
            for handle in handles:
                handle.remove()

    folder = OUT/KEY
    folder.mkdir(parents=True,exist_ok=True)
    smoke = {}
    scores = {}
    passing = []
    all_rows = []
    for c in spec["c"]:
        set_arm(c)
        smoke[c] = {k: sum(bool(score(item,k,False)[0]["pred"])
                          for item in records if item["id"] in smoke_ids) for k in LEVELS}
        (folder/"smoke.json").write_text(json.dumps(smoke,indent=2)+"\n")
        assert all(n == 100 for n in smoke[c].values()), smoke
    print("Smoke passed: both 100-image conditions, all four settings.",flush=True)

    diagnostics = {}
    for c in [0, *spec["c"]]:
        set_arm(c)
        rows = []
        sampled = defaultdict(list)
        for i, item in enumerate(records, 1):
            diagnostic = item["id"] in diagnostic_ids
            if not c and not diagnostic:
                continue
            for k in LEVELS:
                result, evidence = score(item,k,diagnostic)
                prior = baseline[item["id"],k]
                assert prior["gt"] == item["gt"]
                if not c:
                    assert result["pred"] == prior["pred"], (item["id"], k)
                else:
                    rows.append(dict(c=c, **result))
                for key, pair in evidence.items():
                    sampled[key,k].append(np.stack(pair))
            if c and i % 500 == 0:
                print(f"c={c}: {i}/5000",flush=True)
        diagnostics[c] = {}
        for name in layers:
            clean_sigma = spec["layers"][name]["sigma_clean_p50"]
            dark_input,dark_output = np.concatenate(sampled[name,20],axis=1)
            _,clean_output = np.concatenate(sampled[name,1],axis=1)
            low = dark_output[dark_input <= clean_sigma/3]
            diagnostics[c][name] = dict(k20_out_sigma_p50=float(np.median(dark_output)),
                clean_out_sigma_p50=float(np.median(clean_output)), dark_low_sigma_tokens=len(low),
                dark_low_to_clean_output_ratio=float(np.median(low)/np.median(clean_output)) if len(low) else None)
        if not c:
            continue
        all_rows.extend(rows)
        per = {}
        for k in LEVELS:
            selected = [r for r in rows if r["k"] == k]
            comparison = [baseline[r["id"],k] for r in selected]
            delta = sum(int(x["correct"])-int(y["correct"]) for x,y in zip(selected,comparison,strict=True))
            assert len(selected) == 5000
            per[k] = dict(**stats(selected), baseline=stats(comparison),delta_pp=delta/50)
        scores[c] = per
        if abs(per[1]["delta_pp"]) <= .3 and per[20]["delta_pp"] >= 1.0:
            passing.append(c)
        (folder/"progress.json").write_text(json.dumps(dict(scores=scores,diagnostics=diagnostics),indent=2)+"\n")
    finish(KEY,all_rows,dict(scores=scores,diagnostics=diagnostics,smoke=smoke,
        protocol_sha256=digest(source),manifest_sha256=spec["manifest_sha256"],
        passing_c=passing, L1_authorized=False),"svtr","cuda","U14M training-side 5000 Dev")

if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
