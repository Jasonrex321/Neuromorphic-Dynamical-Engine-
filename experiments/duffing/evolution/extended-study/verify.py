"""Check the extended study's files and replay its final test from the saved scores.

1. Checksums of the scaled-search and extended-study files listed in ../SHA256SUMS.txt.
2. The protocol hash in results.json, and the source and checkpoint hashes in protocol.json.
3. A replay of every frozen rule under every condition with alerts.py, compared with the saved
   per-trajectory counts and the totals in results.json.
4. The independent rescoring in rescore.py.
5. If the test data cache is present, the GRU scores recomputed from the frozen checkpoints for the
   primary condition, compared with scores.npz.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVO = HERE.parent
sys.path[:0] = [str(EVO), str(EVO / "scaled-search"), str(HERE)]

import numpy as np

import alerts as A
import rescore

CONDITIONS = ("nominal", "high_noise", "bias", "drift")
PARTS = ("in", "out")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_files():
    checked = 0
    for line in (EVO / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if not name.startswith(("extended-study/", "scaled-search/")):
            continue
        path = (EVO / name).resolve()
        if not path.is_relative_to(EVO):
            raise ValueError(f"Invalid path in checksum list: {name}")
        if sha(path) != expected:
            raise ValueError(f"Checksum differs: {name}")
        checked += 1
    print(f"{checked} study files match ../SHA256SUMS.txt.")


def check_protocol(protocol, results):
    digest = sha(HERE / "protocol.json")
    assert results["protocol_sha256"] == digest, "results.json was made with another protocol"
    for name, expected in protocol["source_sha256"].items():
        assert sha(HERE / name) == expected, f"{name} changed after the freeze"
    for root, key in ((HERE, "gru"), (EVO / "scaled-search", "scaled_gru")):
        for name, expected in protocol[key]["checkpoints"].items():
            assert sha(root / name) == expected, name
    print(f"Protocol {digest[:12]}..., its source files and its checkpoints match.")


def scores_for(key, saved, inputs):
    p = {name.removeprefix(f"{key}_p_"): saved[name].astype(np.float64)
         for name in saved.files if name.startswith(f"{key}_p_")}
    p |= {name.removeprefix(f"{key}_p_"): inputs[name].astype(np.float64)
          for name in inputs.files if name.startswith(f"{key}_p_")}
    return p


def replay(protocol, results, saved, inputs):
    for condition in CONDITIONS:
        for part in PARTS:
            key = f"{condition}_{part}"
            record = {name: inputs[f"{key}_{name}"].astype(np.int64) if name in ("leads", "switch")
                      else inputs[f"{key}_{name}"] for name in ("available", "leads", "switch")}
            p = scores_for(key, saved, inputs)
            expected = results["results"][f"{condition}/{part}"]["metrics"]
            for name, rule in protocol["rules"].items():
                if "source" in rule:
                    score = p[rule["source"]]
                else:
                    sources = {"gru": {"t": p["extended_gru"]}}
                    if "variant" in rule:
                        sources[rule["variant"]] = {"t": p[rule["variant"]]}
                    score = A.method_scores(rule, sources, "t")
                counts, leads = A.score_rule(score, record, rule)
                np.testing.assert_array_equal(counts, saved[f"{key}_counts_{name}"], err_msg=f"{key}: {name}")
                actual = A.summarize(counts, leads)
                for field in ("hits", "events", "uncredited", "alerts", "uncredited_per100", "median_lead"):
                    if actual[field] != expected[name][field]:
                        raise ValueError(f"{key}: {name}: {field} differs from results.json")
    print(f"Replayed {len(protocol['rules'])} rules x {len(CONDITIONS) * len(PARTS)} conditions with alerts.py: "
          "counts and totals match.")


def recompute_scores(protocol, saved):
    import data as D
    if not (D.CACHE / "final_in_nominal_est10.npz").exists():
        print("Test data cache not present; skipped recomputing the GRU scores.")
        return
    import torch
    import search as S
    torch.set_num_threads(1)
    record = D.load("final_in_nominal_est10")
    models = []
    for name in protocol["gru"]["checkpoints"]:
        model = S.Model(S.Config(**protocol["gru"]["cfg"]))
        model.load_state_dict(torch.load(HERE / name, weights_only=True))
        models.append(model.eval())
    p = np.mean([S.probability(m, record) for m in models], axis=0).astype(np.float32)
    np.testing.assert_array_equal(np.isnan(p), np.isnan(saved["nominal_in_p_extended_gru"]))
    np.testing.assert_array_equal(np.nan_to_num(p), np.nan_to_num(saved["nominal_in_p_extended_gru"]))
    print("GRU scores recomputed from the frozen checkpoints match scores.npz for the primary condition.")


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    results = json.loads((HERE / "results.json").read_text())
    check_files()
    check_protocol(protocol, results)
    saved, inputs = np.load(HERE / "scores.npz"), np.load(HERE / "test_inputs.npz")
    replay(protocol, results, saved, inputs)
    rescore.main()
    recompute_scores(protocol, saved)
    print("Primary:", results["primary"]["conclusion"]["recall"] + ";", results["primary"]["conclusion"]["alerts"] + ".")


if __name__ == "__main__":
    main()
