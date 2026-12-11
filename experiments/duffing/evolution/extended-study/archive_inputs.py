"""Save the test inputs that scores.npz lacks, so the final test can be rescored without the data cache.

final_test.py saved the GRU scores, Direct Physics 64 with the 0.10 estimator, and the per-trajectory counts.
The frozen physics and combined rules use other Direct Physics variants, and rescoring also needs the
availability, lead and switch arrays. This script copies them from the cached test data into test_inputs.npz.
It was run once, after the final test. It changes no result.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVO = HERE.parent
sys.path[:0] = [str(EVO), str(HERE)]

import numpy as np

import data as D
from search_gru import unpack

CONDITIONS = ("nominal", "high_noise", "bias", "drift")
PARTS = ("in", "out")
ESTIMATORS = ("est10", "est17", "est25")


def cache_name(condition, part, est):
    prefix = f"final_{part}_drift" if condition == "drift" else f"final_{part}"
    return f"{prefix}_{condition}_{est}"


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    variants = sorted({r["variant"] for r in protocol["rules"].values() if "variant" in r}
                      | {r["source"] for r in protocol["rules"].values()
                         if r.get("source", "").startswith("physics")})
    saved, digests = {}, {}
    for condition in CONDITIONS:
        for part in PARTS:
            recs = {}
            for est in ESTIMATORS:
                name = cache_name(condition, part, est)
                with (D.CACHE / f"{name}.npz").open("rb") as stream:
                    digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
                recs[est] = D.load(name)
            rec = recs["est10"]
            for r in recs.values():
                for key in ("available", "leads", "switch", "groups"):
                    assert np.array_equal(r[key], rec[key]), key
            key = f"{condition}_{part}"
            assert np.abs(rec["leads"]).max() < 128 and np.abs(rec["switch"]).max() < 128
            saved[f"{key}_available"] = rec["available"]
            saved[f"{key}_leads"] = rec["leads"].astype(np.int8)
            saved[f"{key}_switch"] = rec["switch"].astype(np.int8)
            saved[f"{key}_groups"] = rec["groups"]
            for v in variants:
                nodes, est = v.removeprefix("physics").split("_")
                saved[f"{key}_p_{v}"] = unpack(recs[est][f"physics{nodes}"], rec).astype(np.float32)
            print(key, len(rec["groups"]), "trajectories", flush=True)
    np.savez_compressed(HERE / "test_inputs.npz", **saved)
    (HERE / "test_inputs.json").write_text(json.dumps(dict(
        note=__doc__.strip(), physics_variants=variants, cache_sha256=digests), indent=2) + "\n")


if __name__ == "__main__":
    main()
