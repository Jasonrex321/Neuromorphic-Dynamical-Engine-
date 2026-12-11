"""Rescore the re-test with the extended study's independent alert counting (../extended-study/rescore.py).

That implementation imports none of the study code: it is a loop over time, vectorised over trajectories, written
from the definitions. This script uses its run_rule, totals and bootstrap on the scores and row arrays that
final_test.py saved, compares every rule x condition cell with the saved per-trajectory counts and the totals in
results.json, and recomputes the primary comparison with its bootstrap interval. It writes rescore.json.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
HERE = Path(os.environ.get("PHYSICS_TUNING_OUT", SRC))
_spec = importlib.util.spec_from_file_location("independent", SRC.parent / "extended-study" / "rescore.py")
independent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(independent)
CONDITIONS, PARTS, CLIP = independent.CONDITIONS, independent.PARTS, independent.CLIP


def rule_score(rule, p):
    if rule["method"] == "gru":
        return p["gru"]
    if rule["method"] == "physics":
        return p[rule["variant"]]
    g, ph, w = p["gru"], p[rule["variant"]], float(rule["w"])
    if rule["mode"] == "mean":
        return w * g + (1 - w) * ph
    g, ph = np.clip(g, CLIP, 1 - CLIP), np.clip(ph, CLIP, 1 - CLIP)
    z = w * np.log(g / (1 - g)) + (1 - w) * np.log(ph / (1 - ph))
    return 1 / (1 + np.exp(-z))


def main():
    protocol_bytes = (HERE / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    results = json.loads((HERE / "results.json").read_text())
    assert results["protocol_sha256"] == hashlib.sha256(protocol_bytes).hexdigest()
    saved = np.load(HERE / "scores.npz")
    report = dict(rules=len(protocol["rules"]), cells=0, counts_identical=0, totals_identical=0, differences=[])
    primary_counts = {}
    for condition in CONDITIONS:
        for part in PARTS:
            key = f"{condition}_{part}"
            available = saved[f"{key}_rows_available"]
            leads = saved[f"{key}_rows_leads"].astype(np.int64)
            switch = saved[f"{key}_rows_switch"].astype(np.int64)
            p = {name.removeprefix(f"{key}_p_"): saved[name].astype(np.float64)
                 for name in saved.files if name.startswith(f"{key}_p_")}
            expected = results["results"][f"{condition}/{part}"]["metrics"]
            for name, rule in protocol["rules"].items():
                counts, credited = independent.run_rule(rule_score(rule, p), available, leads, switch, rule)
                report["cells"] += 1
                same = np.array_equal(counts, saved[f"{key}_counts_{name}"])
                report["counts_identical"] += int(same)
                mine, theirs = independent.totals(counts, credited), expected[name]
                agree = all(mine[f] == theirs[f] for f in ("hits", "events", "uncredited", "alerts", "median_lead")) \
                    and np.isclose(mine["uncredited_per100"], theirs["uncredited_per100"], rtol=0, atol=1e-12)
                report["totals_identical"] += int(agree)
                if not (same and agree):
                    rows = int((counts != saved[f"{key}_counts_{name}"]).any(1).sum())
                    report["differences"].append(dict(condition=key, rule=name, trajectories_differing=rows,
                                                      rescored=mine, reported={f: theirs[f] for f in mine}))
                if f"{condition}/{part}" == protocol["primary"]["condition"]:
                    primary_counts[name] = counts
            print(key, "rescored", flush=True)
    a, b = protocol["primary"]["comparison"].split(" - ")
    groups = saved[f"{protocol['primary']['condition'].replace('/', '_')}_rows_groups"]
    mine = independent.bootstrap(primary_counts[a], primary_counts[b], groups, protocol["bootstrap_seed"])
    theirs = results["primary"]["result"]
    report["primary"] = dict(rescored=mine, reported={f: theirs[f] for f in mine},
                             identical=bool(all(np.allclose(mine[f], theirs[f], rtol=0, atol=1e-9) for f in mine)))
    report["passed"] = report["counts_identical"] == report["cells"] == report["totals_identical"] \
        and report["primary"]["identical"]
    (HERE / "rescore.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['counts_identical']}/{report['cells']} rule x condition cells have identical per-trajectory "
          f"counts; {report['totals_identical']} have identical totals; primary interval identical: "
          f"{report['primary']['identical']}")
    if not report["passed"]:
        raise SystemExit("the independent rescoring differs; see rescore.json")


if __name__ == "__main__":
    main()
