"""Generate the re-test trajectories and score the frozen rules in protocol.json once.

Run it only after reading protocol.json: python -B final_test.py --confirm <SHA-256 of protocol.json>

The GRU and its rules are the extended study's, unchanged. Direct Physics, its combination with the GRU and the
calibrated (hybrid) score use the knobs and rules frozen by tune.py. The test trajectories are new (seeds in
protocol.json); the settings are those of the extended study's final test.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
EVO = SRC.parent
EXT = EVO / "extended-study"
HERE = Path(os.environ.get("PHYSICS_TUNING_OUT", SRC))  # protocol and results
sys.path[:0] = [str(EVO), str(EVO / "scaled-search"), str(EXT), str(SRC)]

import numba
import numpy as np
import scipy
import torch

import alerts as A
import inputs as I
import physics as P
import search as S

CONDITIONS = {"nominal": dict(noise=.10), "high_noise": dict(noise=.25), "bias": dict(noise=.10, bias=1.05)}
GRU_EST = .10


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensemble(cfg, files, root):
    members = []
    for name, digest in files.items():
        assert sha(root / name) == digest, name
        model = S.Model(S.Config(**cfg))
        model.load_state_dict(torch.load(root / name, weights_only=True))
        members.append(model.eval())
    return members


def build(rows, workers):
    for part, rs in rows.items():
        I.build(rs, CONDITIONS, f"retest_{part}", workers,
                gru={c: dict(kw, est_sd=GRU_EST, node_powers=()) for c, kw in CONDITIONS.items()})
        I.build(rs, {"drift": dict(noise=.10)}, f"retest_{part}_drift", workers, drift=True,
                gru={"drift": dict(noise=.10, est_sd=GRU_EST, node_powers=())})


def load(part, condition):
    prefix = f"retest_{part}_drift" if condition == "drift" else f"retest_{part}"
    return I.load(f"{prefix}_{condition}"), I.load(f"{prefix}_{condition}_gru")


def rule_scores(rule, scores):
    assert "source" not in rule, rule
    sources = {name: {"t": p} for name, p in scores.items()}
    return A.method_scores(rule, sources, "t")


def conclude(p):
    def word(ci, more, fewer, what):
        return more if ci[0] > 0 else fewer if ci[1] < 0 else f"no clear difference in {what}"
    return dict(recall=word(p["recall_pp_ci"], "the GRU gives more timely warnings",
                            "the GRU gives fewer timely warnings", "timely warnings"),
                alerts=word(p["uncredited_per100_ci"], "the GRU gives more uncredited alerts",
                            "the GRU gives fewer uncredited alerts", "uncredited alerts"),
                note="an interval containing 0 is no clear difference, not equivalence")


def pairs(rules):
    caps = [f"cap{c:g}" for c in A.CAPS]
    out = [(f"gru_{c}", f"physics_{c}") for c in caps]
    out += [(f"combined_{c}", f"{m}_{c}") for c in caps for m in ("gru", "physics")]
    out += [(f"hybrid_{c}", "physics_" + c) for c in caps] + [(f"gru_{c}", f"hybrid_{c}") for c in caps]
    lead = f"_cap4_lead{A.LEAD_FLOOR}"
    out += [(f"gru{lead}", f"physics{lead}"), (f"gru{lead}", f"hybrid{lead}"),
            ("physics_cap4", "physics_ext_cap4"), ("combined_cap4", "combined_ext_cap4"),
            ("gru_cap4", "physics_ext_cap4")]
    return [(a, b) for a, b in out if a in rules and b in rules]


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", required=True, help="SHA-256 of the protocol.json you have read")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if (HERE / "results.json").exists():
        raise SystemExit("results.json exists; this test is meant to run once")
    protocol_sha = sha(HERE / "protocol.json")
    if args.confirm != protocol_sha:
        raise SystemExit(f"--confirm does not match protocol.json ({protocol_sha}); read the protocol first")
    protocol = json.loads((HERE / "protocol.json").read_text())
    if protocol.get("version") != 3:
        raise SystemExit("protocol.json is not version 3")
    for name, digest in protocol["source_sha256"].items():
        if sha(SRC / name) != digest:
            raise SystemExit(f"{name} changed after the freeze")

    gru = ensemble(protocol["gru"]["cfg"], protocol["gru"]["checkpoints"], EXT)
    knobs = P.from_dict(protocol["physics"]["knobs"])
    ext_knobs = P.from_dict(protocol["physics_ext"]["knobs"])
    model = P.Calibration.from_json(protocol["hybrid"]["calibration"])
    rows = {"in": [r for r in protocol["trajectories"] if not r["id"].startswith("retest_out")],
            "out": [r for r in protocol["trajectories"] if r["id"].startswith("retest_out")]}
    build(rows, args.workers)

    PAIRS = pairs(protocol["rules"])
    PRIMARY = protocol["primary"]
    output = dict(protocol_sha256=protocol_sha,
                  versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                torch=torch.__version__, numba=numba.__version__),
                  trajectories={k: sum(r["n"] for r in v) for k, v in rows.items()}, results={})
    saved = {}
    for condition in ("nominal", "high_noise", "bias", "drift"):
        for part in ("in", "out"):
            rec, grec = load(part, condition)
            for k in I.ROW_KEYS:
                assert np.array_equal(rec[k], grec[k]), k
            flat, extra = P.score(rec, knobs, features=True)
            scores = dict(gru=np.mean([S.probability(m, grec) for m in gru], axis=0),
                          tuned=P.unpack(flat, rec), hybrid=P.unpack(model(flat, extra), rec),
                          ext=P.unpack(P.score(rec, ext_knobs), rec))
            groups = rec["groups"]
            counts, table = {}, {}
            for name, rule in protocol["rules"].items():
                p = rule_scores(rule, scores)
                c, leads = A.score_rule(p, rec, rule)
                counts[name] = c
                per = {g: A.summarize(*A.score_rule(p, rec, rule, groups == g)) for g in np.unique(groups)}
                table[name] = A.summarize(c, leads) | dict(
                    settings_under_cap=sum(m["uncredited_per100"] <= 5 for m in per.values()), settings=per)
            rng = np.random.default_rng(protocol["bootstrap_seed"])
            idx = np.concatenate([rng.choice(i, (10000, len(i))).astype(np.int32) for g in np.unique(groups)
                                  for i in [np.flatnonzero(groups == g)]], axis=1)

            def paired(a, b):
                A_ = np.concatenate([counts[a][idx[k:k + 500]].sum(1) for k in range(0, len(idx), 500)])
                B_ = np.concatenate([counts[b][idx[k:k + 500]].sum(1) for k in range(0, len(idx), 500)])
                d = 100 * (A_[:, 0] / A_[:, 1] - B_[:, 0] / B_[:, 1])
                u = 1600 * (A_[:, 2] / A_[:, 4] - B_[:, 2] / B_[:, 4])
                sa, sb = counts[a].sum(0), counts[b].sum(0)
                return dict(recall_pp=100 * float(sa[0] / sa[1] - sb[0] / sb[1]),
                            recall_pp_ci=np.quantile(d, [.025, .975]).tolist(),
                            uncredited_per100=float(1600 * (sa[2] / sa[4] - sb[2] / sb[4])),
                            uncredited_per100_ci=np.quantile(u, [.025, .975]).tolist())

            # diagnostic chosen on test data: threshold sweep with the cap-4 rule shape fixed
            curves = {}
            for m in ("gru", "physics", "combined", "hybrid", "physics_ext"):
                rule = protocol["rules"][f"{m}_cap4"]
                p = rule_scores(rule, scores)
                values = A.prepared(p, rec["available"], rule["alpha"])[rec["available"]]
                grid = np.unique(np.quantile(values, np.r_[np.linspace(0, .9, 60), np.linspace(.9, 1, 341)]))
                points = []
                for t in grid:
                    mm = A.summarize(*A.score_rule(p, rec, rule, threshold=t))
                    points.append([float(t), mm["uncredited_per100"], mm["recall"], mm["median_lead"], mm["hits"]])
                matched = {}
                for rate in (2, 2.5, 3, 4, 5):
                    ok = [q for q in points if q[1] <= rate]
                    best = max(ok, key=lambda q: q[4]) if ok else None
                    matched[str(rate)] = best and dict(threshold=best[0], uncredited_per100=best[1], recall=best[2],
                                                       median_lead=best[3], hits=best[4])
                curves[m] = dict(points=points, matched=matched)

            label = f"{condition}/{part}"
            comparisons = {}
            for a, b in PAIRS:
                name = f"{a} - {b}"
                primary = label == PRIMARY["condition"] and name == PRIMARY["comparison"]
                comparisons[name] = paired(a, b) | dict(role="primary" if primary else "exploratory")
                if primary:
                    output["primary"] = dict(PRIMARY, result=comparisons[name], conclusion=conclude(comparisons[name]))
            output["results"][label] = dict(metrics=table, paired=comparisons, diagnostic_curves=curves)
            prefix = f"{condition}_{part}"
            saved.update({f"{prefix}_counts_{k}": v for k, v in counts.items()})
            # float64 for the continuous physics scores (tuned, hybrid); float32 for the GRU, as in the extended
            # study, and for ext, whose values are multiples of 1/16 and so exact in float32
            saved.update({f"{prefix}_p_{k}": v.astype(np.float64 if k in ("tuned", "hybrid") else np.float32)
                          for k, v in scores.items()})
            saved.update({f"{prefix}_rows_{k}": rec[k] for k in I.ROW_KEYS})
            print(label, flush=True)
            for name, m in table.items():
                print(f"  {name:22s} {m['hits']}/{m['events']} recall {100 * m['recall']:.2f}% uncredited/100 "
                      f"{m['uncredited_per100']:.2f} lead {m['median_lead']} early {m['early_recall']:.3f} "
                      f"under cap {m['settings_under_cap']}/{len(m['settings'])}")
            for k, v in comparisons.items():
                print(f"  {k:40s} recall {v['recall_pp']:+.2f} {np.round(v['recall_pp_ci'], 2)} "
                      f"alerts {v['uncredited_per100']:+.2f} {np.round(v['uncredited_per100_ci'], 2)}")
            for m, c in curves.items():
                print(f"  matched-rate diagnostic {m}: " + ", ".join(
                    f"{r}: {v['hits'] if v else '-'}" for r, v in c["matched"].items()), flush=True)
            (HERE / "results.partial.json").write_text(json.dumps(output, indent=2) + "\n")

    print("primary", json.dumps(output["primary"], indent=1))
    (HERE / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    (HERE / "results.partial.json").unlink()
    np.savez_compressed(HERE / "scores.npz", **saved)


if __name__ == "__main__":
    main()
