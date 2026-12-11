"""Generate new trajectories and score the frozen rules from protocol.json once."""
import hashlib
import json
import platform
import sys

import search as S  # sets up the import path for the evolution folder
from search import EVO, HERE, Config, Model, probability

import numba
import numpy as np
import scipy
import torch

from build_data import F, build_row
from search_gru import archived_models, metric, score, unpack
from search_gru import probability as archived_probability

torch.set_num_threads(1)
if (HERE / "results.json").exists():
    raise SystemExit("results.json exists; this test is meant to run once")
protocol = json.loads((HERE / "protocol.json").read_text())
rows = protocol["trajectories"]
for name, digest in protocol["winner"]["checkpoints"].items():
    assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name

raw = {r["id"]: F.generate(r, check=True) for r in rows}
members = []
for name in protocol["winner"]["checkpoints"]:
    model = Model(Config(**protocol["winner"]["cfg"]))
    model.load_state_dict(torch.load(HERE / name, weights_only=True))
    members.append(model.eval())
archived = archived_models("central_gru")


def build(mode):
    parts = [build_row(r, mode, raw[r["id"]])[0] for r in rows]
    rec = {k: np.concatenate([g[k] for g in parts]) for k in parts[0]}
    scores = dict(scaled_gru=np.mean([probability(m, rec) for m in members], axis=0),
                  gru=np.mean([archived_probability(m, rec, "spf", 3) for m in archived], axis=0),
                  physics=unpack(rec["physics64"], rec))
    return rec, scores


rng = np.random.default_rng(20261210)
PAIRS = (("scaled_gru", "physics_scaled"), ("scaled_gru", "gru_tuned"), ("physics_scaled", "physics_tuned"),
         ("gru_tuned", "physics_tuned"))
output = dict(protocol_sha256=hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
              versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                            torch=torch.__version__, numba=numba.__version__),
              trajectories=sum(r["n"] for r in rows), conditions={})
saved = {}
for condition, mode in (("nominal", "confirm"), ("high_noise", "noise")):
    rec, scores = build(mode)
    groups = rec["groups"]
    idx = np.concatenate([rng.choice(i, (10000, len(i))).astype(np.int32) for g in np.unique(groups)
                          for i in [np.flatnonzero(groups == g)]], axis=1)
    counts, table = {}, {}
    for name, rule in protocol["rules"].items():
        args = (scores[rule["score"]], rec, rule["threshold"], rule["gap"], rule["persistence"])
        c, leads = score(*args)
        counts[name] = c
        per = {g: metric(*score(*args, groups == g)) for g in np.unique(groups)}
        table[name] = metric(c, leads) | dict(settings_under_cap=sum(m["uncredited_per100"] <= 5 for m in per.values()),
                                              settings=per)

    def paired(a, b):
        # resampled totals, 500 draws at a time to bound memory
        A = np.concatenate([counts[a][idx[k:k + 500]].sum(1) for k in range(0, len(idx), 500)])
        B = np.concatenate([counts[b][idx[k:k + 500]].sum(1) for k in range(0, len(idx), 500)])
        d = 100 * (A[:, 0] / A[:, 1] - B[:, 0] / B[:, 1])
        u = 1600 * (A[:, 2] / A[:, 4] - B[:, 2] / B[:, 4])
        sa, sb = counts[a].sum(0), counts[b].sum(0)
        return dict(recall_pp=100 * float(sa[0] / sa[1] - sb[0] / sb[1]), recall_pp_ci=np.quantile(d, [.025, .975]).tolist(),
                    uncredited_per100=float(1600 * (sa[2] / sa[4] - sb[2] / sb[4])),
                    uncredited_per100_ci=np.quantile(u, [.025, .975]).tolist())

    matched = {}
    for name in ("scaled_gru", "physics_scaled"):
        rule = protocol["rules"][name]
        values = scores[rule["score"]][rec["available"]]
        grid = np.unique(np.r_[np.quantile(values, np.linspace(.0, 1, 600)), values if rule["score"] == "physics" else []])
        sweep = [metric(*score(scores[rule["score"]], rec, float(t), rule["gap"], rule["persistence"])) for t in grid]
        matched[name] = {}
        for cap in (2, 2.5, 3, 4):
            ok = [m for m in sweep if m["uncredited_per100"] <= cap]
            best = max(ok, key=lambda m: m["hits"]) if ok else None
            matched[name][str(cap)] = best and {k: best[k] for k in ("hits", "events", "uncredited_per100")}
    output["conditions"][condition] = dict(metrics=table, paired={f"{a} - {b}": paired(a, b) for a, b in PAIRS},
                                           matched_rate_diagnostic=matched)
    saved.update({f"{condition}_p_{k}": v for k, v in scores.items()})
    saved.update({f"{condition}_counts_{k}": v for k, v in counts.items()})
    saved.update({f"{condition}_{k}": rec[k] for k in ("groups", "available", "switch", "leads")})
    print(condition)
    for name, m in table.items():
        print(f"  {name:15s} {m['hits']}/{m['events']} recall {100 * m['recall']:.2f}% uncredited/100 "
              f"{m['uncredited_per100']:.2f} lead {m['median_lead']} under cap {m['settings_under_cap']}/{len(m['settings'])}")
    for k, v in output["conditions"][condition]["paired"].items():
        print(f"  {k:32s} recall {v['recall_pp']:+.2f} {np.round(v['recall_pp_ci'], 2)} "
              f"alerts {v['uncredited_per100']:+.2f} {np.round(v['uncredited_per100_ci'], 2)}")
    print("  matched", json.dumps(matched))

(HERE / "results.json").write_text(json.dumps(output, indent=2) + "\n")
(HERE / "truth_checks.json").write_text(json.dumps({k: v[-1] for k, v in raw.items()}, indent=2) + "\n")
np.savez_compressed(HERE / "scores.npz", **saved)
