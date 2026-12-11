"""Tune Direct Physics on development data with a budget like the GRU's, then freeze a new test protocol.

Stages (each resumes from its own file):
  baseline  the earlier Direct Physics variants, recomputed, with the screening objective
  screen    mixed-integer differential evolution over the estimator, forecast and score knobs
            (physics.Knobs); each candidate reruns the estimator and the forecasts on the development
            splits and is ranked with the earlier start/stop rule grid at a cap of four, as the GRU's
            network screening was
  promote   the best 12 candidates with two more forecast-point seeds; ranked by the mean objective
  rerank    the best 6 promoted candidates and the earlier variants with the full rule family at a cap of
            four; the best of them is frozen (an earlier variant if none of the new ones beats it)
  hybrid    a logistic calibration layer on the frozen candidate, fitted on a separate split
  alerts    the full rule search at caps 2, 3, 4 and 5 for the tuned physics score, its combination with
            the GRU, and the calibrated (hybrid) score, with the same robustness and resampling checks
  freeze    protocol.json for final_test.py, with new test seeds; the GRU and its rules carried over unchanged
Generates no test data.
"""
import argparse
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
EVO = HERE.parent
EXT = EVO / "extended-study"
sys.path[:0] = [str(EVO), str(EVO / "scaled-search"), str(EXT), str(HERE)]

import numpy as np
from scipy.optimize import differential_evolution

import inputs as I
import physics as P
import rules as R
from search_gru import metric, score

OBJECTIVE_SPLITS = ("calibrate", "select", "shift")
GAPS = tuple(round(.025 * i, 3) for i in range(21))
PERSISTENCE = tuple(range(1, 13))
OUT = Path(os.environ.get("PHYSICS_TUNING_OUT", HERE))  # where the stage files go; HERE except in smoke tests
SCREEN_LOG = OUT / "screen.jsonl"
SIZES = dict(promote_top=12, replicates=3, rerank_top=6, rerank_fuzz=2000, rerank_de=20, fuzz=6000, de_iter=60,
             top=30, shakes=100, resamples=50)

# name, low, high, integer
SPACE = (
    ("log_sd", np.log(.05), np.log(.40), False),
    ("log_prior_scale", np.log(.1), np.log(10.), False),
    ("log10_qx", -4., -1., False),          # below -3.5 means no process noise
    ("log10_qv", -4., -.5, False),
    ("log_inflation", np.log(.6), np.log(2.5), False),
    ("window", 4, 16, True),
    ("scheme", 0, len(P.SCHEMES) - 1, True),
    ("power", 3, 8, True),
    ("damping_sd", -.04, .16, False),       # below 0 means the reported damping
    ("drive_sd", -.03, .12, False),
    ("lo", 1, 8, True),
    ("hi", 9, 16, True),
    ("tilt", -2., 2., False),
    ("near", -.2, .5, False),               # below 0 means no near-miss weight
    ("log10_near_scale", -2., -.3, False),
)


def decode(v):
    q = lambda x: 0. if x < -3.5 else float(10 ** x)
    scheme = P.SCHEMES[int(round(v[6]))]
    near = max(float(v[13]), 0.)
    k = P.Knobs(sd=float(np.exp(v[0])), prior_scale=float(np.exp(v[1])), qx=q(v[2]), qv=q(v[3]),
                inflation=float(np.exp(v[4])), window=int(round(v[5])), scheme=scheme,
                power=6 if scheme == "sigma" else int(round(v[7])), damping_sd=max(float(v[8]), 0.),
                drive_sd=max(float(v[9]), 0.), lo=int(round(v[10])), hi=int(round(v[11])), tilt=float(v[12]),
                near=near, near_scale=float(10 ** v[14]) if near > 0 else .1)
    return canonical(k)


def canonical(k):
    r = lambda x: float(f"{x:.4g}")
    return P.Knobs(**{f: (r(x) if isinstance(x, float) else x) for f, x in P.as_dict(k).items()})


def encode(k):
    lq = lambda x: np.log10(x) if x > 0 else -3.9
    return [np.log(k.sd), np.log(k.prior_scale), lq(k.qx), lq(k.qv), np.log(k.inflation), k.window,
            P.SCHEMES.index(k.scheme), k.power, k.damping_sd if k.damping_sd > 0 else -.02,
            k.drive_sd if k.drive_sd > 0 else -.015, k.lo, k.hi, k.tilt, k.near if k.near > 0 else -.1,
            np.log10(k.near_scale)]


def key(k):
    return json.dumps(P.as_dict(k), sort_keys=True)


# ------------------------------------------------------------------ objective
def screen_objective(p, dev, cap=4.):
    """The search objective with the earlier start/stop grid, scored on the objective splits only."""
    import experiments as E
    sel, shifted = dev["select"], dev["shift"]
    target = sel["labels"][sel["available"]] == 1
    brier = float(np.mean((p["select"][sel["available"]] - target) ** 2))
    best = (-np.inf, None)
    for gap in GAPS:
        for persistence in PERSISTENCE:
            threshold = E.calibrate(p["calibrate"], dev["calibrate"], gap, persistence, cap)
            m = {s: metric(*score(p[s], dev[s], threshold, gap, persistence)) for s in ("select", "shift")}
            value = .65 * (m["select"]["recall"] or 0) + .35 * (m["shift"]["recall"] or 0)
            value -= .045 * (.65 * max(m["select"]["uncredited_per100"] - 5, 0)
                             + .35 * max(m["shift"]["uncredited_per100"] - 5, 0))
            value -= .1 * brier
            if value > best[0]:
                best = value, dict(threshold=threshold if np.isfinite(threshold) else "inf", gap=gap,
                                   persistence=persistence, brier=brier,
                                   **{s: {f: x[f] for f in ("hits", "events", "recall", "uncredited_per100",
                                                            "median_lead")} for s, x in m.items()})
    return best


DEV = None


def worker_init():
    global DEV
    DEV = I.dev()
    if os.environ.get("PHYSICS_TUNING_SMOKE"):
        SIZES.update(json.loads(os.environ["PHYSICS_TUNING_SMOKE"]))


def dev_scores(knobs, replicate=0, splits=OBJECTIVE_SPLITS):
    return {s: P.unpack(P.score(DEV[s], knobs, replicate), DEV[s]) for s in splits}


def screen_job(args):
    knobs, replicate, stage = args
    start = perf_counter()
    p = dev_scores(knobs, replicate)
    value, info = screen_objective(p, DEV)
    return dict(stage=stage, knobs=P.as_dict(knobs), replicate=replicate, objective=value, rule=info,
                seconds=perf_counter() - start)


class Log:
    def __init__(self, path):
        self.path = path
        self.rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        self.index = {(r["stage"], key(P.from_dict(r["knobs"])), r["replicate"]): r for r in self.rows}

    def get(self, stage, knobs, replicate=0):
        return self.index.get((stage, key(knobs), replicate))

    def add(self, row):
        self.rows.append(row)
        self.index[(row["stage"], key(P.from_dict(row["knobs"])), row["replicate"])] = row
        with self.path.open("a") as out:
            out.write(json.dumps(row, allow_nan=False) + "\n")


def run(pool, log, jobs):
    todo = [j for j in dict.fromkeys(jobs) if log.get(j[2], j[0], j[1]) is None]
    for row in pool.imap_unordered(screen_job, todo):
        log.add(row)
    return [log.get(j[2], j[0], j[1]) for j in jobs]


# ------------------------------------------------------------------ stages
BASELINES = {"physics64_est10": P.Knobs(), "physics16_est17": P.Knobs(sd=.175, power=4),
             "physics256_est25": P.Knobs(sd=.25, power=8)}


def stage_screen(pool, log, generations, popsize):
    rows = run(pool, log, [(k, 0, "screen") for k in BASELINES.values()])
    for name, row in zip(BASELINES, rows):
        print(f"  baseline {name}: {row['objective']:.4f}", flush=True)
    rng = np.random.default_rng(951101)
    bounds = [(lo, hi) for _, lo, hi, _ in SPACE]
    n = popsize * len(SPACE)
    init = np.array([[lo + (hi - lo) * (rng.permutation(n)[i] + rng.random()) / n for lo, hi in bounds]
                     for i in range(n)])
    for i, k in enumerate(BASELINES.values()):
        init[i] = encode(k)
    generation = [0]

    def mapper(_f, vectors):
        knobs = [decode(v) for v in vectors]
        start = perf_counter()
        values = [r["objective"] for r in run(pool, log, [(k, 0, "screen") for k in knobs])]
        screened = [r["objective"] for r in log.rows if r["stage"] == "screen"]
        print(f"screen generation {generation[0]}: best this batch {max(values):.4f}, best so far "
              f"{max(screened):.4f}, {len(screened)} screened [{perf_counter() - start:.0f}s]", flush=True)
        generation[0] += 1
        return [-v for v in values]

    differential_evolution(lambda v: 0., bounds, integrality=[i for *_, i in SPACE], init=init,
                           maxiter=generations, popsize=popsize, workers=mapper, updating="deferred",
                           polish=False, tol=0, atol=0, rng=951102, mutation=(.5, 1.), recombination=.7)


def stage_promote(pool, log):
    top, replicates = SIZES["promote_top"], SIZES["replicates"]
    screened = sorted((r for r in log.rows if r["stage"] == "screen"), key=lambda r: r["objective"], reverse=True)
    finalists = list(dict.fromkeys(key(P.from_dict(r["knobs"])) for r in screened))[:top]
    knobs = [P.from_dict(json.loads(k)) for k in finalists]
    for k in BASELINES.values():
        if key(k) not in finalists:
            knobs.append(k)
    jobs = [(k, r, "screen" if r == 0 else "promote") for k in knobs for r in range(replicates)]
    rows = run(pool, log, jobs)
    out = []
    for k in knobs:
        values = [r["objective"] for r in rows if key(P.from_dict(r["knobs"])) == key(k)]
        out.append(dict(knobs=P.as_dict(k), objectives=values, mean=float(np.mean(values)),
                        spread=float(np.ptp(values)), baseline=next((n for n, b in BASELINES.items() if key(b) == key(k)), None)))
        print(f"  promote {np.mean(values):.4f} (+-{np.ptp(values) / 2:.4f}) {short(k)}", flush=True)
    out.sort(key=lambda r: r["mean"], reverse=True)
    (OUT / "promote.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def short(k):
    d = P.as_dict(k)
    return " ".join(f"{f}={v}" for f, v in d.items() if v != P.as_dict(P.Knobs())[f])  or "default"


def all_dev_scores(knobs, replicate=0):
    return {s: P.unpack(P.score(DEV[s], knobs, replicate), DEV[s]) for s in I.SPLITS}


def gru_dev():
    path = EXT / "data" / "alert_gru_probs.npz"
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def rerank_job(args):
    knobs, seed = args
    p = all_dev_scores(knobs)
    start = perf_counter()
    out = R.search("physics", 4., {"tuned": p}, DEV, ["tuned"], fuzz=SIZES["rerank_fuzz"], de_iter=SIZES["rerank_de"],
                   seed=seed)
    return key(knobs), dict(knobs=P.as_dict(knobs), objective=out["best"]["objective"], rule=out["best"]["rule"],
                            evaluated=out["evaluated"], seconds=perf_counter() - start)


def stage_rerank(pool, promoted):
    top = SIZES["rerank_top"]
    path = OUT / "rerank.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    candidates = [P.from_dict(r["knobs"]) for r in promoted if r["baseline"] is None][:top]
    candidates += [P.from_dict(r["knobs"]) for r in promoted if r["baseline"] is not None]
    jobs = [(k, 951301 + i) for i, k in enumerate(candidates) if key(k) not in done]
    for name, row in pool.imap_unordered(rerank_job, jobs):
        done[name] = row
        path.write_text(json.dumps(done, indent=1) + "\n")
    for k in candidates:
        print(f"  rerank {done[key(k)]['objective']:.4f} {short(k)}", flush=True)
    return max(candidates, key=lambda k: done[key(k)]["objective"])


def stage_hybrid(knobs):
    path = OUT / "calibration.json"
    if path.exists():
        return P.Calibration.from_json(json.loads(path.read_text())["model"])
    fit = I.load("fit_nominal")
    flat, extra = P.score(fit, knobs, features=True)
    model = P.Calibration().fit(flat, extra, fit["labels"][fit["available"]] == 1)
    path.write_text(json.dumps(dict(knobs=P.as_dict(knobs), split="fit_nominal",
                                    trajectories=int(len(fit["groups"])), model=model.to_json()), indent=1) + "\n")
    return model


def sources_path():
    (OUT / "data").mkdir(exist_ok=True)
    return OUT / "data" / "alert_sources.npz"


def build_sources(knobs, model):
    path = sources_path()
    if path.exists():
        return
    saved = {}
    for split, record in DEV.items():
        flat, extra = P.score(record, knobs, features=True)
        saved[f"tuned_{split}"] = P.unpack(flat, record)
        saved[f"hybrid_{split}"] = P.unpack(model(flat, extra), record)
        saved[f"ext_{split}"] = P.unpack(P.score(record, BASELINES["physics16_est17"]), record)
    for split, p in gru_dev().items():
        saved[f"gru_{split}"] = p
    np.savez(path, **saved)


def load_sources():
    with np.load(sources_path()) as f:
        sources = {}
        for name in f.files:
            source, split = name.split("_", 1)
            sources.setdefault(source, {})[split] = f[name]
    return sources


def alert_job(task):
    method, variant, cap, seed = task
    sources = load_sources()
    start = perf_counter()
    out = R.search(method, cap, sources, DEV, [variant], fuzz=SIZES["fuzz"], de_iter=SIZES["de_iter"], top=SIZES["top"],
                   shakes=SIZES["shakes"], resamples=SIZES["resamples"],
                   lead_floor=R.LEAD_FLOOR if cap == 4. else None, seed=seed)
    out["seconds"] = perf_counter() - start
    c = out["chosen"]
    name = f"{'hybrid' if variant == 'hybrid' else method}_cap{cap:g}"
    print(f"  alerts {name}: {out['evaluated']} rules, chosen {c['objective']:.4f} (nudged q25 "
          f"{c['nudged']['q25']:.4f}; wins {out['resampling']['chosen_wins']}/{SIZES['resamples']} resamples) select "
          f"{c['rule']['select']['hits']}/{c['rule']['select']['events']} alerts "
          f"{c['rule']['select']['uncredited_per100']:.2f} lead {c['rule']['select']['median_lead']} "
          f"[{out['seconds']:.0f}s]", flush=True)
    return name, out


def stage_alerts(pool):
    path = OUT / "alert_search.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    tasks = []
    for i, (method, variant, label) in enumerate((("physics", "tuned", "physics"), ("combined", "tuned", "combined"),
                                                  ("physics", "hybrid", "hybrid"))):
        for j, cap in enumerate(R.CAPS):
            if f"{label}_cap{cap:g}" not in done:
                tasks.append((method, variant, cap, 951400 + 10 * i + j))
    for name, out in pool.imap_unordered(alert_job, tasks):
        done[name] = out
        path.write_text(json.dumps(done, indent=1, allow_nan=False) + "\n")
    return done


def dev_reference():
    """The extended study's frozen physics and combined rules, rescored on the recomputed scores."""
    ext = json.loads((EXT / "protocol.json").read_text())
    sources = load_sources()
    out = {}
    for name in ("gru_cap4", "physics_cap4", "combined_cap4"):
        rule = dict(ext["rules"][name])
        if "variant" in rule:
            rule["variant"] = "ext"
        value, info = R.evaluate(sources, DEV, rule)
        out[name] = dict(objective=value, rule=info)
        print(f"  extended-study rule {name} on development data: {value:.4f}", flush=True)
    return out


# ------------------------------------------------------------------ freeze
def rule_fields(info):
    return {k: info[k] for k in (*R.KEYS, "threshold") if k in info}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(knobs, model, alerts, promoted, reference, seconds, budget):
    ext = json.loads((EXT / "protocol.json").read_text())
    frozen = {}
    for cap in R.CAPS:
        frozen[f"gru_cap{cap:g}"] = dict(ext["rules"][f"gru_cap{cap:g}"])
    frozen["gru_cap4_lead10"] = dict(ext["rules"]["gru_cap4_lead10"])
    for label in ("physics", "combined", "hybrid"):
        for cap in R.CAPS:
            frozen[f"{label}_cap{cap:g}"] = rule_fields(alerts[f"{label}_cap{cap:g}"]["chosen"]["rule"])
        lead = alerts[f"{label}_cap4"].get("lead_protected")
        if lead:
            frozen[f"{label}_cap4_lead10"] = rule_fields(lead["rule"])
    for name in ("physics_cap4", "combined_cap4"):
        rule = dict(ext["rules"][name])
        rule["variant"] = "ext"
        frozen[name.replace("_cap4", "_ext_cap4")] = rule
    in_range = [r["config"] for r in ext["trajectories"] if not r["id"].startswith("final_out")]
    out_range = [r["config"] for r in ext["trajectories"] if r["id"].startswith("final_out")]
    trajectories = [dict(id=f"retest_{i}", config=c, n=320, seed=917100 + i) for i, c in enumerate(in_range)]
    trajectories += [dict(id=f"retest_out_{i}", config=c, n=160, seed=917200 + i) for i, c in enumerate(out_range)]
    protocol = dict(
        version=3,
        frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        question="With the state estimator, forecast points and score of Direct Physics searched on development data "
                 "with a budget like the GRU's, does the GRU still differ from Direct Physics at the same "
                 "false-alert cap?",
        development=dict(seconds=seconds, budget=budget, files=["screen.jsonl", "promote.json", "rerank.json",
                                                                "calibration.json", "alert_search.json",
                                                                "dev_reference.json"]),
        physics=dict(knobs=P.as_dict(knobs), description=P.__doc__.strip()),
        physics_ext=dict(knobs=P.as_dict(BASELINES["physics16_est17"]),
                         description="the extended study's frozen Direct Physics variant (physics16_est17), recomputed "
                                     "with physics.py; its rules are physics_ext_cap4 and combined_ext_cap4"),
        hybrid=dict(calibration=model.to_json(), fitted_on="fit split: 24 new settings x 16 trajectories, seeds "
                                                           "946000-946023, nominal noise"),
        gru=ext["gru"],
        trajectories=trajectories,
        conditions=ext["conditions"],
        primary=dict(comparison="gru_cap4 - physics_cap4", condition="nominal/in",
                     description="gru_cap4 (the extended study's frozen GRU and rule, unchanged) minus physics_cap4 "
                                 "(the tuned Direct Physics and its rule) on the nine in-range settings at nominal "
                                 "noise: timely recall (percentage points) and uncredited alerts per 100 drive periods"),
        criteria=ext["criteria"],
        exploratory=["Every other comparison, condition and method is exploratory: the same difference at caps 2, 3 "
                     "and 5; the lead-protected rules; the combined score; the calibrated (hybrid) score; the tuned "
                     "physics minus the extended study's frozen physics rule; the high-noise, bias and drift "
                     "conditions; the out-of-range settings",
                     "None of the exploratory intervals is adjusted for multiple comparisons, so some will exclude 0 "
                     "by chance; they describe the results and do not support claims",
                     "Diagnostic, chosen on test data: recall at matched alert rates 2, 2.5, 3, 4 and 5 with each "
                     "cap-4 rule shape fixed"],
        review="run_all.sh stops after this freeze. final_test.py runs only with --confirm set to the SHA-256 of "
               "this file, after a person has read it",
        interval="95% percentile, 10000 paired trajectory bootstrap draws stratified by setting, seed 20261212",
        bootstrap_seed=20261212,
        cap_uncredited_per_100_periods=5,
        rules=frozen,
        development_reference=reference,
        promoted=promoted[:12],
        limits=["The nine in-range and six out-of-range settings are the ones of the extended study's final test, "
                "with new seeds (917100-917108 and 917200-917205)",
                "The development splits are the ones the GRU was tuned on; they have been used by both methods",
                "The GRU and its rules are carried over from the extended study unchanged; only Direct Physics, the "
                "combined score and the calibrated score were tuned here",
                "The tuning budget is matched in number of screened candidates, not in computation",
                "The extended study's final test results were known when this study was designed",
                "The calibrated (hybrid) score adds a fitted logistic layer, so it is no longer pure physics"],
        planned_checks=["Recompute the frozen physics scores for the primary condition in a new process and "
                        "compare with the saved scores",
                        "Rescore the final test from the saved scores with the independent alert counting of the "
                        "extended study (rescore.py)"],
        source_sha256={n: sha(HERE / n) for n in ("inputs.py", "physics.py", "rules.py", "tune.py", "final_test.py")}
        | {f"../extended-study/{n}": sha(EXT / n) for n in ("alerts.py", "data.py")},
    )
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=1) + "\n")
    print("frozen", short(knobs), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--generations", type=int, default=25)
    parser.add_argument("--popsize", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="tiny stages, for testing the pipeline")
    args = parser.parse_args()
    if args.smoke:
        SIZES.update(promote_top=2, replicates=2, rerank_top=1, rerank_fuzz=20, rerank_de=1, fuzz=20, de_iter=1, top=3,
                     shakes=4, resamples=3)
        os.environ["PHYSICS_TUNING_SMOKE"] = json.dumps(SIZES)
    if (OUT / "results.json").exists():
        raise SystemExit("results.json exists: the final test has already been run")
    global DEV
    DEV = I.dev()
    log = Log(SCREEN_LOG)
    started = perf_counter()
    with mp.get_context("spawn").Pool(args.workers, initializer=worker_init) as pool:
        print("stage screen", flush=True)
        stage_screen(pool, log, args.generations, args.popsize)
        print("stage promote", flush=True)
        promoted = stage_promote(pool, log)
        print("stage rerank", flush=True)
        knobs = stage_rerank(pool, promoted)
    print("chosen", short(knobs), flush=True)
    print("stage hybrid", flush=True)
    model = stage_hybrid(knobs)
    build_sources(knobs, model)
    reference = dev_reference()
    (OUT / "dev_reference.json").write_text(json.dumps(reference, indent=1) + "\n")
    print("stage alerts", flush=True)
    with mp.get_context("spawn").Pool(args.workers, initializer=worker_init) as pool:
        alerts = stage_alerts(pool)
    budget = dict(screened=sum(r["stage"] == "screen" for r in log.rows),
                  promoted=sum(r["stage"] == "promote" for r in log.rows),
                  alert_rules={k: v["evaluated"] for k, v in alerts.items()})
    freeze(knobs, model, alerts, promoted, reference, perf_counter() - started, budget)


if __name__ == "__main__":
    main()
