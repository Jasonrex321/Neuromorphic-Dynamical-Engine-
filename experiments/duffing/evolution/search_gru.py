"""Tune episode policies and GRU architecture, then score frozen finalists."""
import argparse
import itertools
import json
from dataclasses import asdict, dataclass, replace
from time import perf_counter

from build_data import ARCHIVE, CACHE, F, LOCK, OUT
import numpy as np
from numba import njit
from scipy.optimize import differential_evolution
import torch
from torch import nn


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load(name):
    with np.load(CACHE / f"{name}.npz") as source:
        return dict(source)


@dataclass(frozen=True)
class Config:
    width: int = 32
    history: int = 16
    features: str = "cheb"
    head: int = 3
    augmentation: bool = False
    log_lr: float = -3.
    log_wd: float = -7.
    log_positive_weight: float = 0.


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.cfg = config
        self.recurrent = nn.GRU(8, config.width, batch_first=True)
        self.head = nn.Linear(config.width + 19, config.head)

    def forward(self, history, extra):
        hidden, _ = self.recurrent(history[:, -self.cfg.history:])
        return self.head(torch.cat((hidden[:, -1], extra), dim=1))


@njit
def episode_counts(scores, available, leads, switch, full, threshold, gap, persistence):
    counts = np.zeros((len(scores), 6), dtype=np.int64)
    lead_counts = np.zeros(17, dtype=np.int64)
    for row in range(len(scores)):
        used = np.zeros(switch.shape[1], dtype=np.bool_)
        counts[row, 1] = np.count_nonzero(switch[row, full])
        counts[row, 4] = scores.shape[1]
        active, consec = False, 0
        for j in range(scores.shape[1]):
            if not available[row, j]:
                active, consec = False, 0
                continue
            counts[row, 5] += 1
            value = scores[row, j]
            if active and value < threshold - gap:
                active, consec = False, 0
            if active:
                continue
            consec = consec + 1 if value >= threshold else 0
            if consec < persistence:
                continue
            active = True
            counts[row, 3] += 1
            lead = leads[row, j]
            true_tick = j + 16 + lead
            if 4 <= lead <= 16 and not used[true_tick]:
                used[true_tick] = True
                if full[true_tick]:
                    counts[row, 0] += 1
                    lead_counts[lead] += 1
            else:
                counts[row, 2] += 1
    return counts, lead_counts


def score(scores, record, threshold, gap=0., persistence=1, row_mask=None):
    if row_mask is None:
        row_mask = slice(None)
    parts = [scores[row_mask], *(record[key][row_mask] for key in ("available", "leads", "switch"))]
    return episode_counts(*parts, F.FULL, threshold, gap, persistence)


def metric(counts, leads):
    hits, events, false, alerts, exposure, valid = counts.sum(0).tolist()
    return dict(hits=hits, events=events, recall=hits / events if events else None,
                uncredited=false, uncredited_per100=1600 * false / exposure,
                alerts=alerts, exposure_periods=exposure / 16, availability=valid / exposure,
                median_lead=float(np.median(np.repeat(np.arange(17), leads))) if leads.sum() else None)


def calibrate(scores, record, gap=0., persistence=1):
    values = scores[record["available"]]
    thresholds = np.r_[np.unique(np.quantile(values, np.r_[np.linspace(0, .9, 24), np.linspace(.9, 1, 41)])), np.inf]
    best = (-1, 0, 0.)
    for threshold in thresholds:
        counts, leads = score(scores, record, threshold, gap, persistence)
        hits, _, false, _, exposure, _ = counts.sum(0)
        if 1600 * false <= 4 * exposure and (hits, -false, threshold) > best:
            best = int(hits), -int(false), float(threshold)
    return best[2]


def unpack(flat, record):
    result = np.full(record["available"].shape, np.nan)
    result[record["available"]] = flat
    assert np.isfinite(flat).all()
    return result


def inputs(record, feature):
    history = record["history"]
    if feature == "history":
        extra = np.zeros((len(history), 19), dtype=np.float32)
    else:
        additional = record[feature] if feature in ("cheb", "direct") else np.zeros((len(history), 3), np.float32)
        extra = np.column_stack((record["central"], additional))
    return torch.from_numpy(history), torch.from_numpy(extra)


def labels(record, head):
    y = record["labels"][record["available"]]
    if head == 17:
        lead = record["leads"][record["available"]]
        y = np.where(lead > 0, lead - 1, 16)
    return torch.as_tensor(y, dtype=torch.long)


def probability(model, record, feature, head):
    x, extra = inputs(record, feature)
    with torch.inference_mode():
        probabilities = []
        for a, b in zip(x.split(1024), extra.split(1024), strict=True):
            p = model(a, b).softmax(1)
            probabilities.append((p[:, 1] if head == 3 else p[:, 3:16].sum(1)).numpy())
    return unpack(np.concatenate(probabilities), record)


def fit(cfg, train, augment, selection, seed, epochs, screen):
    start = perf_counter()
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = Model(cfg)
    x, extra = inputs(train, cfg.features)
    target = labels(train, cfg.head)
    if cfg.augmentation:
        xa, ea = inputs(augment, cfg.features)
        x, extra = torch.cat((x, xa)), torch.cat((extra, ea))
        target = torch.cat((target, labels(augment, cfg.head)))
    if screen:
        ids = torch.randperm(len(x), generator=order)[:6144]
        x, extra, target = x[ids], extra[ids], target[ids]
    vx, ve = inputs(selection, cfg.features)
    vy = labels(selection, cfg.head)
    opt = torch.optim.Adam(model.parameters(), lr=10 ** cfg.log_lr, weight_decay=10 ** cfg.log_wd)
    weights = torch.ones(cfg.head)
    weights[1 if cfg.head == 3 else slice(3, 16)] = 10 ** cfg.log_positive_weight
    criterion = nn.CrossEntropyLoss(weight=weights)
    best, checkpoint, trace = np.inf, None, []
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.
        for ids in torch.randperm(len(x), generator=order).split(512 if screen else 256):
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x[ids], extra[ids]), target[ids])
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(ids)
        model.eval()
        with torch.inference_mode():
            val = sum(float(nn.functional.cross_entropy(model(i, j), k, reduction="sum"))
                      for i, j, k in zip(vx.split(1024), ve.split(1024), vy.split(1024), strict=True)) / len(vy)
        trace.append([loss_sum / len(x), val])
        if val < best:
            best = val
            checkpoint = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(checkpoint)
    return model, dict(seed=seed, trace=trace, seconds=perf_counter() - start,
                       epoch=int(np.argmin(np.asarray(trace)[:, 1])) + 1)


def objective(cal, select, stressed, p_cal, p_sel, p_stress):
    threshold = calibrate(p_cal, cal)
    nominal = metric(*score(p_sel, select, threshold))
    shift = metric(*score(p_stress, stressed, threshold))
    target = .65 * (nominal["recall"] or 0) + .35 * (shift["recall"] or 0)
    penalty = .045 * (.65 * max(nominal["uncredited_per100"] - 5, 0)
                      + .35 * max(shift["uncredited_per100"] - 5, 0))
    brier = float(np.mean((p_sel[select["available"]] - (select["labels"][select["available"]] == 1))**2))
    return target - penalty - .1 * brier, dict(nominal=nominal, shifted=shift, brier=brier,
                                               threshold=threshold if np.isfinite(threshold) else "inf")


GRID = ((12, 16, 24, 32, 48, 64), (8, 12, 16), ("history", "spf", "cheb", "direct"), (3, 17), (False, True))


def discrete(genes):
    values = [options[gene] for gene, options in zip(genes, GRID, strict=True)]
    return Config(*values)


def random_genes(rng):
    return tuple(int(rng.integers(len(values))) for values in GRID)


def search(train, augment, sel, shifted, cal, quick):
    rng = np.random.default_rng(82711)
    trials, cache = [], {}
    seen = set()

    def trial(config, family, allow_cached=True):
        if config in cache and allow_cached:
            return cache[config]
        model, training = fit(config, train, augment, sel, 827201, 3 if quick else 5, True)
        scores = [probability(model, r, config.features, config.head) for r in (cal, sel, shifted)]
        value, evidence = objective(cal, sel, shifted, *scores)
        trials.append(dict(family=family, cfg=asdict(config), objective=value,
                           training=training, development=evidence))
        cache[config] = value
        dump("screen_trials.json", trials)
        print("trial", len(trials), family, round(value, 4), asdict(config), flush=True)
        return value

    sweep = [Config(width=width, features=features) for width, features in
             itertools.product((16, 24, 32, 48), ("spf", "cheb"))]
    sweep += [Config(history=history, features=features) for history, features in
              itertools.product((8, 12), ("spf", "cheb"))]
    sweep += [Config(features="history"), Config(features="direct"), Config(head=17),
              Config(features="spf", augmentation=True), Config(augmentation=True)]
    for cfg in sweep:
        trial(cfg, "controlled_sweep")

    shared = []
    while len(shared) < 6:
        genes = random_genes(rng)
        if discrete(genes) not in cache and genes not in shared:
            shared.append(genes)
    ranked = {genes: trial(discrete(genes), "GA_random_shared_start") for genes in shared}
    seen.update(shared)
    for family in ("random_discrete", "genetic"):
        pool = dict(ranked)
        for _ in range(10 if quick else 18):
            while True:
                if family == "genetic":
                    elite = sorted(pool, key=pool.get, reverse=True)[:4]
                    parents = rng.integers(len(elite), size=2)
                    genes = tuple(elite[parents[int(rng.integers(2))]][j] for j in range(len(GRID)))
                    gene = int(rng.integers(len(GRID)))
                    genes = tuple(int(rng.integers(len(GRID[j]))) if j == gene else v for j, v in enumerate(genes))
                else:
                    genes = random_genes(rng)
                if genes not in seen and discrete(genes) not in cache:
                    break
            seen.add(genes)
            pool[genes] = trial(discrete(genes), family)
    root = Config(**max(trials, key=lambda row: row["objective"])["cfg"])
    lower, upper = np.array((-3.6, -7., -.35)), np.array((-2.15, -2.7, .45))
    population = rng.uniform(lower, upper, (6, 3))

    def continuous(values, family):
        return trial(replace(root, log_lr=float(values[0]), log_wd=float(values[1]),
                             log_positive_weight=float(values[2])), family)

    for vector in population:
        continuous(vector, "DE_random_shared_start")
    for vector in rng.uniform(lower, upper, (12 if quick else 18, 3)):
        continuous(vector, "random_continuous")
    differential_evolution(lambda v: -continuous(v, "differential_evolution"),
                           list(zip(lower, upper)), maxiter=2 if quick else 3, init=population,
                           polish=False, updating="deferred", rng=82733, tol=0, atol=0)
    return trials


def archived_models(arm):
    result = []
    for name in LOCK["checkpoints"][arm]:
        from hashlib import file_digest
        path = ARCHIVE / name
        with path.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == LOCK["checkpoints"][arm][name]
        model = F.study.ConditionedGRU()
        if arm == "direct_timing_gru":
            model.head = nn.Linear(model.head.in_features, 17)
        model.load_state_dict(torch.load(path, weights_only=True))
        result.append(model.eval())
    return result


def policy_prediction(params, spf, cheb, margin, available):
    center, width, margin_limit, blend = params
    active = available & ((np.abs(spf - center) <= width) | (margin <= margin_limit))
    values = np.where(active, (1 - blend) * spf + blend * cheb, spf)
    rate = float(active.sum() / available.sum())
    return values, rate


def policy_search(cal, sel, shifted, baseline_scores):
    bounds = ((.40, .99), (.015, .35), (0., .20), (.05, 1.), (0., .07))
    traces = []
    rng = np.random.default_rng(827329)
    common = rng.uniform(np.array(bounds)[:, 0], np.array(bounds)[:, 1], (12, 5))
    choice = {}

    def evaluate(values, mode, persistence):
        payload = []
        for name, record in (("calibrate", cal), ("select", sel), ("select_shift", shifted)):
            pair = baseline_scores[name]
            payload.append(policy_prediction(values[:4], pair["archived_spf"], pair["archived_cheb"],
                                             unpack(record["margin"], record), record["available"]))
        (p_cal, _), (p_sel, rate), (p_shift, _) = payload
        gap = float(values[4])
        threshold = calibrate(p_cal, cal, gap, persistence)
        nominal = metric(*score(p_sel, sel, threshold, gap, persistence))
        stress = metric(*score(p_shift, shifted, threshold, gap, persistence))
        objective = .65 * (nominal["recall"] or 0) + .35 * (stress["recall"] or 0) - .035 * rate
        objective -= .045 * (.65 * max(nominal["uncredited_per100"] - 5, 0)
                             + .35 * max(stress["uncredited_per100"] - 5, 0))
        trace = dict(mode=mode, values=list(map(float, values)), objective=objective, nominal=nominal,
                     shifted=stress, threshold=threshold if np.isfinite(threshold) else "inf",
                     persistence=persistence, dispatch_fraction=rate)
        traces.append(trace)
        return objective, trace

    for persistence in (1, 2, 3):
        for vector in common:
            evaluate(vector, "DE_random_shared_start", persistence)
        for vector in rng.uniform(np.array(bounds)[:, 0], np.array(bounds)[:, 1], (36, 5)):
            evaluate(vector, "random_policy", persistence)
        differential_evolution(lambda v: -evaluate(v, "DE_policy", persistence)[0],
                               bounds, maxiter=3, init=common, polish=False, tol=0, atol=0,
                               updating="deferred", rng=827441 + persistence)
    for family, modes in {
        "conditional_random": {"random_policy", "DE_random_shared_start"},
        "conditional_de": {"DE_policy", "DE_random_shared_start"},
    }.items():
        choice[family] = max((r for r in traces if r["mode"] in modes), key=lambda row: row["objective"])
    dump("policy_trials.json", traces)
    return choice


def bootstrap(counts, groups, left, right):
    rng = np.random.default_rng(827090)
    indices = np.concatenate([rng.choice(idx, (2000, len(idx)))
                              for g in np.unique(groups) for idx in [np.flatnonzero(groups == g)]], axis=1)
    a = counts[left][indices].sum(1)
    b = counts[right][indices].sum(1)
    valid = a[:, 1] > 0
    return dict(recall_pp_ci=np.quantile(100 * (a[valid, 0] - b[valid, 0]) / a[valid, 1], [.025, .975]).tolist(),
                uncredited_per100_ci=np.quantile(1600 * (a[:, 2] - b[:, 2]) / a[:, 4], [.025, .975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    records = {name: load(name) for name in ("train", "train_shift", "select", "select_shift", "calibrate")}
    train, augment, sel, shifted, cal = (records[k] for k in records)
    trials = search(train, augment, sel, shifted, cal, args.quick)
    families = {
        "sweep_best": {"controlled_sweep"},
        "ga_best": {"genetic", "GA_random_shared_start"},
        "random_discrete_best": {"random_discrete", "GA_random_shared_start"},
        "de_best": {"differential_evolution", "DE_random_shared_start"},
        "random_continuous_best": {"random_continuous", "DE_random_shared_start"},
    }
    frozen = {
        "archived_spf": ("central_gru", "spf", 3),
        "archived_cheb": ("cheb_stt_gru", "cheb", 3),
        "archived_direct": ("direct_gru", "direct", 3),
        "archived_timing": ("direct_timing_gru", "direct", 17),
    }
    models = {name: (archived_models(arm), feature, head) for name, (arm, feature, head) in frozen.items()}

    def predictions(record):
        out = {}
        for name, (members, feature, head) in models.items():
            parts = [probability(model, record, feature, head) for model in members]
            out[name] = np.mean(parts, axis=0, dtype=np.float64)
            if name in ("archived_spf", "archived_cheb") or name.endswith("_best"):
                out[name + "_single"] = parts[0]
                out[name + "_second"] = parts[1]
            if name in frozen and name in ("archived_spf", "archived_cheb"):
                out[name + "_locked"] = out[name]
        out["physics64"] = unpack(record["physics64"], record)
        return out

    finalists, trained = {}, {}
    checkpoints = OUT / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    for family, options in families.items():
        best = max((r for r in trials if r["family"] in options), key=lambda row: row["objective"])
        cfg = Config(**best["cfg"])
        if cfg not in trained:
            members, training = [], []
            for seed in (827211, 827212):
                model, trace = fit(cfg, train, augment, sel, seed, 8 if args.quick else 12, False)
                members.append(model)
                training.append(trace)
                torch.save(model.state_dict(), checkpoints / f"{family}_{seed}.pt")
                print("finalist", family, seed, round(trace["seconds"], 1), flush=True)
            trained[cfg] = (members, training, family)
        members, training, source = trained[cfg]
        models[family] = members, cfg.features, cfg.head
        finalists[family] = dict(screen_trial=best, training=training, checkpoint_prefix=source)

    baseline_scores = {name: predictions(records[name]) for name in ("calibrate", "select", "select_shift")}
    policies = policy_search(cal, sel, shifted, baseline_scores)
    frozen_scores = baseline_scores["calibrate"]
    thresholds = {name: calibrate(p, cal) for name, p in frozen_scores.items()}
    for name in ("archived_spf", "archived_cheb"):
        thresholds[name + "_locked"] = float(LOCK["thresholds"][frozen[name][0]])
    for name, policy in policies.items():
        thresholds[name] = float(policy["threshold"])

    dump("frozen_selection.json", dict(finalists=finalists, policies=policies,
         thresholds={k: v if np.isfinite(v) else "inf" for k, v in thresholds.items()}))

    results = {}
    for condition in ("test", "noise", "bias", "drift", "flip"):
        data = load(condition)
        scores = predictions(data)
        dispatch = {}
        for name, policy in policies.items():
            scores[name], dispatch[name] = policy_prediction(
                policy["values"][:4], scores["archived_spf"], scores["archived_cheb"],
                unpack(data["margin"], data), data["available"])
        pooled, by_setting, all_counts = {}, {}, {}
        labels = data["labels"][data["available"]] == 1
        for name, p in scores.items():
            gap = policies[name]["values"][4] if name in policies else 0.
            persistence = policies[name]["persistence"] if name in policies else 1
            counts, leads = score(p, data, thresholds[name], gap, persistence)
            if name == "archived_cheb":
                reference, reference_leads = F.score_alerts(p, data, thresholds[name])
                np.testing.assert_equal(counts, reference)
                np.testing.assert_equal(leads, np.bincount(reference_leads, minlength=17))
            all_counts[name] = counts
            pooled[name] = metric(counts, leads) | dict(brier=float(np.mean((p[data["available"]] - labels)**2)))
            settings = {}
            for group in np.unique(data["groups"]):
                group_rows = data["groups"] == group
                settings[group] = metric(*score(p, data, thresholds[name], gap, persistence, group_rows))
            by_setting[name] = settings
            pooled[name]["settings_under_cap"] = sum(m["uncredited_per100"] <= 5 for m in settings.values())
        paired = {name: bootstrap(all_counts, data["groups"], name, "archived_cheb") for name in
                  (*families, *policies, "archived_spf", "physics64")}
        results[condition] = dict(pooled=pooled, settings=by_setting, paired_ci=paired, dispatch=dispatch)
        print("held-out", condition, "events", pooled["physics64"]["events"], flush=True)
        np.savez_compressed(OUT / f"{condition}_scores.npz", groups=data["groups"],
                            available=data["available"], switch=data["switch"], leads=data["leads"],
                            **{f"p_{k}": v for k, v in scores.items()},
                            **{f"counts_{k}": v for k, v in all_counts.items()})
        dump("warning_results.json", results)


if __name__ == "__main__":
    main()

