"""Audit frozen feature policies, hidden-unit pruning and end-to-end inference cost."""
import json
from time import perf_counter_ns

import numpy as np
import torch

from build_data import F, LOCK, OUT, PRIOR, SCALE, native
from observer_study import observer
from search_gru import (Config, Model, archived_models, calibrate, dump, load, metric,
                        objective, score, probability)


def prune(parent, units):
    with torch.no_grad():
        result = Model(Config(width=len(units), features="cheb")).eval()
        units = torch.as_tensor(units, dtype=torch.long)
        rows = torch.cat((units, units + 32, units + 64))
        for name in ("weight_ih_l0", "bias_ih_l0", "bias_hh_l0"):
            getattr(result.recurrent, name).copy_(getattr(parent.recurrent, name)[rows])
        result.recurrent.weight_hh_l0.copy_(parent.recurrent.weight_hh_l0[rows][:, units])
        columns = torch.cat((units, torch.arange(32, 51)))
        result.head.weight.copy_(parent.head.weight[:, columns])
        result.head.bias.copy_(parent.head.bias)
    return result


def advanced_ablation():
    cal, sel, shift = (load(name) for name in ("calibrate", "select", "select_shift"))
    parent = archived_models("cheb_stt_gru")[0]
    rng = np.random.default_rng(827911)
    trials, policy = [], {}
    ranked = parent.head.weight[:, :32].detach().square().sum(0).numpy()
    for width in (16, 24):
        seen = set()

        def candidate(units, family):
            units = tuple(sorted(units))
            model = prune(parent, units)
            values = [probability(model, d, "cheb", 3) for d in (cal, sel, shift)]
            obj, details = objective(cal, sel, shift, *values)
            trial = dict(units=list(map(int, units)), width=width, family=family, objective=obj,
                         development=details)
            seen.add(units)
            trials.append(trial)
            return trial

        magnitude = candidate(np.argsort(ranked)[-width:], "magnitude")
        common = [magnitude]
        for _ in range(6):
            common.append(candidate(rng.choice(32, width, replace=False), "shared"))
        for family in ("random", "ga"):
            pool = list(common)
            while len(pool) < 19:
                if family == "random":
                    units = np.sort(rng.choice(32, width, replace=False))
                else:
                    top = sorted(pool, key=lambda r: r["objective"], reverse=True)[:4]
                    pair = rng.choice(len(top), 2, replace=False)
                    a, b = (set(top[k]["units"]) for k in pair)
                    agree = a & b
                    fill = rng.choice(sorted((a | b) - agree), width - len(agree), replace=False)
                    child = sorted(agree | set(fill))
                    new = rng.choice(sorted(set(range(32)) - set(child)))
                    child[int(rng.integers(width))] = new
                    units = np.sort(child)
                if tuple(units) not in seen:
                    pool.append(candidate(units, family))
            policy[f"prune_{width}_{family}"] = max(pool, key=lambda row: row["objective"])
        policy[f"prune_{width}_magnitude"] = magnitude

    # All 32 original units must reproduce the archived network bit-for-bit.
    np.testing.assert_array_equal(probability(parent, sel, "cheb", 3),
                                  probability(prune(parent, range(32)), sel, "cheb", 3))
    sprint = archived_models("central_gru")
    cheb_models = archived_models("cheb_stt_gru")

    def two_sources(record):
        return (np.mean([probability(net, record, "spf", 3) for net in sprint], axis=0),
                np.mean([probability(net, record, "cheb", 3) for net in cheb_models], axis=0))

    a, b = two_sources(cal)
    asel, bsel = two_sources(sel)
    ash, bsh = two_sources(shift)
    blend_trials = []
    for alpha in np.linspace(0, 1, 11):
        score_value, dev = objective(cal, sel, shift,
                                     (1-alpha)*a+alpha*b, (1-alpha)*asel+alpha*bsel, (1-alpha)*ash+alpha*bsh)
        blend_trials.append(dict(alpha=float(alpha), objective=score_value, development=dev))
    blend = max(blend_trials, key=lambda r: r["objective"])
    gap_trials = []
    for gap in (0., .01, .025, .05, .10):
        for persistence in (1, 2, 3):
            threshold = calibrate(b, cal, gap, persistence)
            nominal = metric(*score(bsel, sel, threshold, gap, persistence))
            stress = metric(*score(bsh, shift, threshold, gap, persistence))
            value = .65 * (nominal["recall"] or 0) + .35 * (stress["recall"] or 0)
            value -= .045 * (.65*max(nominal["uncredited_per100"]-5, 0) + .35*max(stress["uncredited_per100"]-5, 0))
            gap_trials.append(dict(gap=gap, persistence=persistence, objective=value,
                                   nominal=nominal, stress=stress,
                                   threshold=threshold if np.isfinite(threshold) else "inf"))
    hysteresis = max(gap_trials, key=lambda r: r["objective"])
    quant_error = None
    quantized = None
    try:
        quantized = torch.ao.quantization.quantize_dynamic(parent, {torch.nn.GRU, torch.nn.Linear}, dtype=torch.qint8)
        quant_score = probability(quantized, cal, "cheb", 3)
        quant_threshold = calibrate(quant_score, cal)
    except (AttributeError, RuntimeError, ImportError, NotImplementedError) as error:
        quantized = None
        quant_error = str(error)

    results = {}
    for condition in ("test", "noise", "bias", "drift", "flip"):
        record = load(condition)
        pruned = {}
        for name, selected in policy.items():
            model = prune(parent, selected["units"])
            t = float(selected["development"]["threshold"])
            pruned[name] = metric(*score(probability(model, record, "cheb", 3), record, t))
        alpha = blend["alpha"]
        spf, cheb = two_sources(record)
        mixture = (1-alpha)*spf+alpha*cheb
        pruned["fixed_blend"] = metric(*score(mixture, record, float(blend["development"]["threshold"])))
        pruned["hysteresis_only"] = metric(*score(cheb, record, float(hysteresis["threshold"]),
                                                  hysteresis["gap"], hysteresis["persistence"]))
        if quantized is not None:
            p = probability(quantized, record, "cheb", 3)
            f = probability(parent, record, "cheb", 3)
            mask = record["available"]
            pruned["dynamic_int8"] = metric(*score(p, record, quant_threshold)) | dict(
                mean_absolute_score_change=float(np.mean(np.abs(p[mask] - f[mask]))))
        results[condition] = pruned
    dump("extra_optimizations.json", dict(pruning_trials=trials, pruning_winners=policy,
         blend_trials=blend_trials, blend_winner=blend, hysteresis_trials=gap_trials,
         hysteresis_winner=hysteresis, int8_error=quant_error, holdouts=results))
    return policy, quantized


def benchmark(policies, quantized):
    data = load("test")
    rng = np.random.default_rng(827992)
    select = json.loads((OUT / "frozen_selection.json").read_text())
    locked = json.loads((OUT / "warning_results.json").read_text())
    models = {}
    for name, arm, feature, head in (("archived_spf", "central_gru", "spf", 3),
                                      ("archived_cheb", "cheb_stt_gru", "cheb", 3),
                                      ("archived_direct", "direct_gru", "direct", 3),
                                      ("archived_timing", "direct_timing_gru", "direct", 17)):
        members = archived_models(arm)
        models[name] = members, feature, head
        if name in ("archived_spf", "archived_cheb"):
            models[name + "_single"] = members[:1], feature, head
    for name, final in select["finalists"].items():
        cfg = Config(**final["screen_trial"]["cfg"])
        members = []
        for seed in (827211, 827212):
            member = Model(cfg).eval()
            member.load_state_dict(torch.load(OUT / "checkpoints" / f'{final["checkpoint_prefix"]}_{seed}.pt',
                                              weights_only=True))
            members.append(member)
        models[name] = members, cfg.features, cfg.head
        models[name + "_single"] = members[:1], cfg.features, cfg.head
    for name, policy in policies.items():
        models[name] = [prune(models["archived_cheb"][0][0], policy["units"])], "cheb", 3
    if quantized is not None:
        models["dynamic_int8"] = [quantized], "cheb", 3

    def neural(x, extra, models, head):
        p = [m(x, extra).softmax(1)[0] for m in models]
        return float(np.mean([float(a[1] if head == 3 else a[3:16].sum()) for a in p]))

    def eval_origin(name, readings, phase, well, cfg, history):
        compiled = name.startswith('fast_')
        name = name.removeprefix('fast_')
        if name in models:
            members, feature, head = models[name]
        else:
            feature = name
        h = torch.from_numpy(history)
        empty = torch.zeros((1, 19))
        if feature == "history":
            return neural(h, empty, members, head)
        if compiled:
            mean, cov, _ = observer(readings, phase-15*F.D.ANGLE_STEP, cfg, .10*SCALE, *PRIOR)
        else:
            mean, cov = F.D.posterior(readings, phase, cfg, .10*SCALE, PRIOR)
        args = (mean, cov, phase, well, cfg)
        if feature in ("cheb", "direct", "physics64"):
            nodes = F.NODES64 if feature == "physics64" else F.D.PARTICLES
            central, histogram = native.forecast(*args, nodes, chebyshev=feature == "cheb")
            if feature == "physics64":
                return float(histogram[:, 3:16].sum())
            additions = F.collapse(histogram)
        else:
            trajectory = native.integrate(np.ascontiguousarray(mean.T[:, :, None]), phase, cfg)
            central, additions = trajectory[1:, 0, :, 0].T, np.zeros((1, 3))
        extra = torch.from_numpy(np.column_stack((central * (-well[:, None]) / SCALE, additions)).astype(np.float32))
        if feature == "spf":
            return neural(h, extra, members, head)
        if feature in select["policies"]:
            params = select["policies"][feature]["values"]
            center, width, margin_limit, blend, _ = params
            spf = neural(h, extra, models["archived_spf"][0], 3)
            margin = np.min(np.abs(-central * well[:, None] - F.base.CORE))
            if abs(spf-center) <= width or margin <= margin_limit:
                _, histogram = native.forecast(*args)
                extra[:, 16:] = torch.from_numpy(F.collapse(histogram).astype(np.float32))
                cheb = neural(h, extra, models["archived_cheb"][0], 3)
                return (1-blend)*spf+blend*cheb
            return spf
        return neural(h, extra, members, head)

    valid = data["available"]
    ordinal = np.full(valid.shape, -1, dtype=int)
    ordinal[valid] = np.arange(valid.sum())
    samples = []
    for group in np.unique(data["groups"]):
        rows = np.flatnonzero(data["groups"] == group)
        flat = np.argwhere(valid[rows])
        for row, col in flat[rng.choice(len(flat), 12, replace=False)]:
            i = rows[row]
            t = ordinal[i, col]
            samples.append((i, col, data["observed"][i:i+1, F.HISTORY[col]], data["phase"][i:i+1, col],
                            data["well"][i:i+1, col], data["reported"][i], data["history"][t:t+1]))
    outcomes = {}
    arms = list(models) + ["physics64", *select["policies"], "fast_archived_spf", "fast_archived_cheb", "fast_conditional_de", "fast_conditional_random", "fast_physics64"]
    durations, errors = {k: [] for k in arms}, {k: [] for k in arms}
    with np.load(OUT / "test_scores.npz") as array:
        reference = {k: array["p_" + k.removeprefix("fast_")] for k in arms if "p_" + k.removeprefix("fast_") in array.files}
    with torch.inference_mode():
        for arm in arms:
            eval_origin(arm, *samples[0][2:])
        for sample in samples:
            for arm in rng.permutation(arms):
                start = perf_counter_ns()
                outcome = eval_origin(arm, *sample[2:])
                durations[arm].append((perf_counter_ns()-start)*1e-6)
                if arm in reference:
                    errors[arm].append(abs(outcome-reference[arm][sample[0], sample[1]]))
    for arm in arms:
        values = durations[arm]
        max_error = max(errors[arm], default=None)
        if max_error is not None and max_error > 2e-6:
            raise ValueError(f"Live path differs from scored candidate {arm}: {max_error}")
        outcomes[arm] = dict(p50_ms=float(np.median(values)), p95_ms=float(np.quantile(values, .95)),
                             n=len(values), score_max_error=max_error, durations_ms=values)
    assert locked["test"]["pooled"]["archived_cheb"]["events"] > 0
    dump("latency_and_parity.json", outcomes)


if __name__ == "__main__":
    torch.set_num_threads(1)
    policies, quantized = advanced_ablation()
    benchmark(policies, quantized)

