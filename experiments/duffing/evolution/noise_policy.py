"""Check whether calibrating for high sensor noise preserves warning utility."""
import json
import numpy as np
import torch

from build_data import OUT, F, build_row
from search_gru import archived_models, calibrate, dump, load, metric, probability, score


def combine(rows, mode, raw=None):
    chunks = [build_row(row, mode, (F.generate(row, check=True) if raw is None else raw[row["id"]]))[0]
              for row in rows]
    return {key: np.concatenate([g[key] for g in chunks]) for key in chunks[0]}


def main():
    torch.set_num_threads(1)
    train_design = F.design(False)["calibrate"]
    cal = load("calibrate")
    cal_noise = combine(train_design, "noise")
    arms = {"spf": archived_models("central_gru"), "cheb": archived_models("cheb_stt_gru")}

    def p(arm, data):
        return np.mean([probability(model, data, arm, 3) for model in arms[arm]], axis=0)

    candidates = []
    for arm in arms:
        easy, hard = p(arm, cal), p(arm, cal_noise)
        candidates.append(dict(arm=arm, label="nominal_only", threshold=calibrate(easy, cal),
                               gap=0., persistence=1))
        scores = np.r_[easy[cal["available"]], hard[cal_noise["available"]]]
        levels = np.r_[np.unique(np.quantile(scores, np.linspace(.72, 1., 101))), np.inf]
        for gap in (0., .025, .07, .10):
            for persistence in (1, 2, 3, 4):
                best = None
                for threshold in levels:
                    nom = metric(*score(easy, cal, threshold, gap, persistence))
                    stress = metric(*score(hard, cal_noise, threshold, gap, persistence))
                    if max(nom["uncredited_per100"], stress["uncredited_per100"]) > 4.:
                        continue
                    quality = .5*(nom["recall"]+stress["recall"])
                    if best is None or quality > best["selection_quality"]:
                        best = dict(arm=arm, label="noise_robust", threshold=float(threshold),
                                    gap=gap, persistence=persistence, selection_quality=quality,
                                    calibration_nominal=nom, calibration_high_noise=stress)
                candidates.append(best)
    selected = [row for row in candidates if row["label"] == "nominal_only"]
    for arm in arms:
        selected.append(max((row for row in candidates if row["arm"] == arm and row["label"] == "noise_robust"),
                            key=lambda item: item["selection_quality"]))
    def guarded(obj):
        if isinstance(obj, dict): return {k: guarded(v) for k, v in obj.items()}
        if isinstance(obj, list): return [guarded(v) for v in obj]
        if isinstance(obj, float) and not np.isfinite(obj): return "inf"
        return obj
    dump("noise_search.json", guarded(dict(candidates=candidates, selected=selected)))
    points = [(.183,.281,1.189),(.212,.322,1.116),(.236,.260,1.259),
              (.195,.240,1.303),(.226,.338,1.228),(.204,.289,1.350)]
    rows = [dict(id=f"noise_verify_{j}", config=config, n=32, seed=829881+j)
            for j,config in enumerate(points)]
    raw = {row["id"]: F.generate(row, check=True) for row in rows}
    output = {}
    for mode in ("nominal", "noise"):
        data = combine(rows, mode, raw)
        values = {arm: p(arm, data) for arm in arms}
        evidence, arrays = {}, {}
        for cfg in selected:
            var = f'{cfg["arm"]}_{cfg["label"]}'
            nominal = values[cfg["arm"]]
            args = nominal, data, cfg["threshold"], cfg["gap"], cfg["persistence"]
            counts, leads = score(*args)
            arrays[f"counts_{var}"] = counts
            evidence[var] = metric(counts, leads)
            evidence[var]["settings"] = {group: metric(*score(*args, data["groups"] == group))
                                         for group in np.unique(data["groups"])}
        output[mode] = evidence
        np.savez_compressed(OUT / f"noise_recalibration_{mode}.npz", groups=data["groups"],
                            available=data["available"], leads=data["leads"], switch=data["switch"],
                            **{f"p_{k}": v for k, v in values.items()}, **arrays)
    dump("noise_recalibration_results.json", guarded(dict(rows=rows, selected=selected, results=output,
         truth={k:v[-1] for k,v in raw.items()})))


if __name__ == "__main__":
    main()

