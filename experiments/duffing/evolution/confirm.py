"""Confirm previously frozen policies on a second set of oscillator settings."""
import json

import numpy as np
import torch

from build_data import F, OUT, build_row
from search_gru import (archived_models, bootstrap, dump, metric, policy_prediction,
                        probability, score, unpack)


def main():
    torch.set_num_threads(1)
    frozen = json.loads((OUT / "frozen_selection.json").read_text())
    controls = json.loads((OUT / "extra_optimizations.json").read_text())
    settings = [
        (.172, .291, 1.216), (.233, .340, 1.109), (.198, .251, 1.274),
        (.223, .304, 1.313), (.184, .222, 1.197), (.203, .285, 1.377),
        (.238, .287, 1.187), (.188, .345, 1.145), (.213, .293, 1.153),
    ]
    rows = [dict(id=f"confirm_{i}", config=config, n=40, seed=829800+i)
            for i, config in enumerate(settings)]
    dump("confirmation_protocol.json", rows)
    base_models = {k: archived_models(name) for k, name in
                   (("archived_spf", "central_gru"), ("archived_cheb", "cheb_stt_gru"))}
    raw = {row["id"]: F.generate(row, check=True) for row in rows}
    results = {}
    for mode in ("confirm", "noise"):
        features = [build_row(row, mode, raw[row["id"]])[0] for row in rows]
        record = {key: np.concatenate([group[key] for group in features]) for key in features[0]}
        probs = {
            name: np.mean([probability(model, record, feature, 3) for model in base_models[name]], axis=0)
            for name, feature in (("archived_spf", "spf"), ("archived_cheb", "cheb"))
        }
        probs["physics64"] = unpack(record["physics64"], record)
        probs["archived_spf_locked"] = probs["archived_spf"]
        probs["archived_cheb_locked"] = probs["archived_cheb"]
        t = {name: float(frozen["thresholds"][name]) for name in probs}
        choices = {}
        dispatch = {}
        for name, policy in frozen["policies"].items():
            probs[name], dispatch[name] = policy_prediction(
                policy["values"][:4], probs["archived_spf"], probs["archived_cheb"],
                unpack(record["margin"], record), record["available"])
            choices[name] = policy["values"][4], policy["persistence"]
            t[name] = float(policy["threshold"])
        blend, hyst = controls["blend_winner"], controls["hysteresis_winner"]
        alpha = blend["alpha"]
        probs["fixed_blend"] = (1-alpha)*probs["archived_spf"]+alpha*probs["archived_cheb"]
        t["fixed_blend"] = float(blend["development"]["threshold"])
        probs["hysteresis_only"] = probs["archived_cheb"]
        t["hysteresis_only"] = float(hyst["threshold"])
        choices["hysteresis_only"] = hyst["gap"], hyst["persistence"]
        for key in ("conditional_de", "conditional_random"):
            name = key + "_spf_only"
            probs[name] = probs["archived_spf"]
            choices[name] = choices[key]
            t[name] = t[key]
        metrics, counts = {}, {}
        for name, values in probs.items():
            sc = (values, record, t[name], *choices.get(name, (0., 1)))
            n, leads = score(*sc)
            counts[name] = n
            settings = {group: metric(*score(*sc, record["groups"] == group))
                        for group in np.unique(record["groups"])}
            metrics[name] = metric(n, leads) | dict(settings=settings, settings_under_cap=sum(
                x["uncredited_per100"] <= 5 for x in settings.values()))
        paired = {name: bootstrap(counts, record["groups"], name, "archived_cheb") for name in
                  ("conditional_de", "conditional_de_spf_only", "conditional_random",
                   "conditional_random_spf_only", "physics64", "hysteresis_only")}
        paired["conditional_de_vs_spf_only"] = bootstrap(counts, record["groups"],
                                                        "conditional_de", "conditional_de_spf_only")
        results[mode] = dict(metrics=metrics, dispatch=dispatch, paired=paired)
        np.savez_compressed(OUT / f"confirmation_{mode}.npz", groups=record["groups"],
                            available=record["available"], switch=record["switch"], leads=record["leads"],
                            **{f"p_{k}": v for k,v in probs.items()},
                            **{f"counts_{k}": v for k,v in counts.items()})
        dump("confirmation_results.json", results)
    dump("confirmation_truth.json", {k: v[-1] for k, v in raw.items()})


if __name__ == "__main__":
    main()

