"""Check file checksums and reproduce saved warning scores."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from build_data import LOCK, OUT
from search_gru import archived_models, load, metric, probability, score


def check_files(root):
    manifest = root / "SHA256SUMS.txt"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Invalid path in checksum list: {name}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum differs: {name}")


def check_confirmation_scores():
    selection = json.loads((OUT / "frozen_selection.json").read_text(encoding="utf-8"))
    report = json.loads((OUT / "confirmation_results.json").read_text(encoding="utf-8"))
    policy = selection["policies"]["conditional_de"]
    tuned_rule = (policy["threshold"], policy["values"][4], policy["persistence"])
    rules = {
        "physics64": (selection["thresholds"]["physics64"],),
        "archived_cheb": (selection["thresholds"]["archived_cheb"],),
        "conditional_de": tuned_rule,
        "conditional_de_spf_only": tuned_rule,
    }
    fields = ("hits", "events", "uncredited", "uncredited_per100", "median_lead")
    for condition in ("confirm", "noise"):
        with np.load(OUT / f"confirmation_{condition}.npz") as saved:
            for name, rule in rules.items():
                counts, leads = score(saved[f"p_{name}"], saved, *rule)
                np.testing.assert_array_equal(
                    counts, saved[f"counts_{name}"], err_msg=f"{condition}: {name}"
                )
                actual = metric(counts, leads)
                expected = report[condition]["metrics"][name]
                for field in fields:
                    if actual[field] != expected[field]:
                        raise ValueError(f"{condition}: {name}: {field} differs from the report")
        print(f"Confirmation scores match: {condition}.")


def main():
    root = Path(__file__).resolve().parent
    check_files(root)
    torch.set_num_threads(1)
    record = load("test")
    models = archived_models("cheb_stt_gru")
    values = np.mean([probability(model, record, "cheb", 3) for model in models], axis=0)
    with np.load(OUT / "test_scores.npz") as archived:
        np.testing.assert_allclose(values, archived["p_archived_cheb_locked"], atol=5e-7, rtol=0)
        actual_counts, leads = score(values, record, float(LOCK["thresholds"]["cheb_stt_gru"]))
        np.testing.assert_array_equal(actual_counts, archived["counts_archived_cheb_locked"])
    totals = metric(actual_counts, leads)
    print(f'File checks passed. Replayed {totals["events"]} eligible transitions.')
    check_confirmation_scores()


if __name__ == "__main__":
    main()

