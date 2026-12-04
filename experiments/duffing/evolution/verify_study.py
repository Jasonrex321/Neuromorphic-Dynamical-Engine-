"""Check file checksums and repeat an archived warning score."""

import hashlib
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


if __name__ == "__main__":
    main()

