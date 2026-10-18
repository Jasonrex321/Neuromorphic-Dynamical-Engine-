"""Reader contract tests using an explicitly synthetic, temporary release fixture."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from read_dataset import TrainingDataset, load_window, require_accepted_release


def rejected(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Invalid release was accepted")


def main(source):
    with tempfile.TemporaryDirectory(prefix="duffing-reader-fixture-") as name:
        root = Path(name)
        path = root / "training.h5"
        shutil.copyfile(source, path)
        rejected(lambda: TrainingDataset(path))
        rejected(lambda: load_window(path, "driven", 7))
        diagnostic = TrainingDataset(path, diagnostic=True)
        assert len(diagnostic) == 13
        first = diagnostic[0]
        old = load_window(path, first["case_id"], first["origin"], diagnostic=True)
        for key in ("history", "target", "future_phase"):
            np.testing.assert_array_equal(first[key], old[key])
            assert not first[key].flags.writeable
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = dict(test_fixture=True, software="PASS", numerical="PASS", dataset="PASS",
            files=[dict(path=path.name, sha256=checksum)])
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        marker = dict(status="PASS", manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
        (root / "ACCEPTED.json").write_text(json.dumps(marker), encoding="utf-8")
        training = TrainingDataset(path)
        assert len(training) == 13
        batch = training.batch([0, 1])
        assert batch["history"].shape == (2, 8, 3)
        assert batch["target"].shape == (2, 8, 1)
        assert batch["future_phase"].shape == (2, 8, 2)
        assert all(e["split"] == "train" for e in batch["metadata"])
        batch["history"][0, 0, 0] += 1
        np.testing.assert_array_equal(training[0]["history"], first["history"])
        assert len(TrainingDataset(path, split="test")) == 0
        rejected(lambda: training.batch([]))
        manifest["dataset"] = "FAIL"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        rejected(lambda: require_accepted_release(path))
        marker["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        (root / "ACCEPTED.json").write_text(json.dumps(marker), encoding="utf-8")
        rejected(lambda: require_accepted_release(path))
        manifest["dataset"] = "PASS"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        marker["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        (root / "ACCEPTED.json").write_text(json.dumps(marker), encoding="utf-8")
        with path.open("ab") as stream:
            stream.write(b"corruption")
        rejected(lambda: require_accepted_release(path))
    print("Release rejection, split selection, exact windows, immutable inputs and copied batches: PASS")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
