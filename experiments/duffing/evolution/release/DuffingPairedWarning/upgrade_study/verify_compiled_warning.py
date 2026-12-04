"""! @file
@brief Replay the complete known-parameter confirmation split with the live compiled path.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import experiment as base
from upgrade_study import compiled_warning, features, forecast_integrators
from upgrade_study.compiled_warning import ARM, CompiledWarning

SCORE_TOLERANCE = 2e-6


def verify(run):
    """! @brief Require archived availability, scores, thresholds and episode counts.

    @param run Archived upgrade run containing known.npz and the locked model.
    @return Coverage and the maximum score error over all available origins.
    """
    engine = CompiledWarning.from_run(run)
    protocol = json.loads((run / "protocol.json").read_bytes())
    torch.set_num_threads(protocol["environment"]["threads"])
    records = []
    start = 0
    archive = run / "known.npz"
    with np.load(archive, allow_pickle=False) as saved:
        ticks = saved["monitor"]
        np.testing.assert_array_equal(ticks, base.MONITOR)
        for row in protocol["rows"]["test"]:
            initial, truth, noise, _ = features.generate(row)
            observed = truth[..., 0] + 0.10 * engine.scale * noise
            well = base.well_history(observed)
            windows = observed[:, ticks[:, None] + base.HISTORY_OFFSETS]
            previous = well[:, ticks - base.HISTORY]
            phase = initial[:, 2, None] + ticks * features.D.ANGLE_STEP
            result = engine.predict(
                windows.reshape(-1, base.HISTORY),
                phase.ravel(),
                row["config"],
                previous.ravel(),
            )
            span = slice(start, start + row["n"])
            available = saved["available"][span]
            expected = saved[f"probability_{ARM}"][span]
            probability = result.probability.reshape(expected.shape)
            np.testing.assert_array_equal(
                result.available.reshape(expected.shape), available
            )
            np.testing.assert_allclose(
                probability, expected, atol=SCORE_TOLERANCE, rtol=0
            )
            np.testing.assert_array_equal(
                result.threshold_met.reshape(expected.shape),
                available & (expected >= engine.threshold),
            )
            record = {key: saved[key][span] for key in ("well", "switch", "available")}
            record["leads"] = saved["first_leads"][span]
            counts, _ = features.score_alerts(probability, record, engine.threshold)
            np.testing.assert_array_equal(counts, saved[f"counts_{ARM}"][span])
            error = float(
                np.max(
                    np.abs(probability[available] - expected[available]), initial=0.0
                )
            )
            records.append(
                {
                    "id": row["id"],
                    "origins": int(available.sum()),
                    "max_abs_probability_difference": error,
                }
            )
            start = span.stop
        if start != saved["available"].shape[0]:
            raise ValueError("Upgrade protocol did not cover the entire archive")
    with archive.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    sources = (
        Path(__file__),
        Path(compiled_warning.__file__),
        Path(forecast_integrators.__file__),
    )
    return {
        "cases": records,
        "archive_sha256": checksum,
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
        },
        "score_tolerance": SCORE_TOLERANCE,
    }


def main():
    """! @brief Run the confirmation replay and optionally persist its receipt."""
    parser = argparse.ArgumentParser(
        description="Replay and verify the compiled Chebyshev warning path."
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = verify(args.run)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        with args.out.open("x", encoding="utf-8") as output:
            output.write(report)
    print(report, end="")


if __name__ == "__main__":
    main()
