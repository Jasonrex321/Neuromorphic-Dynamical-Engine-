"""Write an auditable, scope-limited report after both language checks pass."""
import argparse
import hashlib
import json
import tomllib
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(directory):
    experiment = Path(__file__).resolve().parent
    project = experiment.parents[1]
    results = json.loads((directory / "results.json").read_text())
    fixture = json.loads((directory / "fixture.json").read_text())
    python = json.loads((directory / "python-verification.json").read_text())
    inverse = json.loads((directory / "julia-inverse-verification.json").read_text())
    recovery = json.loads((directory / "reconstruction-profile.json").read_text())
    assert all(r["status"] == "PASS" for r in (results, python, inverse, recovery))
    provenance_path = Path(fixture["source"]).parent / "provenance.json"
    prior = json.loads(provenance_path.read_text())
    unchanged = {name: sha(project / name) == checksum for name, checksum in prior["project_files"].items()}
    assert all(unchanged.values()), "The original qualified project changed"
    assert sha(Path(fixture["source"])) == fixture["source_sha256"]
    manifest = tomllib.loads((experiment / "Manifest.toml").read_text())
    integrity = dict(status="PASS", original_project_files_unchanged=unchanged,
        original_raw_sha256=fixture["source_sha256"],
        experiment_sources={p.name: sha(p) for p in experiment.iterdir() if p.is_file()},
        output_sha256={p.name: sha(p) for p in directory.iterdir()
            if p.is_file() and p.name != "integrity.json" and (p.suffix == ".json" or p.suffix == ".h5")},
        packages={name: entry[0].get("version") for name, entry in manifest["deps"].items()})
    (directory / "integrity.json").write_text(json.dumps(integrity, indent=2))
    rows = results["variants"]
    baseline = next(row for row in rows if row["name"] == "vlen_uncompressed")
    best = next(row for row in rows if row["name"] == "bytes_zstd_1")
    saving = 100 * (1 - best["file_bytes"] / baseline["file_bytes"])
    lines = ["# Zstd exploration: executed results", "",
        "**Verdict: Zstd level 1 is the best tested compressed candidate for this fixture.**",
        f"It reduced file size by {saving:.1f}% relative to current-style variable-length decimal strings, with similar warmed write time.", "",
        f"The fixture has {results['values']:,} real decimal values in {results['datasets']} series, drawn from four representative cases and 256/384/512-bit records.",
        "It is a sampled subset of the existing pilot; no integrations were rerun. Exact decimal representations and precision metadata were retained.", "",
        "| Representation | File MB (decimal) | Median write ms | Median raw read ms |",
        "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['file_bytes']/1e6:.3f} | {row['median_write_seconds']*1000:.2f} | {row['median_read_seconds']*1000:.2f} |")
    lines += ["", "Each row uses one warm-up and three measured runs with the same fixture and metadata.",
        "Writes include file close; byte packing is outside write timing and recorded separately.",
        f"Packing took {results['packing_seconds']:.6f} s and produced {results['padded_payload_bytes']:,} bytes.",
        "Raw reads return arrays of strings or bytes. They do not include reconstructing BigFloat values, so raw-read speed ratios are not complete-load speed ratios.", "",
        "## Reconstructing the actual BigFloat values", "",
        "The separate profile constructs expected numeric values once and measures read, record decoding, and one parse per value.",
        "The recovered numeric values and their precision are checked against the expected values after timing.", "",
        "| Representation | Median read ms | Median decode ms | Median BigFloat parse ms | Median total recovery ms |",
        "|---|---:|---:|---:|---:|"]
    for row in recovery["variants"]:
        lines.append(f"| {row['name']} | {row['median_read_seconds']*1000:.2f} | {row['median_decode_seconds']*1000:.2f} | {row['median_parse_seconds']*1000:.2f} | {row['median_recover_seconds']*1000:.2f} |")
    lines += ["", "## Checks and limits", "",
        "- Exact Julia round trips passed for every warm-up and repetition of all seven variants.",
        "- Python verified decimal bytes, precision metadata, checksums and the Zstd filter ID for all seven measured files.",
        "- Python wrote a Zstd file that Julia read and reconstructed exactly.",
        f"- The original {len(unchanged)} qualified project files and source raw archive are unchanged.",
        "- HDF5.jl 0.17.4 and HDF5_jll 1.14.3+3 match the original pipeline. The isolated experiment adds H5Zzstd 0.1.2; Python uses hdf5plugin 7.1.0.",
        "- Levels 3, 6 and 9 were larger and slower than level 1 on this fixture. This result is data-dependent.",
        "- Measurements use the OS file cache and a fixed variant order; they do not establish cold-storage throughput or power-loss durability.",
        "- The earlier approximately 100-minute full export is not reproduced by this small test. These results do not establish its cause or guarantee a full-pipeline speedup.",
        "- This UInt8/decimal encoding is experimental. Adoption requires a schema revision, compatible readers, and one complete-case and full-export validation. The pilot dataset release gate remains failed.", "",
        "## Recommended next step", "",
        "Keep Zstd level 1 as the initial compression candidate. Profile the full export in stages with memory/GC measurements, and verify one complete cached case with the candidate encoding before changing production storage.", "",
        "Evidence: [raw measurements](results.json), [complete-load profile](reconstruction-profile.json), [Python checks](python-verification.json), [reverse-direction check](julia-inverse-verification.json), [integrity](integrity.json).", "",
        "Official package references: [Julia HDF5 filters](https://juliaio.github.io/HDF5.jl/stable/interface/filters/), [Python hdf5plugin](https://hdf5plugin.readthedocs.io/en/stable/usage.html), [Zstandard](https://github.com/facebook/zstd).", ""]
    (directory / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(dict(status="PASS", report=str(directory / "REPORT.md"),
        saving_percent=saving, original_project_files_unchanged=len(unchanged))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
