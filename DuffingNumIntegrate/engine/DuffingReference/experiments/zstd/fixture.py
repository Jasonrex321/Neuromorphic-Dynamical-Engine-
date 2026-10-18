"""Extract cached exact decimal values; independently verify experimental files."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import h5py
import numpy as np


def digest(values):
    return hashlib.sha256("\n".join(values).encode("ascii")).hexdigest()


def prepare(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "fixture.json"
    if target.exists():
        raise FileExistsError(target)
    cases = ["a1_x1_v1_p1", "a1_x4_v2_p2", "a2_x1_v1_p1", "a2_x4_v2_p2"]
    datasets = []
    with h5py.File(source, "r") as file:
        for case in cases:
            root = file[f"references/{case}"]
            selected = int(root.attrs["selected_level"])
            for component in ("position", "velocity"):
                level = root[f"level_{selected}"]
                values = level[component].asstr()[::5].tolist()
                datasets.append(dict(name=f"{case}_{component}", values=values,
                    precision_bits=int(level.attrs["precision_bits"]),
                    source_dataset=level[component].name, index_stride=5,
                    sha256=digest(values)))
        # Exercise the other reference precisions as well as the selected states.
        root = file[f"references/{cases[0]}"]
        for label, dataset, bits in (
            ("r0_position", root["level_1/position"], int(root["level_1"].attrs["precision_bits"])),
            ("disagreement_position", root["disagreement_position"], int(root.attrs["disagreement_precision_bits"]))):
            values = dataset.asstr()[::5].tolist()
            datasets.append(dict(name=label, values=values, precision_bits=bits,
                source_dataset=dataset.name, index_stride=5, sha256=digest(values)))
    with source.open("rb") as stream:
        source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    fixture = dict(source=str(source.resolve()), source_sha256=source_sha,
        selection="Every fifth dense sample, endpoints included; four predeclared representative cases; 256/384/512-bit decimal records.",
        datasets=datasets, python=platform.python_version(), h5py=h5py.__version__, numpy=np.__version__)
    target.write_text(json.dumps(fixture, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(dict(fixture=str(target), datasets=len(datasets),
        values=sum(len(d["values"]) for d in datasets), source_sha256=source_sha)))


def verify(directory):
    import hdf5plugin
    fixture = json.loads((directory / "fixture.json").read_text(encoding="utf-8"))
    report = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    checked = []
    for variant in report["variants"]:
        path = directory / variant["file"]
        with h5py.File(path, "r") as file:
            for expected in fixture["datasets"]:
                dataset = file[expected["name"]]
                encoding = file.attrs["encoding"]
                if isinstance(encoding, bytes):
                    encoding = encoding.decode("ascii")
                if encoding == "decimal_ascii_zero_padded_columns":
                    # Julia's (width, records) column-major array is (records, width) in h5py.
                    actual = [row.tobytes().rstrip(b"\x00").decode("ascii") for row in dataset[()]]
                else:
                    actual = dataset.asstr()[()].tolist()
                assert actual == expected["values"], (path.name, expected["name"])
                assert int(dataset.attrs["precision_bits"]) == expected["precision_bits"]
                assert digest(actual) == expected["sha256"]
                filters = dataset.id.get_create_plist()
                if variant["codec"] == "zstd":
                    assert any(filters.get_filter(i)[0] == 32015 for i in range(filters.get_nfilters()))
        checked.append(dict(file=path.name, status="PASS"))
    # Exercise the opposite direction using the same exact bytes and metadata.
    inverse = directory / "python-written-zstd.h5"
    with h5py.File(inverse, "x") as file:
        file.attrs["encoding"] = "decimal_ascii_zero_padded_columns"
        for expected in fixture["datasets"]:
            values = expected["values"]
            width = max(map(len, values))
            array = np.zeros((len(values), width), dtype=np.uint8)
            for i, value in enumerate(values):
                array[i, :len(value)] = np.frombuffer(value.encode("ascii"), dtype=np.uint8)
            ds = file.create_dataset(expected["name"], data=array,
                chunks=(min(1024, len(values)), width), **hdf5plugin.Zstd(clevel=3))
            ds.attrs["precision_bits"] = expected["precision_bits"]
    from importlib.metadata import version
    result = dict(status="PASS", files=checked, inverse_file=inverse.name,
        python=platform.python_version(), h5py=h5py.__version__, numpy=np.__version__,
        hdf5plugin=version("hdf5plugin"), check="Exact decimal bytes, precision metadata, SHA-256 and actual Zstd filter ID")
    (directory / "python-verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        if args.source is None:
            parser.error("prepare requires --source")
        prepare(args.source, args.directory)
    else:
        verify(args.directory)
