
"""Capture the published Python demo and a matched tanh control for Julia."""
import hashlib
import os
from pathlib import Path
import runpy
import struct

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["MPLBACKEND"] = "Agg"
import json
import numpy as np
import scipy
import scipy.linalg

root = Path(__file__).resolve().parent
source = root / "QT_ESN_tutorial_paper_final.py"
dataset = root / "MackeyGlass_t17.txt"
os.chdir(root)
published = runpy.run_path(str(source))
data = published["data"]
win = published["Win"]
weights = published["W"]
qt = published["Y"].ravel()
state = np.zeros((weights.shape[0], 1))
design = np.empty_like(published["X"])
train = published["trainLen"]
washout = published["initLen"]
leak = published["a"]
for t, position in enumerate(data[:train]):
    state = (1 - leak) * state + leak * np.tanh(
        win @ np.array([[1.0], [position]]) + weights @ state
    )
    if t >= washout:
        design[:, t - washout] = np.r_[1.0, position, state.ravel()]
readout = scipy.linalg.solve(
    design @ design.T + published["reg"] * np.eye(design.shape[0]),
    design @ published["Yt"].T,
).ravel()
position = data[train]
tanh = np.empty_like(qt)
for t in range(len(tanh)):
    state = (1 - leak) * state + leak * np.tanh(
        win @ np.array([[1.0], [position]]) + weights @ state
    )
    position = readout @ np.r_[1.0, position, state.ravel()]
    tanh[t] = position

# Little-endian Float64 in column-major order for direct Julia reads.
fixture = root / "fixture.bin"
with fixture.open("wb") as stream:
    stream.write(struct.pack("<4I", weights.shape[0], data.size, qt.size, 1))
    for array in (win, weights, data, qt, tanh):
        stream.write(np.asarray(array, dtype="<f8").tobytes(order="F"))
metadata = {
    "upstream_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "data_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
    "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
}
(root / "fixture.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
