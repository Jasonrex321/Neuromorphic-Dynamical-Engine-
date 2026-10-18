"""End-to-end checks of user-facing data preparation; no numerical thresholds change."""
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

import h5py
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"app"))
import backend
import web_server


class UserWorkflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_outputs=backend.OUTPUTS
        cls.original_release=backend.RELEASE
        cls.qa_root=backend.OUTPUTS/"test-work"
        cls.qa_root.mkdir(parents=True,exist_ok=True)
        cls.temporary=tempfile.TemporaryDirectory(dir=cls.qa_root,prefix="workflow-")
        cls.scratch=Path(cls.temporary.name)
        cls.scratch.resolve().relative_to(cls.qa_root.resolve())
        backend.OUTPUTS=cls.scratch/"outputs"

    @classmethod
    def tearDownClass(cls):
        backend.OUTPUTS=cls.original_outputs
        backend.RELEASE=cls.original_release
        cls.scratch.resolve().relative_to(cls.qa_root.resolve())
        cls.temporary.cleanup()

    def test_01_original_acceptance_and_all_file_hashes(self):
        report=backend.verify_release(full=True)
        self.assertEqual((report["status"],report["checked_files"],report["cases"],report["windows"]),("PASS",5,32,1378))

    def test_02_task_inputs_reject_invalid_choices(self):
        for amplitude,solver in (("0.9","dp8"),("0.2","made-up")):
            with self.assertRaises(ValueError): backend.training_path(amplitude,solver)

    def test_03_preview_roles_and_values_match_source(self):
        p=backend.preview()
        self.assertEqual(len(p["times"]),512)
        origin=p["metadata"]["origin"]
        with h5py.File(backend.training_path(),"r") as file:
            g=file[f"trajectories/{p['metadata']['case_id']}"]
            for key,name in (("times","time"),("position","position"),("cosine","forcing_cos"),("sine","forcing_sin")):
                np.testing.assert_array_equal(p[key],g[name][origin-255:origin+257])

    def test_04_every_exported_window_matches_qualified_source(self):
        for amplitude in ("0.2","0.3"):
            for solver in ("dp8","irkgl16"):
                with self.subTest(amplitude=amplitude,solver=solver):
                    destination=backend.export_training(amplitude,solver)
                    self.assertFalse((destination/"INCOMPLETE.json").exists())
                    self.assertEqual(backend.read_json(destination/"EXPORT_COMPLETE.json")["status"],"PASS")
                    summary=backend.read_json(destination/"export-summary.json")
                    self.assertEqual(summary["normalization"],"none")
                    self.assertEqual(summary["dtype"],"Float64")
                    family_sets=[]
                    for split in backend.SPLITS:
                        ds=backend.dataset(amplitude,solver,split)
                        with np.load(destination/f"{split}.npz",allow_pickle=False) as loaded:
                            data={key:loaded[key] for key in loaded.files}
                        self.assertEqual(data["history"].shape,(len(ds),256,3))
                        self.assertEqual(data["target"].shape,(len(ds),256,1))
                        self.assertEqual(data["future_phase"].shape,(len(ds),256,2))
                        family_sets.append(set(data["family"].tolist()))
                        self.assertEqual(data["history"].dtype,np.float64)
                        self.assertFalse(any(a.dtype.hasobject for a in data.values()))
                        with h5py.File(backend.training_path(amplitude,solver),"r") as source:
                            times={c:source[f"trajectories/{c}/time"][...] for c in ds.features}
                        for i in range(len(ds)):
                            expected=ds[i]
                            for key in ("history","target","future_phase"):
                                np.testing.assert_array_equal(data[key][i],expected[key])
                            case,origin=expected["case_id"],expected["origin"]
                            self.assertEqual(str(data["case_id"][i]),case)
                            self.assertEqual(int(data["origin"][i]),origin)
                            np.testing.assert_array_equal(data["history_time"][i],times[case][origin-255:origin+1])
                            np.testing.assert_array_equal(data["target_time"][i],times[case][origin+1:origin+257])
                    self.assertFalse(family_sets[0]&family_sets[1] or family_sets[0]&family_sets[2] or family_sets[1]&family_sets[2])
                    for item in summary["files"]:
                        self.assertEqual(backend.sha(destination/item["path"]),item["sha256"])

    def test_05_csv_is_one_exact_labeled_example(self):
        path=backend.export_preview()
        with path.open(encoding="utf-8",newline="") as stream: rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),512)
        self.assertEqual({r["role"] for r in rows[:256]},{"observed_history"})
        self.assertEqual({r["role"] for r in rows[256:]},{"future_target"})
        np.testing.assert_array_equal([float(r["position"]) for r in rows],backend.preview()["position"])

    def test_06_repeated_exports_never_overwrite(self):
        a=backend.export_preview(); before=a.read_bytes(); b=backend.export_preview()
        self.assertNotEqual(a,b); self.assertEqual(a.read_bytes(),before)

    def test_07_corrupt_training_source_is_rejected(self):
        fixture=self.scratch/"corrupted"; fixture.mkdir()
        for name in ("manifest.json","ACCEPTED.json","training_a1_dp8.h5"):
            shutil.copy2(self.original_release/name,fixture/name)
        with (fixture/"training_a1_dp8.h5").open("r+b") as stream:
            stream.seek(200); old=stream.read(1); stream.seek(200); stream.write(bytes([old[0]^1]))
        with self.assertRaises(ValueError):
            backend.reader_module().TrainingDataset(fixture/"training_a1_dp8.h5")

    def test_08_solver_status_does_not_certify_partial_work(self):
        class Process:
            def __init__(self,value): self.value=value
            def poll(self): return self.value
        job=self.scratch/"status"; child=job/"run-fixture"; child.mkdir(parents=True)
        backend.write_json(child/"manifest.json",dict(software="PASS",numerical="PASS",dataset="PASS"))
        backend.write_json(child/"ACCEPTED.json",dict(status="PASS",manifest_sha256=backend.sha(child/"manifest.json")))
        self.assertEqual(backend.solver_status(job,Process(None))[0],"RUNNING")
        self.assertEqual(backend.solver_status(job,Process(1))[0],"INCOMPLETE")
        self.assertEqual(backend.solver_status(job,Process(0))[0],"ACCEPTED")
        backend.write_json(child/"ACCEPTED.json",dict(status="PASS",manifest_sha256="wrong"))
        self.assertEqual(backend.solver_status(job,Process(0))[0],"INCOMPLETE")

    def test_09_selected_release_must_match_supported_contract(self):
        result=backend.check_selectable_release(self.original_release)
        self.assertEqual(result["task_windows"],{"0.2":804,"0.3":574})
        with self.assertRaises(FileNotFoundError): backend.check_selectable_release(self.scratch)

    def test_10_http_ui_preview_and_request_boundaries(self):
        server=web_server.ThreadingHTTPServer(("127.0.0.1",0),web_server.Handler)
        worker=threading.Thread(target=server.serve_forever,daemon=True); worker.start()
        base=f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(base+"/api/summary") as response: self.assertEqual(json.load(response)["windows"],1378)
            for headers in ({},{"X-Duffing-Request":"1","Origin":"http://another-site.invalid"}):
                req=urllib.request.Request(base+"/api/check",data=b"{}",headers=headers)
                with self.assertRaises(urllib.error.HTTPError) as error: urllib.request.urlopen(req)
                self.assertEqual(error.exception.code,403)
            req=urllib.request.Request(base+"/api/preview",data=b"{}",headers={"X-Duffing-Request":"1"})
            with urllib.request.urlopen(req) as response: self.assertEqual(len(json.load(response)["times"]),512)
            with self.assertRaises(urllib.error.HTTPError): urllib.request.urlopen(base+"/download/%2e%2e/data/accepted-pilot/manifest.json")
            with web_server.LOCK: web_server.STATE["busy"]=True
            req=urllib.request.Request(base+"/api/select-generated",data=b"{}",headers={"X-Duffing-Request":"1"})
            with self.assertRaises(urllib.error.HTTPError): urllib.request.urlopen(req)
        finally:
            with web_server.LOCK: web_server.STATE["busy"]=False
            server.shutdown(); server.server_close(); worker.join(timeout=3)

    def test_11_generation_preflight_stops_before_creating_a_job(self):
        before=set((backend.OUTPUTS/"solver-runs").glob("*"))
        with mock.patch.object(backend,"environment",return_value=dict(julia=sys.executable,
                generation_ready=False,generation_note="Docker memory is too low")):
            with self.assertRaisesRegex(RuntimeError,"memory is too low"): backend.launch_solver()
        self.assertEqual(set((backend.OUTPUTS/"solver-runs").glob("*")),before)


if __name__=="__main__": unittest.main()
