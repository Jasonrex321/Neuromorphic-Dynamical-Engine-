"""Local browser interface. Publish only to localhost; this is not a public hosted service."""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
from pathlib import Path
import signal
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import backend

LOCK=threading.Lock()
STATE={"busy":False,"status":"Ready","message":"Choose a task to export or preview.","result":None}
SOLVER={"process":None,"directory":None}


def progress(message):
    with LOCK: STATE["message"]=message


def relative_output(path):
    return Path(path).resolve().relative_to(backend.OUTPUTS.resolve()).as_posix()


def start_operation(label, operation):
    with LOCK:
        if STATE["busy"]: raise ValueError("Another file operation is running. Wait for it to finish.")
        STATE.update(busy=True,status="Working",message=label,result=None)
    def work():
        try:
            result=operation()
            with LOCK: STATE.update(busy=False,status="Complete",message="Operation finished and verified.",result=result)
        except Exception as error:
            backend.OUTPUTS.mkdir(parents=True,exist_ok=True)
            (backend.OUTPUTS/"last-web-error.log").write_text(traceback.format_exc(),encoding="utf-8")
            with LOCK: STATE.update(busy=False,status="Needs attention",message=str(error),result=None)
    threading.Thread(target=work,daemon=True).start()


def export_result(amplitude,solver):
    path=backend.export_training(amplitude,solver,progress)
    return dict(kind="export",folder=relative_output(path),summary=backend.read_json(path/"export-summary.json"),
        files=[relative_output(p) for p in sorted(path.iterdir()) if p.is_file()])


def preview_result(amplitude,solver):
    example=backend.preview(amplitude,solver)
    return {key:(value.tolist() if hasattr(value,"tolist") else value) for key,value in example.items()}


def solver_result():
    if SOLVER["process"] and SOLVER["process"].poll() is None:
        raise ValueError("A numerical run is already active.")
    directory,process=backend.launch_solver()
    SOLVER.update(directory=directory,process=process)
    return dict(kind="solver",folder=relative_output(directory),message="Solver started; see the run panel below.")


def current_status():
    with LOCK: response=dict(STATE)
    if SOLVER["process"]:
        status,child=backend.solver_status(SOLVER["directory"],SOLVER["process"])
        log_path=SOLVER["directory"]/"progress.log"
        log=""
        if log_path.exists():
            with log_path.open("r",encoding="utf-8",errors="replace") as stream:
                stream.seek(max(0,log_path.stat().st_size-16000)); log=stream.read()
        response["solver"]=dict(status=status,folder=relative_output(child or SOLVER["directory"]),log=log)
    return response


class Handler(BaseHTTPRequestHandler):
    server_version="DuffingLocal/1"

    def send_json(self,value,status=200):
        self.send_bytes(json.dumps(value,ensure_ascii=False).encode(),"application/json; charset=utf-8",status)

    def send_bytes(self,payload,kind,status=200,filename=None):
        self.send_response(status)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(payload)))
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'self'")
        if filename: self.send_header("Content-Disposition",f'attachment; filename="{filename}"')
        self.end_headers(); self.wfile.write(payload)

    def do_GET(self):
        path=unquote(urlparse(self.path).path)
        try:
            if path=="/health": self.send_json({"status":"UP"}); return
            if path=="/api/status": self.send_json(current_status()); return
            if path=="/api/summary":
                release=backend.RELEASE
                manifest=backend.read_json(release/"manifest.json")
                marker=backend.read_json(release/"ACCEPTED.json")
                bound=marker.get("status")=="PASS" and marker.get("manifest_sha256")==backend.sha(release/"manifest.json")
                gates=all(manifest.get(k)=="PASS" for k in ("software","numerical","dataset"))
                if not bound or not gates: raise ValueError("Release acceptance record is invalid.")
                self.send_json(dict(cases=manifest["attempted_cases"],windows=sum(manifest["coverage"].values()),
                    tasks={a:sum(n for c,n in manifest["coverage"].items() if c.startswith(task+"_")) for a,task in backend.TASKS.items()},
                    environment=backend.environment(),
                    note="Acceptance marker checked. Use Check data for independent file-integrity verification.")); return
            static={"/":backend.ROOT/"app"/"web.html","/guide":backend.ROOT/"READ ME FIRST.html"}
            if path in static:
                self.send_bytes(static[path].read_bytes(),"text/html; charset=utf-8"); return
            if path.startswith("/docs/"):
                file=(backend.ROOT/path.lstrip("/")).resolve()
                if file.parent!=(backend.ROOT/"docs").resolve() or file.suffix!=".md": raise ValueError("Invalid document.")
                self.send_bytes(file.read_bytes(),"text/plain; charset=utf-8"); return
            if path.startswith("/figures/"):
                file=(backend.RELEASE/"figures"/path.removeprefix("/figures/")).resolve()
                if file.parent != (backend.RELEASE/"figures").resolve() or file.suffix not in (".png",".svg"):
                    raise ValueError("Invalid figure path.")
                self.send_bytes(file.read_bytes(),mimetypes.guess_type(file.name)[0]); return
            if path.startswith("/download/"):
                file=(backend.OUTPUTS/path.removeprefix("/download/")).resolve()
                file.relative_to(backend.OUTPUTS.resolve())
                if not file.is_file() or file.suffix not in (".npz",".csv",".json",".txt",".log"):
                    raise ValueError("Choose a generated export file.")
                self.send_bytes(file.read_bytes(),mimetypes.guess_type(file.name)[0] or "application/octet-stream",filename=file.name); return
            self.send_json({"error":"Not found"},404)
        except Exception as error: self.send_json({"error":str(error)},400)

    def do_POST(self):
        # A normal third-party website must not trigger file generation or solver work.
        origin=self.headers.get("Origin")
        expected=f"http://{self.headers.get('Host','')}"
        if self.headers.get("X-Duffing-Request")!="1" or (origin and origin!=expected):
            self.send_json({"error":"Use the application's local page to make changes."},403); return
        try:
            size=int(self.headers.get("Content-Length","0"))
            if not 0<=size<=8192: raise ValueError("Request too large.")
            value=json.loads(self.rfile.read(size) or b"{}")
            path=urlparse(self.path).path
            amplitude,solver=value.get("amplitude","0.2"),value.get("solver","dp8")
            if path=="/api/preview":
                with LOCK:
                    if STATE["busy"]: raise ValueError("Wait for the current file operation.")
                    result=preview_result(amplitude,solver)
                self.send_json(result); return
            if path=="/api/check":
                start_operation("Checking accepted files…",lambda:dict(kind="check",**backend.verify_release(full=bool(value.get("full")),progress=progress)))
            elif path=="/api/export": start_operation("Preparing training files…",lambda:export_result(amplitude,solver))
            elif path=="/api/csv":
                def csv_result():
                    file=backend.export_preview(amplitude,solver)
                    return dict(kind="preview",folder=relative_output(file.parent),files=[relative_output(file),relative_output(file.parent/"example-info.json")])
                start_operation("Saving one example…",csv_result)
            elif path=="/api/generate": start_operation("Starting numerical pipeline…",solver_result)
            elif path=="/api/stop":
                if not SOLVER["process"]: raise ValueError("No numerical run is active.")
                backend.stop_solver(SOLVER["directory"],SOLVER["process"])
            elif path=="/api/select-generated":
                with LOCK:
                    if STATE["busy"]: raise ValueError("Wait for the current export to finish before changing its source.")
                    if not SOLVER["process"]: raise ValueError("No run from this session is available.")
                    status,child=backend.solver_status(SOLVER["directory"],SOLVER["process"])
                    if status!="ACCEPTED": raise ValueError("The new dataset is not accepted.")
                    result=backend.check_selectable_release(child)
                    backend.RELEASE=result["release"]
            else: self.send_json({"error":"Not found"},404); return
            self.send_json({"status":"OK"})
        except Exception as error: self.send_json({"error":str(error)},400)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",default=os.environ.get("DUFFING_HOST","127.0.0.1"))
    parser.add_argument("--port",type=int,default=int(os.environ.get("DUFFING_PORT","8765")))
    args=parser.parse_args()
    server=ThreadingHTTPServer((args.host,args.port),Handler)
    def shutdown(*_):
        if SOLVER["process"] and SOLVER["process"].poll() is None:
            backend.stop_solver(SOLVER["directory"],SOLVER["process"])
        threading.Thread(target=server.shutdown,daemon=True).start()
    signal.signal(signal.SIGTERM,shutdown)
    signal.signal(signal.SIGINT,shutdown)
    print(f"Duffing local interface: http://{args.host}:{args.port}",flush=True)
    try: server.serve_forever()
    finally: server.server_close()


if __name__=="__main__": main()
