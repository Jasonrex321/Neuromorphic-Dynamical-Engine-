"""A small Windows-friendly desktop front end using Python's standard Tk toolkit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

import backend

BLUE = "#1556b8"
NAVY = "#172b49"
MUTED = "#4c6078"


def open_path(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Not found: {path}")
    if os.name == "nt":
        os.startfile(path)
    else:
        webbrowser.open(path.as_uri())


class ScrollPage(ttk.Frame):
    def __init__(self,parent):
        super().__init__(parent)
        self.canvas=tk.Canvas(self,background="#edf2f8",highlightthickness=0)
        scrollbar=ttk.Scrollbar(self,orient="vertical",command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right",fill="y"); self.canvas.pack(side="left",fill="both",expand=True)
        self.body=ttk.Frame(self.canvas,padding=20)
        self.window=self.canvas.create_window((0,0),window=self.body,anchor="nw")
        self.body.bind("<Configure>",lambda e:self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",self.resize)

    def resize(self,event):
        self.canvas.itemconfigure(self.window,width=event.width)
        def wrap(widget):
            if isinstance(widget,ttk.Label) and int(float(widget.cget("wraplength") or 0)):
                widget.configure(wraplength=max(350,event.width-45))
            for child in widget.winfo_children(): wrap(child)
        wrap(self.body)


class App:
    def __init__(self, root, automatic_check=True):
        self.root = root
        self.events = queue.Queue()
        self.busy = False
        self.process = None
        self.run_directory = None
        self.last_output = None
        self.buttons = []
        root.title("Duffing Solver — data made understandable")
        root.geometry("1120x820")
        root.minsize(880, 700)
        root.configure(bg="#edf2f8")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#edf2f8")
        style.configure("TLabel", background="#edf2f8", foreground=NAVY, font=("Segoe UI", 11))
        style.configure("Title.TLabel", font=("Segoe UI", 25, "bold"))
        style.configure("Heading.TLabel", font=("Segoe UI", 15, "bold"))
        style.configure("Small.TLabel", font=("Segoe UI", 10), foreground=MUTED)
        style.configure("TButton", font=("Segoe UI", 11), padding=(14, 10))
        style.configure("Primary.TButton", background=BLUE, foreground="white")
        style.map("Primary.TButton", background=[("active", "#0e408c"), ("disabled", "#8094ad")])
        style.configure("TNotebook", background="#edf2f8", borderwidth=0)
        style.configure("TNotebook.Tab", font=("Segoe UI", 11), padding=(18, 10))
        outer = ttk.Frame(root, padding=24)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Duffing Solver", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, text="Explore the accepted data • prepare training files • generate another validated pilot",
                  style="Small.TLabel").pack(anchor="w", pady=(4, 16))
        self.tabs = ttk.Notebook(outer)
        self.tabs.pack(fill="both", expand=True)
        self.pages=[ScrollPage(self.tabs) for _ in range(4)]
        self.home, self.use, self.generate, self.help = [page.body for page in self.pages]
        for frame, title in zip(self.pages,
                                ("1  Start here", "2  Use the data", "3  Create another dataset", "Help & files")):
            self.tabs.add(frame, text=title)
        root.bind("<MouseWheel>",self.scroll)
        self.status = tk.StringVar(value="Ready. The original data stay separate from your new exports.")
        ttk.Separator(outer).pack(fill="x", pady=(12, 8))
        ttk.Label(outer, textvariable=self.status, wraplength=1020, style="Small.TLabel").pack(anchor="w")
        self.build_home()
        self.build_use()
        self.build_generate()
        self.build_help()
        root.after(100, self.poll_events)
        root.protocol("WM_DELETE_WINDOW", self.close)
        if automatic_check:
            root.after(250, self.check_training)

    def scroll(self,event):
        page=self.pages[self.tabs.index("current")]
        bounds=page.canvas.bbox("all")
        if bounds and bounds[3]>page.canvas.winfo_height():
            page.canvas.yview_scroll(int(-event.delta/120),"units")

    def button(self, parent, text, command, primary=False, **pack):
        widget = ttk.Button(parent, text=text, command=command, style="Primary.TButton" if primary else "TButton")
        widget.pack(**(pack or dict(anchor="w", pady=5)))
        self.buttons.append(widget)
        return widget

    def paragraph(self, parent, text, small=False):
        label = ttk.Label(parent, text=text, wraplength=990, justify="left", style="Small.TLabel" if small else "TLabel")
        label.pack(anchor="w", fill="x", pady=(4, 12))
        return label

    def heading(self, parent, text):
        ttk.Label(parent, text=text, style="Heading.TLabel").pack(anchor="w", pady=(3, 8))

    def build_home(self):
        self.heading(self.home, "Your first dataset is already prepared")
        self.paragraph(self.home, "This program simulates a nonlinear spring that is damped and periodically pushed. "
            "It records the motion and checks the numerical accuracy before allowing examples into a training dataset.")
        self.badge = tk.StringVar(value="Accepted pilot located below; file integrity check pending.")
        ttk.Label(self.home, textvariable=self.badge, foreground=BLUE, font=("Segoe UI",12,"bold"), wraplength=980).pack(anchor="w",pady=8)
        self.paragraph(self.home, "32 starting cases • 1,378 paired examples • 256 observed samples → 256 future positions", True)
        actions = ttk.Frame(self.home)
        actions.pack(anchor="w",pady=8)
        self.button(actions, "Export data for training", lambda:self.tabs.select(self.pages[1]), True, side="left",padx=(0,8))
        self.button(actions, "Read the illustrated guide", lambda:self.safe_open(backend.ROOT/"READ ME FIRST.html"), side="left")
        self.heading(self.home, "Three steps to your first training batch")
        self.paragraph(self.home, "1. Open “Use the data” and choose Task 1 (A=0.2).\n"
            "2. Click “Create training export”. The training, validation and test files stay separate.\n"
            "3. Open the new export folder. Its READ ME explains the arrays and how to load them.")
        self.paragraph(self.home, "You do not need to run Julia or regenerate the oscillator to use the existing data. "
            "This application prepares data; it does not train a neural network.", True)
        links=ttk.Frame(self.home); links.pack(anchor="w",pady=5)
        self.button(links,"Open original data folder",lambda:self.safe_open(backend.RELEASE),side="left",padx=(0,8))
        self.button(links,"Check all original data",self.check_all,side="left")

    def build_use(self):
        self.heading(self.use,"Choose one learning task")
        selectors=ttk.Frame(self.use); selectors.pack(fill="x",pady=5)
        self.amplitude=tk.StringVar(value="Task 1 — A=0.2 (804 examples)")
        self.method=tk.StringVar(value="DP8 — start here")
        for title,variable,values in (("Forcing amplitude",self.amplitude,["Task 1 — A=0.2 (804 examples)","Task 2 — A=0.3 (574 examples)"]),
                                      ("Numerical solver",self.method,["DP8 — start here","IRKGL16 — comparison version"])):
            frame=ttk.Frame(selectors); frame.pack(side="left",fill="x",expand=True,padx=(0,16))
            ttk.Label(frame,text=title,style="Small.TLabel").pack(anchor="w",pady=3)
            ttk.Combobox(frame,textvariable=variable,values=values,state="readonly",font=("Segoe UI",11),width=39).pack(fill="x")
        self.paragraph(self.use,"Keep the two amplitudes as separate tasks. Both solver versions use the same example locations and family splits.",True)
        buttons=ttk.Frame(self.use); buttons.pack(anchor="w",pady=3)
        self.button(buttons,"Create training export",self.export,True,side="left",padx=(0,8))
        self.button(buttons,"Show one example",self.show_preview,side="left",padx=(0,8))
        self.button(buttons,"Save example as CSV",self.save_preview,side="left")
        self.canvas=tk.Canvas(self.use,height=230,bg="white",highlightbackground="#cbd6e5",highlightthickness=1)
        self.canvas.pack(fill="both",expand=True,pady=(14,8))
        self.canvas.create_text(35,45,text="Click “Show one example” to see the observed history and future target.",anchor="w",fill=MUTED,font=("Segoe UI",11))
        self.example_caption=tk.StringVar(value="Blue = observed position. Orange = future position the model should predict.")
        ttk.Label(self.use,textvariable=self.example_caption,style="Small.TLabel",wraplength=980).pack(anchor="w")
        self.paragraph(self.use,"Exports contain train.npz, validation.npz and test.npz, a READ ME and a source/checksum summary. "
            "Values are unnormalized Float64; fit normalization on train only. The CSV is just one example, not the full dataset.",True)
        self.button(self.use,"Open my latest export",self.open_latest)

    def selected(self):
        return ("0.2" if self.amplitude.get().startswith("Task 1") else "0.3",
                "dp8" if self.method.get().startswith("DP8") else "irkgl16")

    def build_generate(self):
        self.heading(self.generate,"Generate another copy of the validated pilot")
        self.paragraph(self.generate,"Use this only when you need a fresh solver run. It repeats the established 32-case experiment, "
            "checks both numerical methods, compares references, measures accuracy and writes new results.")
        self.paragraph(self.generate,"Requires Julia 1.12.6 and its frozen package environment. This is much slower than exporting the existing data. "
            "With compatible cached references it avoids recomputing those references; it still reruns qualification. "
            "No completion time is guaranteed. First-time reference generation can take substantially longer.",True)
        actions=ttk.Frame(self.generate); actions.pack(anchor="w",pady=8)
        self.generate_button=self.button(actions,"Start a new validated run",self.start_generation,True,side="left",padx=(0,8))
        self.button(actions,"Open solver runs folder",lambda:self.open_outputs("solver-runs"),side="left")
        self.stop_button=self.button(actions,"Stop this run",self.stop_generation,side="left",padx=(8,0))
        self.stop_button.state(["disabled"])
        self.button(self.generate,"Use an accepted results folder…",self.choose_release)
        self.run_label=tk.StringVar(value="No new solver run started in this session.")
        ttk.Label(self.generate,textvariable=self.run_label,wraplength=980).pack(anchor="w",pady=10)
        self.log=tk.Text(self.generate,height=12,wrap="word",font=("Consolas",10),bg="white",fg=NAVY,state="disabled")
        self.log.pack(fill="both",expand=True,pady=8)
        self.paragraph(self.generate,"Accepted = all three release gates PASS with a matching acceptance marker. "
            "Incomplete or failed output stays in its own folder and must not be used as reference training data. "
            "The original accepted pilot is never replaced. Changing the physics or accuracy contract is an advanced, separately validated task.",True)

    def build_help(self):
        self.heading(self.help,"Where everything lives")
        self.paragraph(self.help,"data/accepted-pilot — original accepted HDF5 files, figures and scientific evidence.\n"
            "outputs/training-exports — your new NumPy training files.\n"
            "outputs/previews — readable examples you saved as CSV.\n"
            "outputs/solver-runs — new numerical runs and their progress logs.\n"
            "engine — recovered Julia solver and its original technical documentation.\n"
            "archive — original audit tools and run logs; retained as historical evidence.\n"
            "cache — verified references and Julia packages that speed later runs.")
        self.heading(self.help,"Plain-language answers")
        self.paragraph(self.help,"A case is one starting position, starting velocity and forcing phase. A window is one history/forecast pair. "
            "Windows overlap, so 1,378 windows do not mean 1,378 independent experiments. "
            "All quantities are nondimensional: they are not automatically metres or seconds. "
            "Only listed windows are qualified; the full raw trajectories contain unverified tails.",True)
        links=ttk.Frame(self.help); links.pack(anchor="w",pady=5)
        self.button(links,"Open complete guide",lambda:self.safe_open(backend.ROOT/"READ ME FIRST.html"),side="left",padx=(0,8))
        self.button(links,"Open files & glossary",lambda:self.safe_open(backend.ROOT/"docs"/"FILES AND TERMS.md"),side="left")
        self.button(self.help,"Switch back to the original pilot",lambda:self.select_release(backend.ORIGINAL_RELEASE))
        self.button(self.help,"Check software setup",self.check_environment)
        self.setup_text=tk.StringVar(value="Using existing data needs Python, NumPy and h5py. Regeneration also needs Julia.")
        ttk.Label(self.help,textvariable=self.setup_text,wraplength=980,style="Small.TLabel").pack(anchor="w",pady=8)
        self.paragraph(self.help,"The scientific archive keeps its original filenames because its acceptance record identifies those names. "
            "The application gives them readable labels. Old absolute paths inside historical reports describe the original run; "
            "current workflows find files relative to this folder.",True)

    def safe_open(self,path):
        try: open_path(path)
        except Exception as error: messagebox.showerror("Could not open this item",str(error),parent=self.root)

    def open_outputs(self,name):
        path=backend.OUTPUTS/name; path.mkdir(parents=True,exist_ok=True); self.safe_open(path)

    def open_latest(self):
        if self.last_output: self.safe_open(self.last_output)
        else: self.open_outputs("training-exports")

    def start_work(self,operation,finished):
        if self.busy:
            self.status.set("Please wait for the current file operation to finish."); return
        self.busy=True
        for button in self.buttons: button.state(["disabled"])
        def worker():
            try: self.events.put(("done",(finished,operation())))
            except Exception as error:
                text=str(error)
                if isinstance(error,ModuleNotFoundError):
                    text="A Python data package is missing. Run tools/SET UP PYTHON.cmd, then reopen the application.\n\n"+text
                backend.OUTPUTS.mkdir(parents=True,exist_ok=True)
                (backend.OUTPUTS/"last-app-error.log").write_text(traceback.format_exc(),encoding="utf-8")
                self.events.put(("error",text))
        threading.Thread(target=worker,daemon=True).start()

    def progress(self,message): self.events.put(("progress",message))

    def poll_events(self):
        try:
            while True:
                event,value=self.events.get_nowait()
                if event=="progress": self.status.set(value)
                else:
                    self.busy=False
                    for button in self.buttons: button.state(["!disabled"])
                    if self.process and self.process.poll() is None: self.generate_button.state(["disabled"])
                    else: self.stop_button.state(["disabled"])
                    if event=="error":
                        self.status.set("Operation stopped. Details saved to outputs/last-app-error.log.")
                        messagebox.showerror("This operation needs attention",value,parent=self.root)
                    else:
                        callback,result=value; callback(result)
        except queue.Empty: pass
        self.root.after(100,self.poll_events)

    def check_training(self):
        self.start_work(lambda:backend.verify_release(progress=self.progress),
            lambda result:(self.badge.set("Ready — accepted pilot and all four training files verified"),self.status.set("Training data verified. Choose “Use the data” to export or preview.")))

    def check_all(self):
        self.start_work(lambda:backend.verify_release(full=True,progress=self.progress),
            lambda result:(self.status.set("All five original data files match their accepted checksums."),
                messagebox.showinfo("Original data verified","The four training files and full raw archive match the accepted release. This checks file integrity; it does not rerun the numerical solvers.",parent=self.root)))

    def export(self):
        amplitude,solver=self.selected()
        self.start_work(lambda:backend.export_training(amplitude,solver,self.progress),self.export_finished)

    def export_finished(self,path):
        self.last_output=path
        self.status.set(f"Training export verified and saved: {path}")
        messagebox.showinfo("Your training files are ready",f"Created train.npz, validation.npz and test.npz.\n\nSaved in:\n{path}\n\nClick “Open my latest export” to see the files and their READ ME.",parent=self.root)

    def show_preview(self):
        amplitude,solver=self.selected()
        self.start_work(lambda:backend.preview(amplitude,solver),self.draw_preview)

    def draw_preview(self,example):
        canvas=self.canvas; canvas.delete("all")
        width=max(700,canvas.winfo_width()); height=max(220,canvas.winfo_height())
        left,right,top,bottom=70,width-22,20,height-48
        times,positions=example["times"],example["position"]
        low,high=float(min(positions)),float(max(positions)); padding=max((high-low)*0.12,0.05)
        low-=padding; high+=padding
        sx=lambda value:left+(float(value)-float(times[0]))/(float(times[-1])-float(times[0]))*(right-left)
        sy=lambda value:bottom-(float(value)-low)/(high-low)*(bottom-top)
        for i in range(5):
            y=top+(bottom-top)*i/4
            canvas.create_line(left,y,right,y,fill="#e4ebf4")
            canvas.create_text(left-9,y,text=f"{high-(high-low)*i/4:.2f}",anchor="e",fill=MUTED)
        canvas.create_line(left,top,left,bottom,right,bottom,fill=MUTED)
        for first,last,color in ((0,256,BLUE),(255,512,"#c45a14")):
            points=[coordinate for i in range(first,last) for coordinate in (sx(times[i]),sy(positions[i]))]
            canvas.create_line(*points,fill=color,width=2.5,tags="trajectory")
        origin=sx(times[255]); canvas.create_line(origin,top,origin,bottom,fill="#8c9caf",dash=(4,4))
        canvas.create_text((left+right)/2,height-15,text="Time (nondimensional)",fill=MUTED)
        canvas.create_text(16,(top+bottom)/2,text="Position",angle=90,fill=MUTED)
        for i in (0,255,511): canvas.create_text(sx(times[i]),bottom+14,text=f"{times[i]:.2f}",fill=MUTED)
        meta=example["metadata"]
        self.example_caption.set(f"{meta['case_id']} · {meta['split']} partition · Blue: 256 observations · Orange: 256 future targets")
        self.status.set("Showing one qualified example. CSV export contains the same 512 sample values.")

    def save_preview(self):
        amplitude,solver=self.selected()
        self.start_work(lambda:backend.export_preview(amplitude,solver),
            lambda path:(setattr(self,"last_output",path.parent),self.status.set(f"Example saved: {path}"),
                messagebox.showinfo("CSV example saved",f"Saved one 512-row example:\n{path}\n\nThis is a preview, not the complete training set.",parent=self.root)))

    def check_environment(self):
        self.start_work(backend.environment,lambda result:self.setup_text.set(
            f"Python: {result['python']}\nNumPy {result['numpy']} · h5py {result['h5py']}\n"
            f"Julia: {result['julia'] or 'Not found — needed only for generation'}\nPackage cache: {result['depot']}\n{result['generation_note']}"))

    def choose_release(self):
        path=filedialog.askdirectory(parent=self.root,title="Choose accepted results (contains ACCEPTED.json)",initialdir=backend.OUTPUTS)
        if path: self.select_release(path)

    def select_release(self,path):
        self.start_work(lambda:backend.check_selectable_release(path,self.progress),self.release_selected)

    def release_selected(self,result):
        backend.RELEASE=result["release"]
        self.badge.set(f"Ready — selected dataset verified: {backend.RELEASE}")
        self.amplitude.set(f"Task 1 — A=0.2 ({result['task_windows']['0.2']} examples)")
        for widget in self.use.winfo_children():
            for child in widget.winfo_children():
                for combo in child.winfo_children():
                    if isinstance(combo,ttk.Combobox) and str(combo.cget("textvariable"))==str(self.amplitude):
                        combo.configure(values=[f"Task 1 — A=0.2 ({result['task_windows']['0.2']} examples)",f"Task 2 — A=0.3 ({result['task_windows']['0.3']} examples)"])
        self.canvas.delete("all")
        self.status.set(f"Active dataset: {backend.RELEASE}. New exports will record this source.")
        self.tabs.select(self.pages[1])

    def start_generation(self):
        if self.process and self.process.poll() is None: return
        if not messagebox.askyesno("Generate another pilot?","Existing accepted data are already ready to use.\n\nThis starts a slower numerical run with the same validated settings. It writes a separate output folder and does not train a neural network.\n\nStart now?",parent=self.root): return
        self.start_work(backend.launch_solver,self.generation_started)

    def generation_started(self,result):
        self.run_directory,self.process=result
        self.generate_button.state(["disabled"])
        self.stop_button.state(["!disabled"])
        self.run_label.set(f"Running in {self.run_directory}")
        self.status.set("New solver run started. Existing accepted data remain available.")
        self.root.after(1000,self.poll_solver)

    def poll_solver(self):
        if self.process is None: return
        log_path=self.run_directory/"progress.log"
        if log_path.exists():
            with log_path.open("r",encoding="utf-8",errors="replace") as stream:
                stream.seek(max(0,log_path.stat().st_size-12000)); content=stream.read()
            self.log.configure(state="normal"); self.log.delete("1.0","end"); self.log.insert("end",content); self.log.see("end"); self.log.configure(state="disabled")
        status,child=backend.solver_status(self.run_directory,self.process)
        if status=="RUNNING": self.root.after(2000,self.poll_solver); return
        self.generate_button.state(["!disabled"])
        self.stop_button.state(["disabled"])
        self.run_label.set(f"{status}: {child or self.run_directory}")
        self.status.set("New numerical run accepted." if status=="ACCEPTED" else "Run incomplete. Keep its diagnostics; use the original accepted pilot.")
        messagebox.showinfo("Run finished",f"Status: {status}\n\nResults: {child or self.run_directory}\n\nThe original pilot is still the default in “Use the data”. A new accepted run is not switched in silently.",parent=self.root)

    def stop_generation(self):
        if not self.process or self.process.poll() is not None: return
        if not messagebox.askyesno("Stop this numerical run?","This stops this run and its Julia workers. Partial files are kept as diagnostics and are not certified. Your existing accepted data and exports are unaffected.\n\nStop this run?",parent=self.root): return
        try:
            backend.stop_solver(self.run_directory,self.process)
            self.status.set("Stop requested. Partial files are retained in the solver run folder.")
        except Exception as error: messagebox.showerror("Could not stop the run",str(error),parent=self.root)

    def close(self):
        if self.busy:
            messagebox.showinfo("Please let the file operation finish","A check or export is in progress. Wait for it to finish before closing.",parent=self.root); return
        if self.process and self.process.poll() is None and not messagebox.askyesno("Close the window?","The Julia run will continue in the background. Its files and progress.log stay in outputs/solver-runs. Reopening this app does not reattach the live monitor.\n\nClose the window?",parent=self.root): return
        self.root.destroy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Verify all original data files without opening a window")
    parser.add_argument("--export",choices=("0.2","0.3"),help="Export all three partitions without opening a window")
    parser.add_argument("--solver",choices=("dp8","irkgl16"),default="dp8")
    args=parser.parse_args()
    if args.check: print(json.dumps(backend.verify_release(full=True),indent=2)); return
    if args.export: print(backend.export_training(args.export,args.solver)); return
    root=tk.Tk(); App(root); root.mainloop()


if __name__=="__main__":
    try: main()
    except Exception:
        backend.OUTPUTS.mkdir(parents=True,exist_ok=True)
        path=backend.OUTPUTS/"startup-error.log"
        path.write_text(traceback.format_exc(),encoding="utf-8")
        try: messagebox.showerror("Duffing Solver could not start",f"Details were saved to:\n{path}\n\nOpen READ ME FIRST.html for setup and troubleshooting.")
        finally: raise
