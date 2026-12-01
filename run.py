"""Launch the native engine and reproduce the TAIFEX experiment."""
import argparse
import csv
from contextlib import contextmanager
from datetime import datetime
import errno
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from scripts import market, evaluate, audit, snapshot, hedge, adaptive_hedge
from scripts.progress import Monitor, atomic_json

ROOT=Path(__file__).resolve().parent
def exe_name(n):
    return n+".exe" if os.name=="nt" else n

def locate(name, candidates=()):
    found=shutil.which(name)
    return found or next((str(p) for p in candidates if p and p.is_file()),None)

def cmake_tool():
    where=locate("cmake")
    if not where:
        spec=importlib.util.find_spec("cmake")
        if spec and spec.submodule_search_locations:
            candidate=Path(next(iter(spec.submodule_search_locations)))/"data"/"bin"/exe_name("cmake")
            if candidate.is_file(): where=str(candidate)
    if where or os.name!="nt": return where
    vswhere=Path(os.environ.get("ProgramFiles(x86)","C:/Program Files (x86)"))/"Microsoft Visual Studio/Installer/vswhere.exe"
    if vswhere.is_file():
        p=subprocess.run([str(vswhere),"-latest","-products","*","-find","Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe"],
                         capture_output=True,text=True)
        return next((s.strip() for s in p.stdout.splitlines() if Path(s.strip()).is_file()),None)
    return None

def native(args,ui,stage,build=False):
    # Separate pipes keep JSON stdout clean while stderr drives the progress bar.
    env={**os.environ,"BB76_EVENTS":"1"}
    cmd=list(map(str,args))
    proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding="utf-8",errors="replace",env=env)
    signals=queue.Queue()
    def read(pipe,kind):
        try:
            for line in pipe: signals.put((kind,line.rstrip("\r\n")))
        finally: pipe.close(); signals.put((kind,None))
    readers=[threading.Thread(target=read,args=(p,k),daemon=True) for p,k in [(proc.stdout,"out"),(proc.stderr,"err")]]
    for th in readers: th.start()
    output=[];diagnostics=[];closed=0;build_pct=0
    try:
        while closed<2:
            kind,line=signals.get()
            if line is None: closed+=1;continue
            if line.startswith("@@\t"):
                _,name,d,n,u,detail=line.split("\t",5)
                ui.update(name,int(d),int(n),u,detail);continue
            if not line.strip(): continue
            diagnostics.append(line)
            if len(diagnostics)>40: diagnostics.pop(0)
            if kind=="out": output.append(line)
            if build:
                matched=re.search(r"\[\s*(\d+)%\]",line)
                if matched: build_pct=int(matched.group(1))
                ui.update(stage,build_pct,100 if build_pct else 0,"%",line[-180:])
            elif kind=="err":
                ui.update(stage,0,0,"",line[-180:],line.startswith("Backend"))
        rc=proc.wait()
    except BaseException:
        proc.terminate();proc.wait();raise
    finally:
        for th in readers: th.join()
    if rc: raise RuntimeError(f"Échec du processus ({rc})\n"+"\n".join(diagnostics[-18:]))
    return "\n".join(output)

@contextmanager
def build_lock(folder,ui):
    # File locks are released by the OS when a compilation process terminates.
    handle=(folder/".build.lock").open("a+b")
    if os.name=="nt":
        import msvcrt
        if handle.seek(0,2)==0: handle.write(b"0");handle.flush()
        def lock():
            handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        def unlock():
            handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
    else:
        import fcntl
        def lock(): fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        def unlock(): fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
    try:
        while True:
            try: lock();break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN,errno.EACCES,errno.EDEADLK): raise
                ui.update("Attente de compilation",0,0,"",folder.name)
                time.sleep(.5)
        try: yield
        finally: unlock()
    finally: handle.close()

def build_engine(a,ui):
    nvcc=None
    if a.backend!="cpu":
        if a.nvcc:
            nvcc=str(Path(a.nvcc).resolve())
            if not Path(nvcc).is_file(): raise FileNotFoundError("nvcc introuvable : "+nvcc)
        else:
            locations=[Path(os.environ[k])/"bin"/exe_name("nvcc") for k in ("CUDA_PATH","CUDA_HOME") if os.environ.get(k)]
            locations.append(Path("/usr/local/cuda/bin/nvcc"))
            nvcc=locate(exe_name("nvcc"),locations)
        if a.backend=="cuda" and not nvcc:
            raise RuntimeError("nvcc introuvable pour --backend cuda. Installer le CUDA Toolkit ou spécifier --nvcc CHEMIN.")
    if not 50<=a.arch<=150: raise ValueError("--arch attend par exemple 86 pour la RTX 3090.")
    tag=hashlib.sha256(str(nvcc).encode()).hexdigest()[:8] if nvcc else ""
    folder=ROOT/"build"/(f"cuda-{a.arch}-{tag}" if nvcc else "cpu")
    folder.mkdir(parents=True,exist_ok=True)
    with build_lock(folder,ui):
        return compile_engine(a,ui,nvcc,folder)

def compile_engine(a,ui,nvcc,folder):
    cmake=cmake_tool()
    if not cmake:
        cxx=locate("g++")
        if not cxx or nvcc or os.name=="nt":
            raise RuntimeError("CMake 3.22+ est nécessaire pour cette configuration. Ajouter cmake au PATH.")
        exe=folder/"better76-direct"
        src=ROOT/"src"
        if not exe.exists() or any(p.stat().st_mtime>exe.stat().st_mtime for p in src.iterdir()):
            ui.update("Compilation C++",0,0,"","g++ -O3 -fopenmp",True)
            native([cxx,"-std=c++17","-O3","-fopenmp",src/"main.cpp",src/"american.cpp",src/"fit.cpp","-o",exe],ui,"Compilation C++",True)
        return exe
    flags=[cmake,"-S",ROOT,"-B",folder,"-DCMAKE_BUILD_TYPE=Release","-DBB_ENABLE_CUDA="+("ON" if nvcc else "OFF")]
    if nvcc:
        flags+=["-DCMAKE_CUDA_COMPILER="+str(nvcc),"-DCMAKE_CUDA_ARCHITECTURES="+str(a.arch)]
        if os.name=="nt" and ("Visual Studio" in os.environ.get("CMAKE_GENERATOR","Visual Studio")):
            flags+=["-T","cuda="+str(Path(nvcc).resolve().parent.parent)]
    ui.update("Configuration CMake",0,0,"",str(folder.name),True)
    native(flags,ui,"Configuration CMake",True)
    ui.update("Compilation native",0,0,"",f"CUDA sm_{a.arch}" if nvcc else "C++ OpenMP",True)
    native([cmake,"--build",folder,"--config","Release","--parallel",str(min(8,os.cpu_count() or 1))],ui,"Compilation native",True)
    names=[folder/"Release"/exe_name("better76"),folder/exe_name("better76")]
    return next(p for p in names if p.is_file())

def sample_configs(a):
    if a.command=="train-hedge":
        if a.hedge_version==2:
            return [("hedge_training",hedge.month_windows(hedge.TRAIN_MONTHS))]
        return [("hedge_training_v3",hedge.month_windows(adaptive_hedge.TRAIN_MONTHS))]
    samples={"reference":("",market.WINDOWS),
             "confirmation":("hedge_confirmation",hedge.month_windows(hedge.CONTROL_MONTHS)),
             "reserved":("hedge_reserved",hedge.month_windows(adaptive_hedge.RESERVED_MONTHS))}
    return list(samples.values()) if a.sample=="all" else [samples[a.sample]]

def windows_of(a):
    windows=[tuple(s.split(":")) for s in a.window] if a.window else [w for _,part in sample_configs(a) for w in part]
    windows=sorted(windows)
    for i,p in enumerate(windows):
        if len(p)!=2 or market.dated(p[0])>market.dated(p[1]):
            raise ValueError("--window AAAA-MM-JJ:AAAA-MM-JJ")
        if i and p[0]<=windows[i-1][1]: raise ValueError("Les périodes se chevauchent.")
    return windows

def stats_text(r):
    p=r["pricing"]["all"];h=r["hedging"]["all"]
    lines=[f"{p['n']} observations TXO hors calibration. RMSE Black 76 = {p['black']['rmse']:.4f} | modèle = {p['model']['rmse']:.4f} points."]
    if h["n"]:
        lines.append(f"{h['n']} couvertures TX. RMSE Black = {h['rmse']['black']:.4f} | V2 = {h['rmse']['optimized_v2']:.4f} | optimisée = {h['rmse']['optimized']:.4f} points.")
        for period, stats in r["hedging"]["by_period"].items():
            if stats["n"]:
                m=stats["rmse"]
                lines.append(f"{period} | n={stats['n']} | Black {m['black']:.4f} | V2 {m['optimized_v2']:.4f} | optimisée {m['optimized']:.4f}")
        lines.append(f"Périodes avec RMSE inférieure à Black 76 : {r['hedging']['periods_won_vs_black']}/{r['hedging']['periods_evaluated']}.")
    if "reserved_v3" in r["hedging"]["by_sample"]:
        s=r["hedging"]["by_sample"]["reserved_v3"]
        lines.append(f"Nouveaux mois réservés : {s['won_vs_black']}/{s['evaluated']} face à Black, {s['observations']} positions.")
    return "\n".join(lines)

def bench(a,exe,ui,run):
    if not a.panel or not Path(a.panel).is_file(): raise ValueError("--panel : indiquer un panel.tsv issu de run.")
    durations={"cpu":[],"cuda":[]};rows={};hedge_rows={}
    native([exe,"selftest","--backend","cuda"],ui,"Parité CPU et CUDA")
    for k,b in enumerate(("cpu","cuda")):
        dest=run/(b+".csv");factors=run/(b+"_hedge_factors.csv");ui.part(3+k,4,"Benchmark "+b)
        for i in range(a.repeats+1):
            start=time.perf_counter()
            native([exe,"fit","--backend",b,"--threads",a.threads,"--input",a.panel,"--output",dest,
                    "--hedge-output",factors],ui,"Benchmark "+b)
            if i: durations[b].append(time.perf_counter()-start)
        with dest.open(newline="") as f:
            rows[b]={(r["day"],r["expiry"],r["strike"],r["side"]):float(r["model"]) for r in csv.DictReader(f)}
        with factors.open(newline="") as f:
            hedge_rows[b]={(r["day"],r["expiry"],r["strike"],r["side"]):float(r["session_delta"]) for r in csv.DictReader(f)}
    if any(v.keys()!=rows["cpu"].keys() for v in hedge_rows.values()) or rows["cpu"].keys()!=rows["cuda"].keys(): raise RuntimeError("Contrats différents entre CPU et CUDA.")
    diffs=[abs(v-rows["cuda"][idx]) for idx,v in rows["cpu"].items()]
    differences=[abs(v-hedge_rows["cuda"][idx]) for idx,v in hedge_rows["cpu"].items()]
    med={b:statistics.median(x) for b,x in durations.items()}
    result={"seconds_including_process_io":durations,"median_seconds":med,"cpu_over_cuda":med["cpu"]/med["cuda"],
            "same_contracts":len(diffs),"max_abs_price_difference":max(diffs),
            "max_abs_session_delta_difference":max(differences),
            "rms_session_delta_difference":math.sqrt(statistics.mean(d*d for d in differences)),
            "rms_price_difference":math.sqrt(statistics.mean(d*d for d in diffs)),"warmup_runs_discarded":1}
    atomic_json(run/"benchmark.json",result)
    return json.dumps(result,indent=2)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",choices=["run","train-hedge","price","check","doctor","status","bench"])
    ap.add_argument("--backend",choices=["auto","cpu","cuda"],default="auto")
    ap.add_argument("--arch",type=int,default=86);ap.add_argument("--nvcc",help="Chemin de nvcc")
    ap.add_argument("--threads",type=int,default=0)
    ap.add_argument("--progress",choices=["auto","plain","quiet"],default="auto")
    ap.add_argument("--out",type=Path);ap.add_argument("--cache",type=Path,default=ROOT/"cache")
    ap.add_argument("--sample",choices=["reference","confirmation","reserved","all"],default="reference",help="Périodes initiales, anciens contrôles, nouveaux mois réservés ou tous les mois")
    ap.add_argument("--hedge-version",type=int,choices=[2,3],default=3,help="Version à estimer avec train-hedge ou à utiliser dans run")
    ap.add_argument("--hedge-profile",type=Path,help="Profil historique estimé avec train-hedge")
    ap.add_argument("--window",action="append",help="AAAA-MM-JJ:AAAA-MM-JJ, répétable")
    ap.add_argument("--rate",type=float,default=None)
    ap.add_argument("--source",choices=["auto","bundled","taifex"],default="auto",help="Cotations incluses ou téléchargement officiel")
    ap.add_argument("--watch",action="store_true",help="Suivre status jusqu’à la fin du calcul")
    ap.add_argument("--offline",action="store_true");ap.add_argument("--accept-revision",action="store_true")
    ap.add_argument("--panel",type=Path);ap.add_argument("--repeats",type=int,default=3)
    a,extra=ap.parse_known_args()
    if a.command=="price" and a.rate is not None: extra+=["--rate",str(a.rate)]
    if extra and a.command!="price": ap.error("Arguments inconnus : "+" ".join(extra))
    if a.command=="status":
        if not a.out: ap.error("status exige --out DOSSIER_DU_CALCUL")
        previous=None
        status_path=a.out/"status.json"
        if a.watch and not status_path.exists():
            print(f"En attente du lancement dans {a.out} (Ctrl+C pour quitter).",flush=True)
            while not status_path.exists(): time.sleep(.25)
        while True:
            state=json.loads(status_path.read_text(encoding="utf-8"))
            if not a.watch:
                print(json.dumps(state,ensure_ascii=False,indent=2));return
            if state!=previous:
                percent="" if state["percent"] is None else f" {state['percent']} %"
                eta="" if state["eta_stage_s"] is None else f" | ETA étape {state['eta_stage_s']:.0f} s"
                print(f"[{state['phase']}/{state['phases']}] {state['state']} | {state['stage']}{percent} | {state['detail']} | {state['elapsed_s']:.0f} s"+eta,flush=True)
                previous=state
            if state["state"]!="running": return
            time.sleep(1)
    if a.threads<0 or a.threads>256 or not 1<=a.repeats<=20: ap.error("Valeur invalide pour --threads ou --repeats.")
    if a.command=="bench" and a.backend=="cpu": ap.error("bench compare CPU et CUDA et exige une compilation CUDA.")
    if a.command=="bench": a.backend="cuda"
    run=None
    if a.command in ("run","train-hedge","bench") or a.out:
        run=(a.out or ROOT/"runs"/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+str(os.getpid()))).resolve()
        # Exclusive directory creation prevents concurrent runs overwriting output.
        if run.exists(): raise FileExistsError(f"Le dossier de sortie existe déjà : {run}. Choisir un nouveau --out ou l'omettre.")
        run.mkdir(parents=True);print("Dossier du calcul : "+str(run),file=sys.stderr,flush=True)
    ui=Monitor(run,a.progress)
    ok=False;message="";answer=""
    try:
        phases={"run":7,"train-hedge":7,"check":3,"doctor":2,"bench":4,"price":2}[a.command]
        ui.part(1,phases,"Préparation du moteur");exe=build_engine(a,ui)
        common=["--backend",a.backend,"--threads",a.threads]
        ui.part(2,phases,"Contrôle du moteur")
        if a.command=="doctor": answer=native([exe,"doctor",*common],ui,"Diagnostic")
        elif a.command=="price": answer=native([exe,"price",*common,*extra],ui,"Valorisation")
        elif a.command=="bench": answer=bench(a,exe,ui,run)
        else:
            check=native([exe,"selftest",*common],ui,"Autotests natifs")
            if a.command=="check":
                ui.part(3,phases,"Vérifications indépendantes")
                from tests.verify import verify
                report=verify(exe,a.backend,ui,native)
                if run: atomic_json(run/"checks.json",report)
                answer=json.dumps(report,indent=2,ensure_ascii=False)
            else:
                windows=windows_of(a);rate=.02 if a.rate is None else a.rate
                if not math.isfinite(rate) or abs(rate)>1: raise ValueError("--rate doit être exprimé en décimal, entre -1 et 1.")
                ui.part(3,phases,"Acquisition TAIFEX")
                samples=sample_configs(a)
                available=all(any(w in part for _,part in samples) for w in windows)
                bundled=a.source=="bundled" or (a.source=="auto" and available and not a.accept_revision)
                input_dir=a.cache.resolve()
                if bundled:
                    if not available: raise ValueError("Pour une période personnalisée, choisir --source taifex.")
                    tag="all" if len(samples)>1 else (samples[0][0] or "v1")
                    input_dir=input_dir/("bundled-"+tag)
                    members={}
                    for sample,part in samples:
                        if any(w in part for w in windows):
                            members.update(snapshot.unpack(ROOT/"data"/sample,input_dir,ui))
                    names=[n.replace(".html",".csv") for n in market.sources(windows)]
                    manifest={n:members[n] for n in names}
                else:
                    pinned={}
                    if not a.accept_revision:
                        for sample,part in samples:
                            if len(samples)==1 or any(w in part for w in windows):
                                name=sample+"_sources.json" if sample else "sources.json"
                                pinned.update(json.loads((ROOT/"reference"/name).read_text()))
                    manifest=market.download(input_dir,windows,ui,pinned,a.offline)
                atomic_json(run/"sources.json",manifest)
                ui.part(4,phases,"Préparation du panel")
                books,futures,days,counts=market.prepare(input_dir,manifest,run,rate,ui)
                ui.part(5,phases,"Calibration native")
                native([exe,"fit",*common,"--input",run/"panel.tsv","--output",run/"predictions.csv",
                        "--hedge-output",run/"hedge_factors.csv"],ui,"Calibration native")
                if a.command=="train-hedge":
                    ui.part(6,phases,"Estimation historique de la couverture")
                    by_day=evaluate.load_predictions(run/"predictions.csv")
                    hedge.attach_factors(by_day,run/"hedge_factors.csv")
                    estimator=adaptive_hedge if a.hedge_version==3 else hedge
                    profile=estimator.fit_profile(by_day,books,futures,days,windows,rate,ui)
                    ui.part(7,phases,"Enregistrement du profil")
                    atomic_json(run/"hedge_profile.json",profile)
                    n=sum(profile["training_observations"].values())
                    answer=f"{n} transitions, {profile['training_intervals']} dates, {len(profile['training_months'])} mois. Profil : {run/'hedge_profile.json'}"
                else:
                    ui.part(6,phases,"Positions et couverture hors calibration")
                    legacy_path=ROOT/"reference"/"hedge_profile_v2.json"
                    profile_path=a.hedge_profile or (ROOT/"reference"/"hedge_profile.json" if a.hedge_version==3 else legacy_path)
                    profile=hedge.read_profile(profile_path)
                    atomic_json(run/"hedge_profile.json",profile)
                    legacy=profile if profile["version"]==2 else hedge.read_profile(legacy_path)
                    result=evaluate.evaluate(run,books,futures,days,counts,windows,rate,ui,profile,legacy)
                    ui.part(7,phases,"Vérification et résultats")
                    result["quadrature_audit"]=audit.replay(run/"predictions.csv",rate,counts["test"],ui)
                    result["data_source"]="bundled" if bundled else "taifex"
                    result["source_hash_mode"]="verify_snapshot" if bundled else ("record_current" if a.accept_revision else "check_available_reference_hashes")
                    result["native_checks"]=json.loads(check)
                    result["backend_used"]="cuda" if result["native_checks"]["cuda_parity"] else "cpu"
                    atomic_json(run/"summary.json",result);answer=stats_text(result)
        ok=True;message=str(run) if run else "calcul terminé"
    except BaseException as exc:
        message=str(exc) or type(exc).__name__
        raise
    finally: ui.close(ok,message)
    if answer: print(answer,flush=True)

if __name__=="__main__":
    try: main()
    except (OSError,ValueError,RuntimeError) as ex: sys.exit(str(ex))
