"""Console bars, persistent status and a heartbeat during blocking operations."""
from datetime import datetime, timezone
import json
import os
import sys
import threading
import time

def human(s):
    s=max(0,int(s))
    return f"{s//3600:d}:{s//60%60:02d}:{s%60:02d}" if s>=3600 else f"{s//60:02d}:{s%60:02d}"

def atomic_json(path,value):
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for attempt in range(6):
        try:
            os.replace(tmp,path)
            return
        except PermissionError:
            if os.name!="nt" or attempt==5: raise
            time.sleep(.02*(attempt+1))

class Monitor:
    def __init__(self,run,mode):
        self.run=run; self.mode=mode
        self.tty=mode=="auto" and sys.stderr.isatty()
        self.lock=threading.RLock()
        self.started=self.changed=time.monotonic()
        self.last=0.;self.phase=0;self.phases=1
        self.stage="Démarrage";self.done=0;self.total=0;self.unit="";self.detail=""
        self.state="running";self.last_len=0
        self.file=(run/"progress.log").open("w",encoding="utf-8",buffering=1) if run else None
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.heartbeat,daemon=True);self.thread.start()
    def heartbeat(self):
        while not self.stop.wait(1):
            with self.lock:
                if self.state=="running" and time.monotonic()-self.last>=(1. if self.tty else 5.):
                    self.draw()
    def part(self,n,total,stage):
        with self.lock:
            self.phase,self.phases=n,total
            self.update(stage,0,0,"","",True)
    def update(self,stage,done,total,unit,detail="",force=False):
        with self.lock:
            new=self.stage!=stage
            if new: self.changed=time.monotonic()
            self.stage,self.done,self.total,self.unit,self.detail=stage,done,total,unit,detail
            if force or new or (total and done==total) or time.monotonic()-self.last>=(.25 if self.tty else 3.):
                self.draw()
    def draw(self):
        clock=time.monotonic();self.last=clock;elapsed=clock-self.changed
        frac=min(1.,self.done/self.total) if self.total else None
        eta=elapsed*(self.total-self.done)/self.done if self.total and self.done else None
        data=dict(state=self.state,phase=self.phase,phases=self.phases,stage=self.stage,done=self.done,total=self.total or None,
                  unit=self.unit,percent=round(frac*100,2) if frac is not None else None,detail=self.detail,
                  elapsed_s=round(clock-self.started,2),stage_elapsed_s=round(elapsed,2),
                  eta_stage_s=round(eta,2) if eta is not None else None,
                  updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),pid=os.getpid())
        if self.run: atomic_json(self.run/"status.json",data)
        if frac is not None:
            n=int(frac*16)
            bar="["+"#"*n+"-"*(16-n)+f"] {frac:5.1%} {self.done}/{self.total} {self.unit}"
        else: bar="en cours" if self.state=="running" else self.state
        msg=f"[{self.phase}/{self.phases}] {self.stage} | {bar} | {self.detail} | écoulé {human(clock-self.started)}"
        if eta is not None: msg+=f" | ETA étape {human(eta)}"
        if self.file: self.file.write(data["updated_utc"]+" "+msg+"\n")
        if self.mode!="quiet":
            if self.tty:
                print("\r"+msg+" "*max(0,self.last_len-len(msg)),end="",file=sys.stderr,flush=True)
                self.last_len=len(msg)
            else: print(msg,file=sys.stderr,flush=True)
    def close(self,ok,detail):
        self.stop.set();self.thread.join()
        with self.lock:
            self.state="completed" if ok else "failed"
            if ok: self.stage="Terminé";self.done=self.total=1;self.unit="";self.detail=detail
            else: self.detail=detail
            self.draw()
            if self.tty: print(file=sys.stderr)
            if self.file: self.file.close()
