"""Compact, deterministic projection of TAIFEX daily public market data."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile
from . import market

def digest(data):
    return hashlib.sha256(data).hexdigest()

def project(path):
    stream=io.StringIO(newline="")
    writer=csv.writer(stream,lineterminator="\n")
    if path.suffix==".html":
        writer.writerow(["series","expiry"])
        writer.writerows(sorted(market.parse_calendar(path.read_text(encoding="utf-8",errors="replace")).items()))
    else:
        keys=("date","contract","contract month(week)","strike price","call/put","best bid","best ask","trading session","contract date")
        writer.writerow(keys)
        for r in market.rows(path):
            if r["trading session"].lower()=="regular" and r["contract"] in ("TX","TXO"):
                writer.writerow([r.get(k,"") for k in keys])
    return stream.getvalue().encode("utf-8")

def make(cache,manifest,dest):
    dest.mkdir(parents=True,exist_ok=True)
    members={};name="taifex_regular.zip"
    with zipfile.ZipFile(dest/name,"w") as archive:
        for source,value in manifest.items():
            filename=source.replace(".html",".csv")
            data=project(cache/source)
            info=zipfile.ZipInfo(filename,(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.create_system=3;info.external_attr=0o644<<16
            archive.writestr(info,data,compresslevel=9)
            members[filename]={"sha256":digest(data),"bytes":len(data),"source_file":source,
                               "source_sha256":value["sha256"],"url":value["url"]}
    meta={"file":name,"sha256":digest((dest/name).read_bytes()),"members":members}
    (dest/"snapshot.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")

def unpack(data_dir,cache,ui):
    meta=json.loads((data_dir/"snapshot.json").read_text(encoding="utf-8"))
    path=data_dir/meta["file"]
    if digest(path.read_bytes())!=meta["sha256"]: raise ValueError("Empreinte SHA-256 de l'échantillon incorrecte.")
    cache.mkdir(parents=True,exist_ok=True)
    members=meta["members"]
    with zipfile.ZipFile(path) as archive:
        for i,(name,ref) in enumerate(members.items()):
            if Path(name).name!=name: raise ValueError("Nom de fichier invalide dans le manifeste.")
            ui.update("Cotations incluses et SHA-256",i,len(members),"fichiers",name)
            dst=cache/name
            if dst.is_file() and digest(dst.read_bytes())==ref["sha256"]: continue
            raw=archive.read(name)
            if digest(raw)!=ref["sha256"]: raise ValueError("Empreinte incorrecte : "+name)
            tmp=dst.with_suffix(dst.suffix+f".{os.getpid()}.part")
            tmp.write_bytes(raw);os.replace(tmp,dst)
    ui.update("Cotations incluses et SHA-256",len(members),len(members),"fichiers","vérifiées",True)
    return members

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--cache",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    class Plain:
        def update(self,stage,done,total,unit,detail="",force=False):
            if force: print(f"{done}/{total} {unit} | {detail}",flush=True)
    pin=json.loads((Path(__file__).resolve().parents[1]/"reference"/"sources.json").read_text())
    source=market.download(a.cache,market.WINDOWS,Plain(),pin,offline=True)
    make(a.cache,source,a.out)
