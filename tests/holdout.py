"""A perturbation of all reserved books must leave forwards and training rows unchanged."""
import csv
import datetime
from pathlib import Path
import tempfile
from scripts import market

def check_holdout(ui):
    day=datetime.date(2026,11,10);expiry=datetime.date(2026,11,18)
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);raw=root/"options_2026-11-10_2026-11-10.csv"
        def panel(perturb):
            with raw.open("w",newline="",encoding="utf-8") as fp:
                writer=csv.writer(fp);writer.writerow(["date","contract","contract month(week)","strike price","call/put",
                                                        "best bid","best ask","trading session","contract date"])
                for k in range(9400,10601,25):
                    for side in ("Call","Put"):
                        mid=125+max(0,(10000-k)*(1 if side=="Call" else -1))
                        if perturb and market.is_test(expiry,k): mid*=1.8 if side=="Call" else .8
                        writer.writerow([day,"TXO","202611",k,side,mid-1,mid+1,"Regular","20261118"])
            market.prepare(root,{raw.name:{}},root,0.,ui)
            with (root/"panel.tsv").open(newline="") as fh: return list(csv.DictReader(fh,delimiter="\t"))
        a,b=panel(False),panel(True)
        train=lambda rows:[r for r in rows if r["split"]=="0"]
        test=lambda rows:[r for r in rows if r["split"]=="1"]
        if not train(a) or not test(a) or train(a)!=train(b) or test(a)==test(b):
            raise ValueError("Échec du test de séparation des strikes.")
        if any(float(r["forward"])!=10000. for r in a+b):
            raise ValueError("Le forward de parité dépend des prix de test.")
        return {"training_rows":len(train(a)),"heldout_rows_perturbed":len(test(a)),"training_and_forward_unchanged":True}
