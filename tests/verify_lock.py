"""Verify the archived policy against its pre-evaluation SHA-256 manifest."""
from pathlib import Path
import hashlib,json

def verify(root=None):
    root=Path(__file__).resolve().parents[1] if root is None else root
    manifest=root/"reference"/"hedge_freeze_v3.json"
    lock=json.loads(manifest.read_bytes())
    for rel,want in lock["sha256"].items():
        if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=want:
            raise ValueError(f"Empreinte différente après fixation de la règle : {rel}")
    return {"verified":True,"files":len(lock["sha256"]),
            "freeze_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "reserved":lock["reserved_windows"]}

if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
