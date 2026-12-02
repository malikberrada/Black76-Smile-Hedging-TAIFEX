"""Reproduce and independently audit the HKEX PHS V3 versus SVI benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZipFile

from run import ROOT
from scripts.hkex_two_sided_audit import execute


REPLAY = ROOT / "reference" / "hkex_two_sided" / "replay"
MANIFEST_SHA256 = "57c69765e8d171a8a7a659ba8ace5be899ae526edd790f1f279c4a63831a0586"
BASELINE_ERROR = b"ValueError: Historical baseline changed"


def read_manifest():
    manifest_bytes = (REPLAY / "manifest.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Archived calibration manifest failed its SHA-256 check")
    return json.loads(manifest_bytes)


def read_curve_archive(path, expected):
    # Read only the data member. A research archive may also contain Python code.
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            if archive.namelist().count("courbes.csv") != 1:
                raise ValueError("Expected exactly one courbes.csv in the local archive")
            with archive.open("courbes.csv") as stream:
                curves = stream.read(1024 * 1024 + 1)
    else:
        with path.open("rb") as stream:
            curves = stream.read(1024 * 1024 + 1)
    if len(curves) > 1024 * 1024 or hashlib.sha256(curves).hexdigest() != expected:
        raise ValueError("Archived curve coefficients failed their SHA-256 check")
    return curves


def check_sources(project, manifest):
    for name, expected in manifest["sources_du_projet"].items():
        data = (project / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Source differs from the frozen benchmark: {name}")


def stage_project(parent):
    if parent is not None:
        parent = parent.resolve()
        parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="v3-", dir=parent)).resolve()
    print(f"Native build and results: {work}", flush=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", work.name)
    for folder in ("scripts", "src", "tests", "research/hkex_native",
                   "reference/hkex_opening", "reference/hkex_phs", "reference/hkex_svi"):
        shutil.copytree(ROOT / folder, work / folder, ignore=ignore)
    for name in ("run.py", "CMakeLists.txt", "research/hkex_two_sided_protocol.md",
                 "reference/hkex_two_sided/selection.json",
                 "reference/hkex_two_sided/historical_reference.json"):
        dest = work / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    return work


def native_refit(work, cache):
    study = [sys.executable, "-m", "scripts.hkex_two_sided"]
    options = ["--backend", "cpu", "--offline", "--cache", str(cache), "--progress", "auto"]
    selection = work / "runs/hkex_two_sided/train/selection.json"
    subprocess.run([*study, "train", *options], cwd=work, check=True)
    evaluation = subprocess.run([*study, "evaluate", *options, "--settings", str(selection)],
                                cwd=work, stderr=subprocess.PIPE)
    if evaluation.returncode:
        lines = evaluation.stderr.rstrip().splitlines()
        # The frozen evaluator writes all four windows before its historical RMSE check.
        # Independently verify each price and report the measured drift in the native audit.
        if evaluation.returncode == 1 and lines[-1:] == [BASELINE_ERROR]:
            print("The native refit exceeded the historical RMSE tolerance. "
                  "Auditing the native prices and measuring the difference.", flush=True)
        else:
            sys.stderr.buffer.write(evaluation.stderr)
            evaluation.check_returncode()
    elif evaluation.stderr:
        sys.stderr.buffer.write(evaluation.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache/hkex-phs",
                        help="Directory of hash-verified HKEX reports (read offline)")
    parser.add_argument("--archive", type=Path, help="Optional local Reprise_V3_SVI_HKEX.zip or coefficient CSV")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--work-root", type=Path, help="Parent for a fresh native build; use a short path on Windows")
    modes.add_argument("--reference-only", action="store_true", help="Reprice archived curves without a compiler")
    modes.add_argument("--audit-run", type=Path, help="Audit an existing study root with a native train and evaluation")
    args = parser.parse_args()
    if args.reference_only and args.archive is None:
        parser.error("--reference-only requires --archive with your local curve file or ZIP")
    cache = args.cache.resolve(strict=True)
    manifest = read_manifest()
    curves = read_curve_archive(args.archive, manifest["courbes_sha256"]) if args.archive else None
    check_sources(ROOT, manifest)
    if args.reference_only:
        work = ROOT
    elif args.audit_run:
        work = args.audit_run.resolve(strict=True)
        check_sources(work, manifest)
    else:
        work = stage_project(args.work_root)
        check_sources(work, manifest)
        native_refit(work, cache)
    return execute(work, cache, manifest, curves, args.reference_only)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as exc:
        print(f"Benchmark stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
