"""Download the exact TAIFEX source files for a published experiment."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from run import ROOT, sample_configs
from scripts import market, snapshot
from scripts.progress import Monitor


SAMPLES = ("reserved", "reference", "confirmation", "all", "training-v3", "training-v2", "everything")


def source_plan(sample):
    """Obtain dates from the frozen runner and verify complete coverage by the pins."""
    if sample == "everything":
        selections = ("all", "training-v3", "training-v2")
    else:
        selections = (sample,)

    periods = {}
    pins = {}
    for selection in selections:
        training = selection.startswith("training-")
        args = SimpleNamespace(command="train-hedge" if training else "run",
                               sample=selection, hedge_version=2 if selection == "training-v2" else 3)
        for label, windows in sample_configs(args):
            file = f"{label}_sources.json" if label else "sources.json"
            pinned = json.loads((ROOT / "reference" / file).read_bytes())
            study = json.loads((ROOT / "data" / label / "snapshot.json").read_bytes())["members"]
            projected = {entry["source_file"]: entry for entry in study.values()}
            urls = market.sources(windows)
            if urls != {name: entry["url"] for name, entry in pinned.items()}:
                raise ValueError(f"The dates or source URLs differ from {file}.")
            if set(projected) != set(pinned):
                raise ValueError(f"The snapshot covers different files from {file}.")
            for name, entry in pinned.items():
                member = projected[name]
                if (entry["sha256"], entry["url"]) != (member["source_sha256"], member["url"]):
                    raise ValueError(f"Different raw source identified by the snapshot: {name}")
                pin = {**entry, "study_csv_sha256": member["sha256"]}
                if name in pins and any(pin[k] != pins[name][k] for k in ("sha256", "url", "study_csv_sha256")):
                    raise ValueError(f"Conflicting source pins for {name}.")
                pins[name] = pin
            periods.update(dict.fromkeys(windows))
    return list(periods), pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=SAMPLES, default="reserved")
    parser.add_argument("--cache", type=Path, default=ROOT / "cache", help="Raw CSV and calendar cache")
    parser.add_argument("--list", action="store_true", help="Print filenames, raw and study CSV hashes, and URLs as TSV")
    parser.add_argument("--offline", action="store_true", help="Verify an existing raw cache without network access")
    parser.add_argument("--progress", choices=("auto", "plain", "quiet"), default="auto")
    args = parser.parse_args()
    windows, pins = source_plan(args.sample)
    if args.list:
        print("file\thash_scope\tsha256\tstudy_csv_sha256\turl")
        for name, pin in pins.items():
            print(name, pin["hash_scope"], pin["sha256"], pin["study_csv_sha256"], pin["url"], sep="\t")
        return

    cache = args.cache.resolve()
    ui = Monitor(None, args.progress)
    try:
        ui.part(1, 2, "Vérification des sources TAIFEX")
        actual = market.download(cache, windows, ui, pinned=pins, offline=args.offline)
        if actual.keys() != pins.keys():
            raise ValueError("The downloaded file set differs from the published manifest.")
        ui.part(2, 2, "Vérification des CSV de l’étude")
        for index, (name, pin) in enumerate(pins.items(), 1):
            if snapshot.digest(snapshot.project(cache / name)) != pin["study_csv_sha256"]:
                raise ValueError(f"The regular-session or expiry data differs for {name}.")
            ui.update("Vérification des CSV de l’étude", index, len(pins), "fichiers", name)
    except BaseException as exc:
        ui.close(False, str(exc))
        raise
    ui.close(True, str(cache))
    print(f"{args.sample}: verified {len(actual)} TAIFEX sources in {cache}")


if __name__ == "__main__":
    main()
