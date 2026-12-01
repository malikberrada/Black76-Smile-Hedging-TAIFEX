"""Load the checksum-pinned direction panels and join a preceding warm-up period."""
import hashlib
import json
from zipfile import ZipFile

from scripts import tx_direction as original, tx_direction_data as data


BUNDLE = data.ROOT / "data" / "tx_direction"
FILES = ("features.csv", "outcomes.csv", "market_signals.csv")
BUNDLES = ("independent", "confirmation", "early", "recent")
ORDER = ("independent", "followup", "confirmation", "early", "recent")


def checksum(raw):
    return hashlib.sha256(raw).hexdigest()


def unpack(era, target, *, splits=("train", "test"), files=FILES):
    meta = json.loads((BUNDLE / "optimized_snapshot.json").read_bytes())[era]
    path = BUNDLE / meta["archive"]
    if checksum(path.read_bytes()) != meta["sha256"]:
        raise ValueError(f"Changed input archive for {era}")
    expected = {f"{split}/{name}" for split in ("train", "test") for name in FILES}
    with ZipFile(path) as archive:
        if set(meta["members"]) != expected or sorted(archive.namelist()) != sorted(expected):
            raise ValueError(f"Unexpected input files in {era}")
        requested = {f"{split}/{name}" for split in splits for name in files}
        if not requested or not requested.issubset(expected):
            raise ValueError(f"Unknown TX panel members: {sorted(requested - expected)}")
        for member in sorted(requested):
            raw = archive.read(member)
            if checksum(raw) != meta["members"][member]:
                raise ValueError(f"Changed input {era}/{member}")
            out = target / member
            out.parent.mkdir(exist_ok=True)
            out.write_bytes(raw)


def join_followup_inputs(warmup_folder, later_folder, forward, warmup_start="2011-10-01", first="2012-01-01"):
    for name in FILES:
        warmup = original.records(warmup_folder / name)
        later = original.records(later_folder / name)
        rows = [r for r in warmup if warmup_start <= r["date"] < first] + later
        dates = [r["date"] for r in rows]
        if dates != sorted(set(dates)):
            raise ValueError(f"Unexpected overlap or ordering in {name}")
        data.dump_csv(forward / name, list(rows[0]), rows)


def prepare_periods(root, requested=ORDER, load_era=unpack):
    required = set(requested)
    if "followup" in required:
        required.update(("independent", "confirmation"))
    sets = {}
    for era in BUNDLES:
        if era in required:
            source = root / era
            source.mkdir()
            load_era(era, source)
            sets[era] = (source / "train", source / "test")
    if "followup" in required:
        later = root / "followup"
        later.mkdir()
        join_followup_inputs(sets["independent"][1], sets["confirmation"][0], later)
        sets["followup"] = (sets["independent"][1], later)
    return sets
