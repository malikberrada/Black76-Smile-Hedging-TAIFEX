"""Compare a completed reserved or seven-window run to the published results."""
import argparse
import json
import math
from pathlib import Path


REFERENCE = Path(__file__).resolve().parents[1] / "reference"
TOLERANCE_POINTS = 1e-4


def verify(summary, sample):
    filename = {"reserved": "reserved_rtx3090.json", "all": "all_months_summary.json"}[sample]
    expected = json.loads((REFERENCE / filename).read_bytes())

    def equal(label, actual, target):
        if actual != target:
            raise ValueError(f"{label}: observed {actual!r}, expected {target!r}")

    def rmse(label, actual, target):
        if not math.isclose(actual, target, rel_tol=0.0, abs_tol=TOLERANCE_POINTS):
            raise ValueError(f"{label}: observed {actual}, expected {target} (index points)")

    equal("windows", summary["windows"], expected["windows"])
    equal("counts", summary["counts"], expected["counts"])
    equal("flat_rate", summary["flat_rate"], expected["flat_rate"])
    equal("native self-test", summary["native_checks"]["selftest"], "passed")
    if summary["backend_used"] == "cuda":
        equal("native CUDA parity check", summary["native_checks"]["cuda_parity"], True)

    hedge = summary["hedging"]
    ref_hedge = expected["hedging"]
    for field in ("policy_version", "training_cutoff", "asof_positions", "by_sample",
                  "periods_evaluated", "periods_won_vs_black"):
        equal(f"hedging.{field}", hedge[field], ref_hedge[field])

    for measure in ("pricing", "hedging"):
        observed, reference = summary[measure], expected[measure]
        equal(f"{measure} dates", set(observed["by_period"]), set(reference["by_period"]))
        for period in ("all", *reference["by_period"]):
            actual = observed["all"] if period == "all" else observed["by_period"][period]
            target = reference["all"] if period == "all" else reference["by_period"][period]
            equal(f"{measure}.{period}.n", actual["n"], target["n"])
            if measure == "pricing":
                for model in ("black", "no_jump", "model"):
                    rmse(f"pricing.{period}.{model}", actual[model]["rmse"], target[model]["rmse"])
            else:
                for model in ("black", "optimized_v2", "optimized"):
                    rmse(f"hedging.{period}.{model}", actual["rmse"][model], target["rmse"][model])
    return {"sample": sample, "backend": summary["backend_used"], "pricing_quotes": summary["pricing"]["all"]["n"],
            "hedges": hedge["all"]["n"], "periods_won": hedge["periods_won_vs_black"],
            "periods_scored": hedge["periods_evaluated"], "absolute_tolerance_points": TOLERANCE_POINTS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Directory containing summary.json")
    parser.add_argument("--sample", choices=("reserved", "all"), default="reserved")
    args = parser.parse_args()
    print(json.dumps(verify(json.loads((args.run / "summary.json").read_bytes()), args.sample), indent=2))
