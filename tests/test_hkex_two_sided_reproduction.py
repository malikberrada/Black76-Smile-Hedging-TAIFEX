"""Regression checks for report repair, portable replay and native baseline handling."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from run import ROOT
from scripts import hkex_cache_repair as repair
from scripts import reproduce_hkex_two_sided as runner


class ReproductionTests(unittest.TestCase):
    def test_repair_accepts_only_the_pinned_bytes(self):
        name = "phso251231.htm"
        payload = b"\r\nSYNTHETIC REPORT 123\r\n"
        original = repair.HEADERS["phso"] + payload + repair.FOOTER
        pin = hashlib.sha256(original).hexdigest()
        mirror = b"<html><pre>" + payload.replace(b"\r\n", b"\n") + b"</pre></html>"
        restored, _ = repair.exact_copy(mirror, name, pin)
        self.assertEqual(restored, original)
        self.assertIsNone(repair.exact_copy(mirror.replace(b"123", b"124"), name, pin))
        self.assertEqual(len(repair.load_pins()), 452)

    def test_checkout_preserves_frozen_inputs(self):
        ref = ROOT / "reference/hkex_two_sided"
        freeze = json.loads((ref / "freeze.json").read_bytes())
        for name, expected in freeze["sha256"].items():
            with self.subTest(path=name):
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected)
        manifest = runner.read_manifest()
        runner.check_sources(ROOT, manifest)
        self.assertEqual(sum(p["groups"]["all"]["n"] for p in manifest["periods"].values()), 1286)

    def test_local_archive_requires_exact_coefficient_hash(self):
        data = b"test,data\n"
        expected = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            csv_path = Path(folder) / "curves.csv"
            csv_path.write_bytes(data)
            zip_path = Path(folder) / "archive.zip"
            with ZipFile(zip_path, "w") as archive:
                archive.writestr("courbes.csv", data)
                archive.writestr("__main__.py", "raise AssertionError('must not execute')")
            self.assertEqual(runner.read_curve_archive(zip_path, expected), data)
            self.assertEqual(runner.read_curve_archive(csv_path, expected), data)
            csv_path.write_bytes(data + b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                runner.read_curve_archive(csv_path, expected)

    def test_native_and_replay_reports_keep_distinct_results(self):
        ref = ROOT / "reference/hkex_two_sided"
        linux = json.loads((ref / "linux/april_november.json").read_bytes())
        windows = json.loads((ref / "windows/summary.json").read_bytes())
        replay = json.loads((ref / "windows/archived_curve_replay.json").read_bytes())
        self.assertEqual(linux["keys_and_targets_sha256"], replay["keys_and_targets_sha256"])
        self.assertEqual(replay["pooled"], windows["reference"]["pooled"])
        self.assertTrue(windows["native"]["prices_verified"])
        self.assertTrue(windows["native"]["selected_settings_match"])
        self.assertFalse(windows["native"]["historical_baselines_match_1e_7"])
        self.assertTrue(windows["reference"]["historical_baselines_match_1e_7"])
        self.assertEqual(windows["reference"]["observations_verified"], 1286)
        for side, values in linux["pooled"].items():
            self.assertEqual(replay["pooled"][side]["n"], values["n"])
            for model, scores in values["models"].items():
                with self.subTest(side=side, model=model):
                    actual = replay["pooled"][side]["models"][model]["rmse"]
                    self.assertAlmostEqual(actual, scores["rmse"], delta=1e-7)

    def test_only_exact_historical_rmse_error_can_continue_to_audit(self):
        historical = b"ValueError: Historical baseline changed"
        other = b"ValueError: Historical option keys or first trades differ from the previous comparison"
        for message, can_continue in ((historical, True), (other, False), (historical + b"\n" + other, False)):
            train = subprocess.CompletedProcess(["train"], 0)
            evaluation = subprocess.CompletedProcess(["evaluate"], 1, stderr=message + b"\r\n")
            with self.subTest(message=message), patch.object(runner.subprocess, "run", side_effect=[train, evaluation]), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.TextIOWrapper(io.BytesIO())):
                if can_continue:
                    runner.native_refit(Path("."), Path("cache"))
                else:
                    with self.assertRaises(subprocess.CalledProcessError):
                        runner.native_refit(Path("."), Path("cache"))
