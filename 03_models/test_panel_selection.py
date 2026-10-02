"""Panel-selection analyses: random-subset statistics on synthetic data, leakage-free fold records
(matched shared-gene and control comparisons), member provenance checks, the opt-in
PANEL_FILE/TRAIN_FOLDS config switches (defaults unchanged), the run script's guards (fake python,
no GPU) and the source-data gating of pending tables."""
import importlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import analyze_panel_selection as A
import leakfree as LF

HERE = Path(__file__).resolve().parent


class RandomSubsetTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.genes = [f"g{i:03d}" for i in range(500)]
        self.r = rng.normal(0.4, 0.15, 500)
        self.r2 = self.r ** 2 - 0.05
        self.table = {g: {"fold_mean_r": a, "fold_mean_r2": b} for g, a, b in
                      zip(self.genes, self.r, self.r2)}

    def test_subsets_are_uniform_without_replacement(self):
        idx = A.random_subset_indices(500, 20, 4000, seed=1)
        self.assertEqual(idx.shape, (4000, 20))
        self.assertTrue(all(len(set(row)) == 20 for row in idx))
        self.assertTrue(idx.min() >= 0 and idx.max() < 500)
        counts = np.bincount(idx.ravel(), minlength=500)       # each gene ~ 4000*20/500 = 160
        self.assertLess(abs(counts.mean() - 160), 1e-9)
        self.assertLess(counts.std(), 3 * np.sqrt(160))
        np.testing.assert_array_equal(idx, A.random_subset_indices(500, 20, 4000, seed=1))
        self.assertFalse(np.array_equal(idx, A.random_subset_indices(500, 20, 4000, seed=2)))
        with self.assertRaises(ValueError):
            A.random_subset_indices(10, 20, 5)

    def test_null_moments_match_sampling_theory(self):
        res = A.random_subset_stats(self.table, {}, ["fold_mean_r"], 20, 10000, seed=0)
        null = res["null"]["fold_mean_r"]
        n, k = 500, 20
        sd_theory = self.r.std(ddof=0) * np.sqrt((n - k) / (n - 1)) / np.sqrt(k)
        self.assertEqual(null["n"], 10000)
        self.assertAlmostEqual(null["mean"], self.r.mean(), delta=4 * sd_theory / 100)
        self.assertAlmostEqual(null["sd"], sd_theory, delta=0.03 * sd_theory)
        self.assertLess(null["p2.5"], null["p50"])
        self.assertLess(null["p50"], null["p97.5"])

    def test_panel_placement(self):
        order = np.argsort(-self.r)
        top = [self.genes[i] for i in order[:20]]
        bottom = [self.genes[i] for i in order[-20:]]
        res = A.random_subset_stats(self.table, {"top": (top, ["fold_mean_r", "fold_mean_r2"]),
                                                 "bottom": (bottom, ["fold_mean_r"])},
                                    ["fold_mean_r", "fold_mean_r2"], 20, 2000, seed=0)
        t = res["panels"]["top"]["fold_mean_r"]
        self.assertAlmostEqual(t["observed"], self.r[order[:20]].mean())
        self.assertEqual(t["percentile"], 100.0)
        self.assertAlmostEqual(t["p_empirical"], 1 / 2001)
        b = res["panels"]["bottom"]["fold_mean_r"]
        self.assertEqual(b["percentile"], 0.0)
        self.assertAlmostEqual(b["p_empirical"], 1.0)
        self.assertNotIn("fold_mean_r2", res["panels"]["bottom"])
        # hand check of the definitions against an explicit null
        null = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertEqual(A.place(0.3, null), {"observed": 0.3, "percentile": 75.0,
                                              "p_empirical": 3 / 5})

    def test_rejects_bad_panels(self):
        with self.assertRaises(ValueError):
            A.random_subset_stats(self.table, {"x": (["nope"] + self.genes[:19], ["fold_mean_r"])},
                                  ["fold_mean_r"], 20, 10)
        with self.assertRaises(ValueError):
            A.random_subset_stats(self.table, {"x": (self.genes[:19], ["fold_mean_r"])},
                                  ["fold_mean_r"], 20, 10)

    def test_pending_full500_exits_nonzero_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(A, "FULL500_CSV", Path(tmp) / "missing.csv"), \
                mock.patch.object(A, "OUT_DIR", Path(tmp) / "out"):
            self.assertEqual(A.run_random(10, 0), A.PENDING_EXIT)
            self.assertFalse((Path(tmp) / "out").exists())


class LeakfreeRecordTest(unittest.TestCase):
    LOCKED = ["a", "b", "c"]
    PANEL, OTHER = ["a", "d", "c"], ["a", "b", "e"]

    def setUp(self):
        self.locked_rows = {g: {"l2r_r": v, "l2r_r2": v / 2, "r2l_r": 1 - v, "r2l_r2": 0.0}
                            for g, v in zip(self.LOCKED, [0.2, 0.4, 0.9])}
        self.lf_rows = {"a": {"r": 0.5, "r2": 0.3}, "d": {"r": 0.6, "r2": 0.2},
                        "c": {"r": 0.7, "r2": 0.1}}
        self.ctl_rows = {"a": {"r": 0.25, "r2": 0.1}, "b": {"r": 0.4, "r2": 0.2},
                         "c": {"r": 0.8, "r2": 0.45}}

    def test_same_fold_comparison(self):
        rec = A.leakfree_fold_record("L2R", self.PANEL, self.OTHER, self.LOCKED, self.locked_rows,
                                     self.lf_rows, status="complete")
        self.assertEqual(rec["status"], "complete")
        self.assertEqual(rec["overlap_locked"], ["a", "c"])
        self.assertEqual(rec["only_in_fold_panel"], ["d"])
        self.assertEqual(rec["only_in_locked_panel"], ["b"])
        self.assertEqual(rec["n_overlap_other_fold"], 1)
        self.assertEqual(rec["test_hemisphere"], "right")
        self.assertAlmostEqual(rec["locked_ensemble_same_fold"]["r"]["mean"], 0.5)   # l2r column
        self.assertAlmostEqual(rec["leakfree_ensemble"]["r"]["mean"], 0.6)
        self.assertAlmostEqual(rec["difference_leakfree_minus_locked"]["r"]["mean"], 0.1)
        self.assertAlmostEqual(rec["difference_leakfree_minus_locked"]["R2"]["median"], 0.2 - 0.2)
        rec2 = A.leakfree_fold_record("R2L", self.PANEL, self.OTHER, self.LOCKED, self.locked_rows,
                                      None, status="pending")
        self.assertAlmostEqual(rec2["locked_ensemble_same_fold"]["r"]["mean"], 0.5)  # r2l column
        self.assertIsNone(rec2["leakfree_ensemble"])
        self.assertIsNone(rec2["difference_leakfree_minus_locked"])
        self.assertIsNone(rec2["matched_shared_genes"]["leakfree_minus_locked"])
        flat = A._flat(rec2)
        self.assertIsNone(flat["leakfree_mean_r"])
        self.assertEqual(flat["status"], "pending")
        with self.assertRaises(RuntimeError):
            A.leakfree_fold_record("L2R", self.PANEL, self.OTHER, self.LOCKED, self.locked_rows,
                                   {"x": {"r": 0, "r2": 0}})

    def test_matched_shared_and_swapped_genes(self):
        rec = A.leakfree_fold_record("L2R", self.PANEL, self.OTHER, self.LOCKED, self.locked_rows,
                                     self.lf_rows)
        m = rec["matched_shared_genes"]
        self.assertEqual(m["genes"], ["a", "c"])
        p = m["leakfree_minus_locked"]                  # a: 0.5-0.2, c: 0.7-0.9 (l2r_r)
        self.assertEqual(p["n"], 2)
        self.assertAlmostEqual(p["r"]["mean"], ((0.5 - 0.2) + (0.7 - 0.9)) / 2)
        self.assertAlmostEqual(p["r"]["median"], ((0.5 - 0.2) + (0.7 - 0.9)) / 2)
        self.assertAlmostEqual(p["r"]["max_abs"], 0.3)
        self.assertAlmostEqual(p["R2"]["mean"], ((0.3 - 0.1) + (0.1 - 0.45)) / 2)   # l2r_r2 = v/2
        s = rec["swapped_genes"]
        self.assertEqual((s["fold_only"], s["locked_only"]), (["d"], ["b"]))
        self.assertAlmostEqual(s["fold_only_leakfree_ensemble"]["r"]["mean"], 0.6)
        self.assertAlmostEqual(s["locked_only_locked_ensemble_same_fold"]["r"]["mean"], 0.4)
        self.assertIsNone(rec["control"]["ensemble_same_fold"])
        # R2L uses the r2l columns: a 1-0.2, c 1-0.9
        p2 = A.leakfree_fold_record("R2L", self.PANEL, self.OTHER, self.LOCKED, self.locked_rows,
                                    self.lf_rows)["matched_shared_genes"]["leakfree_minus_locked"]
        self.assertAlmostEqual(p2["r"]["mean"], ((0.5 - 0.8) + (0.7 - 0.1)) / 2)

    def test_control_arm(self):
        rec = A.leakfree_fold_record("L2R", self.PANEL, self.OTHER, self.LOCKED, self.locked_rows,
                                     self.lf_rows, ctl_rows=self.ctl_rows)
        c = rec["control"]
        self.assertAlmostEqual(c["ensemble_same_fold"]["r"]["mean"], (0.25 + 0.4 + 0.8) / 3)
        d = c["control_minus_locked_per_gene"]           # 0.05, 0, -0.1
        self.assertEqual(d["genes"], self.LOCKED)
        self.assertAlmostEqual(d["r"]["mean"], (0.05 + 0.0 - 0.1) / 3)
        self.assertAlmostEqual(d["r"]["median"], 0.0)
        self.assertAlmostEqual(d["r"]["max_abs"], 0.1)
        self.assertAlmostEqual(c["difference_leakfree_minus_control"]["r"]["mean"],
                               0.6 - (0.25 + 0.4 + 0.8) / 3)
        lc = rec["matched_shared_genes"]["leakfree_minus_control"]   # a 0.5-0.25, c 0.7-0.8
        self.assertAlmostEqual(lc["r"]["mean"], (0.25 - 0.1) / 2)
        with self.assertRaises(RuntimeError):            # control must carry the locked panel
            A.leakfree_fold_record("L2R", self.PANEL, self.OTHER, self.LOCKED, self.locked_rows,
                                   self.lf_rows, ctl_rows=self.lf_rows)

    def test_per_gene_rows(self):
        rows = A.per_gene_rows("L2R", self.PANEL, self.LOCKED, self.locked_rows, self.lf_rows,
                               self.ctl_rows)
        self.assertEqual([r["gene"] for r in rows], ["a", "d", "c", "b"])
        by = {r["gene"]: r for r in rows}
        self.assertEqual((by["d"]["in_fold_panel"], by["d"]["in_locked_panel"]), (1, 0))
        self.assertIsNone(by["d"]["locked_r"])
        self.assertIsNone(by["b"]["leakfree_r"])
        self.assertAlmostEqual(by["a"]["leakfree_minus_locked_r"], 0.3)
        self.assertAlmostEqual(by["c"]["control_minus_locked_r"], 0.8 - 0.9)
        self.assertAlmostEqual(by["c"]["leakfree_minus_control_r2"], 0.1 - 0.45)
        pending = A.per_gene_rows("L2R", self.PANEL, self.LOCKED, self.locked_rows, None, None)
        self.assertTrue(all(r["leakfree_r"] is None and r["control_r"] is None for r in pending))


class MemberCheckTest(unittest.TestCase):
    """leakfree.check_member: a fold-only member of the right panel and store, locked recipe."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.store = t / "store.h5"
        self.store.write_bytes(b"x" * 10)
        self.ref, self.run = t / "pilot20" / "m", t / "leakfree" / "m"
        self.ref.mkdir(parents=True)
        self.run.mkdir(parents=True)
        (self.run / "preds_foldL2R.npz").write_bytes(b"")
        mri = {"T2": {"path": "/a/P56_MRI-T2_in_CCFv3_50um.nii.gz", "size_bytes": 5}}
        base = {"grid": "G", "view": "coronal", "context": 4, "depth": 2,
                "model": {"base_channels": 48, "dropout": 0.05, "input_channels": 54,
                          "output_channels": 20},
                "optimization": {"epochs": 120, "patience": 30, "batch_size": 8},
                "augmentation": {"max_rot": 12.0}, "split": {"hemisphere_buffer": 5}}
        self.reference = {**base, "panel": "pilot20", "genes": ["x"], "seed": 3,
                          "inputs": {"target_store": {"path": "/elsewhere.h5", "size_bytes": 1},
                                     "mri": mri},
                          "folds": {"L2R": {}, "R2L": {}}}
        self.member = {**base, "panel": "leakfree_L2R", "genes": ["g1", "g2"], "seed": 3,
                       "trained_folds": ["L2R"], "folds": {"L2R": {}},
                       "inputs": {"target_store": {"path": str(self.store), "size_bytes": 10},
                                  "mri": {"T2": {**mri["T2"], "path": "/b/P56_MRI-T2_in_CCFv3_50um.nii.gz"}}}}
        (self.ref / "metadata.json").write_text(json.dumps(self.reference))

    def tearDown(self):
        self.tmp.cleanup()

    def _check(self, member):
        (self.run / "metadata.json").write_text(json.dumps(member))
        return LF.check_member(self.run, "L2R", seed=3, panel="leakfree_L2R", genes=["g1", "g2"],
                               target_store_path=self.store, reference_dir=self.ref)

    def test_valid_member_passes(self):
        self.assertEqual(self._check(self.member)["panel"], "leakfree_L2R")

    def test_each_violation_is_rejected(self):
        m = self.member
        bad = {
            "panel": {**m, "panel": "leakfree_R2L"},
            "genes": {**m, "genes": ["g2", "g1"]},
            "seed": {**m, "seed": 4},
            "two folds": {**m, "trained_folds": None, "folds": {"L2R": {}, "R2L": {}}},
            "store size": {**m, "inputs": {**m["inputs"], "target_store": {"path": str(self.store),
                                                                         "size_bytes": 11}}},
            "batch": {**m, "optimization": {**m["optimization"], "batch_size": 4}},
            "augmentation": {**m, "augmentation": {"max_rot": 0.0}},
            "dropout": {**m, "model": {**m["model"], "dropout": 0.1}},
            "mri": {**m, "inputs": {**m["inputs"], "mri": {"T2": {"path": "/b/x.nii.gz",
                                                                  "size_bytes": 5}}}},
        }
        for name, member in bad.items():
            with self.subTest(name), self.assertRaises(RuntimeError):
                self._check(member)
        # output_channels may differ (it is the panel size, not the recipe)
        ok = {**m, "model": {**m["model"], "output_channels": 2}}
        self._check(ok)
        (self.ref / "metadata.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self._check(m)


class ConfigSwitchTest(unittest.TestCase):
    """PANEL_FILE/TRAIN_FOLDS are opt-in; with neither set the locked config is unchanged."""
    PROBE = ("import json, config as C; print(json.dumps({'panel': C.PANEL, 'genes': C.GENES, "
             "'folds': C.TRAIN_FOLDS, 'store': str(C.TARGET_STORE), 'runs': str(C.RUNS), "
             "'panel_file': C.PANEL_FILE, 'panel20': C.PANEL20}))")

    def _probe(self, **env):
        base = {k: v for k, v in os.environ.items()
                if k not in ("PANEL", "PANEL_FILE", "TRAIN_FOLDS", "TARGET_STORE", "RUNS_DIR")}
        return subprocess.run([sys.executable, "-c", self.PROBE], cwd=HERE, env={**base, **env},
                              capture_output=True, text=True)

    def test_default_unchanged(self):
        for env in ({}, {"TRAIN_FOLDS": ""}, {"TRAIN_FOLDS": "R2L,L2R"}):
            out = self._probe(**env)
            self.assertEqual(out.returncode, 0, out.stderr)
            d = json.loads(out.stdout)
            self.assertEqual(d["panel"], "pilot20")
            self.assertEqual(d["genes"], d["panel20"])
            self.assertEqual(d["folds"], ["L2R", "R2L"])
            self.assertIsNone(d["panel_file"])
            self.assertTrue(d["store"].endswith("targets/target_store.h5"))
            self.assertTrue(d["runs"].endswith("model_runs/pilot20"))

    def test_locked_panels_refuse_a_fold_restriction(self):
        for panel in ("pilot20", "full500"):
            for folds in ("L2R", "R2L"):
                out = self._probe(PANEL=panel, TRAIN_FOLDS=folds)
                self.assertNotEqual(out.returncode, 0, (panel, folds))
                self.assertIn("TRAIN_FOLDS restriction requires PANEL_FILE", out.stderr)

    def test_panel_file_and_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            pf = Path(tmp) / "panel.txt"
            pf.write_text("Mog\nLpar1\n\n")
            env = {"PANEL": "leakfree_L2R", "PANEL_FILE": str(pf), "TRAIN_FOLDS": "L2R",
                   "TARGET_STORE": f"{tmp}/s.h5", "RUNS_DIR": f"{tmp}/runs"}
            out = self._probe(**env)
            self.assertEqual(out.returncode, 0, out.stderr)
            d = json.loads(out.stdout)
            self.assertEqual(d["genes"], ["Mog", "Lpar1"])
            self.assertEqual(d["folds"], ["L2R"])
            self.assertEqual(d["runs"], f"{tmp}/runs")
            for bad in ({"PANEL": "pilot20"}, {"RUNS_DIR": ""}, {"TRAIN_FOLDS": "L2R,X"},
                        {"TRAIN_FOLDS": ","}, {"TRAIN_FOLDS": "L2R,L2R"}):
                self.assertNotEqual(self._probe(**{**env, **bad}).returncode, 0, bad)
            pf.write_text("Mog\nMog\n")
            self.assertNotEqual(self._probe(**env).returncode, 0)

    def test_fold_env_mapping(self):
        e = LF.fold_env("L2R")
        self.assertEqual(e["TRAIN_FOLDS"], "L2R")
        self.assertEqual(e["PANEL"], "leakfree_L2R")
        self.assertTrue(e["PANEL_FILE"].endswith("panel/hemi_left/panel20.txt"))
        self.assertTrue(e["TARGET_STORE"].endswith("targets/target_store_leakfree_L2R.h5"))
        self.assertTrue(e["RUNS_DIR"].endswith("model_runs/leakfree/L2R"))
        self.assertTrue(LF.fold_env("R2L")["PANEL_FILE"].endswith("panel/hemi_right/panel20.txt"))
        c = LF.fold_env("R2L", "control")
        self.assertEqual((c["PANEL"], c["TRAIN_FOLDS"]), ("lockedctl_R2L", "R2L"))
        self.assertEqual(c["PANEL_FILE"], str(LF.SC.PANEL20_TXT))
        self.assertEqual(c["TARGET_STORE"], str(LF.SC.TARGET_STORE_H5))
        self.assertTrue(c["RUNS_DIR"].endswith("model_runs/leakfree_control/R2L"))
        self.assertTrue(str(LF.qc_dir("L2R")).endswith("qc/leakfree_L2R"))
        for bad in (("both", "leakfree"), ("L2R", "other")):
            with self.assertRaises(ValueError):
                LF.fold_env(*bad)

    def test_build_targets_command(self):
        cmd = LF.build_targets_command("R2L", 16)
        self.assertEqual(cmd[1:3], ["-m", "modeling.phase1.build_targets"])
        args = dict(zip(cmd[3::2], cmd[4::2]))
        self.assertEqual(args, {"--genes-file": str(LF.panel_file("R2L")),
                                "--output": str(LF.target_store("R2L")),
                                "--qc-dir": str(LF.qc_dir("R2L")), "--n-workers": "16"})


FAKE_PY = r"""#!/usr/bin/env bash
# Fake interpreter for run_leakfree_panel.sh: records calls, never trains.
log="$FAKE_LOG"
case "$1" in
  -c) echo 8 ;;
  leakfree.py)
    [[ -n "${FAKE_FAIL_ENV:-}" ]] && exit 1
    fold=$3; arm=$5
    echo "export PANEL=${arm}_${fold}"
    echo "export PANEL_FILE=$FAKE_ROOT/panel.txt"
    echo "export TARGET_STORE=$FAKE_ROOT/store.h5"
    echo "export RUNS_DIR=$FAKE_ROOT/runs/${arm}/${fold}"
    echo "export TRAIN_FOLDS=${fold}" ;;
  train.py)
    [[ "$3" == "${FAKE_FAIL_SEED:-none}" ]] && exit 1
    echo "train $PANEL $TRAIN_FOLDS $RUNS_DIR seed=$3 gpu=$CUDA_VISIBLE_DEVICES" >> "$log" ;;
  evaluate_leakfree.py) echo "evaluate $*" >> "$log" ;;
  *) echo "unexpected $*" >&2; exit 9 ;;
esac
"""


class RunScriptTest(unittest.TestCase):
    """run_leakfree_panel.sh scheduling and guards with a fake python (no GPU, no data)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        shutil.copy(HERE / "run_leakfree_panel.sh", self.root / "run_leakfree_panel.sh")
        self.py = self.root / "fakepy"
        self.py.write_text(FAKE_PY)
        self.py.chmod(self.py.stat().st_mode | stat.S_IEXEC)
        (self.root / "panel.txt").write_text("g\n")
        (self.root / "store.h5").write_text("")
        self.log = self.root / "calls.log"

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, *args, **env):
        base = {k: v for k, v in os.environ.items()
                if k not in ("BATCH", "EPOCHS", "PATIENCE", "GPU_LIST", "NGPU", "FOLD_LIST")}
        full = {**base, "PY": str(self.py), "FAKE_LOG": str(self.log),
                "FAKE_ROOT": str(self.root), **env}
        out = subprocess.run(["bash", str(self.root / "run_leakfree_panel.sh"), *args], env=full,
                             capture_output=True, text=True)
        calls = self.log.read_text().splitlines() if self.log.exists() else []
        return out, calls

    def test_trains_ten_single_fold_members_then_evaluates(self):
        out, calls = self._run(GPU_LIST="3 5")
        self.assertEqual(out.returncode, 0, out.stderr)
        train = [c for c in calls if c.startswith("train")]
        self.assertEqual(len(train), 10)
        self.assertEqual(sum("leakfree_L2R L2R" in c for c in train), 5)
        self.assertEqual(sum("leakfree_R2L R2L" in c for c in train), 5)
        self.assertEqual({c.split("gpu=")[1] for c in train}, {"3", "5"})
        self.assertEqual([c for c in calls if c.startswith("evaluate")],
                         ["evaluate evaluate_leakfree.py --fold L2R --arm leakfree",
                          "evaluate evaluate_leakfree.py --fold R2L --arm leakfree"])

    def test_failed_member_stops_before_evaluation(self):
        out, calls = self._run(NGPU="5", FAKE_FAIL_SEED="2")
        self.assertEqual(out.returncode, 1, out.stderr)
        self.assertIn("training failed for leakfree/L2R/s2", out.stderr)
        self.assertFalse(any(c.startswith("evaluate") for c in calls))
        self.assertEqual(len(calls), 4)                  # the rest of the first batch, then stop

    def test_control_arm_and_one_fold(self):
        out, calls = self._run("control", FOLD_LIST="R2L")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(sum(c.startswith("train control_R2L R2L") for c in calls), 5)
        self.assertEqual(calls[-1], "evaluate evaluate_leakfree.py --fold R2L --arm control")

    def test_guards(self):
        cases = {
            "recipe override": ((), {"BATCH": "4"}),
            "epochs override": ((), {"EPOCHS": "1"}),
            "missing python": ((), {"PY": str(self.root / "nope")}),
            "env helper fails": ((), {"FAKE_FAIL_ENV": "1", "PANEL_FILE": str(self.root / "panel.txt"),
                                      "TARGET_STORE": str(self.root / "store.h5"),
                                      "RUNS_DIR": str(self.root / "callers")}),
            "invisible gpu": ((), {"GPU_LIST": "9"}),
            "bad arm": (("both",), {}),
        }
        for name, (args, env) in cases.items():
            with self.subTest(name):
                out, calls = self._run(*args, **env)
                self.assertEqual(out.returncode, 2, (name, out.stderr))
                self.assertEqual(calls, [], name)


class SourceDataGateTest(unittest.TestCase):
    """make_source_data copies the leakage-free tables only once every fold is complete."""

    def test_pending_tables_are_not_copied(self):
        scripts = str(HERE.parent / "04_figures" / "scripts")
        sys.path.insert(0, scripts)
        try:
            msd = importlib.import_module("make_source_data")
        finally:
            sys.path.remove(scripts)
        with tempfile.TemporaryDirectory() as tmp:
            ps, src = Path(tmp) / "ps", Path(tmp) / "src"
            ps.mkdir()
            src.mkdir()
            for name in ("leakfree_summary.csv", "leakfree_per_gene.csv", "random_subset_summary.csv"):
                (ps / name).write_text(name)
            with mock.patch.object(msd, "PANEL_SELECTION", ps), mock.patch.object(msd, "SRC", src):
                (src / "panel_selection_leakfree_summary.csv").write_text("stale")
                (ps / "leakfree_summary.json").write_text(json.dumps(
                    {"status": {"L2R": "complete", "R2L": "pending: run make leakfree-train"}}))
                msd.panel_selection_tables()
                self.assertEqual(sorted(p.name for p in src.iterdir()),
                                 ["panel_selection_random_subset_summary.csv"])
                (ps / "leakfree_summary.json").write_text(json.dumps(
                    {"status": {"L2R": "complete", "R2L": "complete"}}))
                msd.panel_selection_tables()
                self.assertEqual(len(list(src.iterdir())), 3)
                self.assertEqual((src / "panel_selection_leakfree_per_gene.csv").read_text(),
                                 "leakfree_per_gene.csv")


if __name__ == "__main__":
    unittest.main()
