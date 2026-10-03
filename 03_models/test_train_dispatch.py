"""train.py dispatch: every SPLIT reaches its own fold builder (training itself is mocked)."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

SCRIPT = r'''
import sys
from unittest import mock
import config as C, train

class Reached(Exception):
    pass

def hemi_builder(side, view, context, target_indices=None):
    raise Reached(f"prepare_fold:{side}")

def split_builder(fid, view, context, target_indices=None):
    raise Reached(f"prepare_split_fold:{C.SPLIT}:{fid}")

class FD:
    train_k_set, test_k_set, buffer_k_set = {1, 2}, {9}, {5}

defs = {f: FD() for f in C.SPLIT_FOLD_IDS}
with mock.patch.object(train, "prepare_fold", hemi_builder), \
        mock.patch.object(train, "prepare_split_fold", split_builder), \
        mock.patch("data.split_fold_definitions", lambda: defs), \
        mock.patch.object(sys, "argv", ["train.py", "--seed", "0"]):
    try:
        train.main()
    except Reached as e:
        print("REACHED", e)
'''


class TrainDispatchTest(unittest.TestCase):
    def _run(self, **env):
        base = {k: v for k, v in os.environ.items()
                if k not in ("SPLIT", "AP_FOLDS", "RUNS_DIR", "TRAIN_FOLDS", "PANEL_FILE", "PANEL",
                             "SPLIT_FOLDS", "CUDA_VISIBLE_DEVICES")}
        base.update(env, CUDA_VISIBLE_DEVICES="")
        out = subprocess.run([sys.executable, "-c", SCRIPT], cwd=HERE, env=base,
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        lines = [l for l in out.stdout.splitlines() if l.startswith("REACHED")]
        self.assertEqual(len(lines), 1, out.stdout)
        return lines[0].split(" ", 1)[1]

    def test_each_split_reaches_its_builder(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._run(RUNS_DIR=tmp), "prepare_fold:left")
            self.assertEqual(self._run(SPLIT="apblock", RUNS_DIR=tmp, AP_FOLDS="3"),
                             "prepare_split_fold:apblock:AP3")
            self.assertEqual(self._run(SPLIT="apmid", RUNS_DIR=tmp), "prepare_split_fold:apmid:MID")
            self.assertEqual(self._run(SPLIT="aphemi", RUNS_DIR=tmp),
                             "prepare_split_fold:aphemi:LH")
            self.assertEqual(self._run(SPLIT="aphemi", RUNS_DIR=tmp, SPLIT_FOLDS="RH"),
                             "prepare_split_fold:aphemi:RH")


RF_SCRIPT = r'''
import sys
from unittest import mock
import receptive_field_ablation as R

class Reached(Exception):
    pass

def builder(fid, view, context, target_indices=None):
    raise Reached(f"prepare_split_fold:{fid}")

def hemi(side, view, context, target_indices=None):
    raise Reached(f"prepare_fold:{side}")

class FD:
    train_k_set, test_k_set, buffer_k_set = {1}, {9}, {5}

with mock.patch.object(R, "prepare_split_fold", builder), mock.patch.object(R, "prepare_fold", hemi), \
        mock.patch("data.split_fold_definitions", lambda: {"LH": FD(), "RH": FD()}), \
        mock.patch.object(sys, "argv", ["rf", "--field", "8", "--seed", "0", "--out-root",
                                        sys.argv[1], *sys.argv[2:]]):
    try:
        R.main()
    except Reached as e:
        print("REACHED", e)
'''


class ReceptiveFieldDispatchTest(unittest.TestCase):
    def _run(self, *extra, **env):
        base = {k: v for k, v in os.environ.items()
                if k not in ("SPLIT", "RUNS_DIR", "SPLIT_FOLDS", "CUDA_VISIBLE_DEVICES")}
        base.update(env, CUDA_VISIBLE_DEVICES="")
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, "-c", RF_SCRIPT, tmp, *extra], cwd=HERE,
                                 env={**base, **({"RUNS_DIR": tmp} if env.get("SPLIT") else {})},
                                 capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return [l.split(" ", 1)[1] for l in out.stdout.splitlines() if l.startswith("REACHED")]

    def test_rf_dispatch(self):
        self.assertEqual(self._run(), ["prepare_fold:left"])
        self.assertEqual(self._run("--folds", "RH", SPLIT="aphemi"), ["prepare_split_fold:RH"])


if __name__ == "__main__":
    unittest.main()
