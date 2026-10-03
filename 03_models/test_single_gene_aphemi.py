"""Dispatch/guard test for train_single_gene_aphemi.py (training mocked)."""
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
import train_single_gene_aphemi as T

class Reached(Exception):
    pass

def builder(fid, view, context, target_indices=None):
    raise Reached(f"{fid}:{list(target_indices)}")

class FD:
    train_k_set, test_k_set, buffer_k_set = {1}, {9}, {5}

with mock.patch.object(T, "prepare_split_fold", builder), \
        mock.patch.object(T, "split_fold_definitions", lambda: {"LH": FD(), "RH": FD()}), \
        mock.patch.object(sys, "argv", ["t", "--gene-index", "7", "--out-root", sys.argv[1]]):
    try:
        T.main()
    except Reached as e:
        print("REACHED", e)
    except SystemExit as e:
        print("EXIT", e)
'''


class SingleGeneAphemiTest(unittest.TestCase):
    def _run(self, tmp, **env):
        base = {k: v for k, v in os.environ.items()
                if k not in ("SPLIT", "RUNS_DIR", "PANEL", "SPLIT_FOLDS", "CUDA_VISIBLE_DEVICES")}
        base.update(env, CUDA_VISIBLE_DEVICES="")
        out = subprocess.run([sys.executable, "-c", SCRIPT, tmp], cwd=HERE, env=base,
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return out.stdout.strip().splitlines()[-1]

    def test_dispatch_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(SPLIT="aphemi", PANEL="full500", RUNS_DIR=tmp)
            self.assertEqual(self._run(tmp, **env), "REACHED LH:[7]")
            # a finished LH fold is skipped -> the next fold is built
            import json
            sys.path.insert(0, str(HERE))
            gdir = next(Path(tmp).glob("gene007_*")) / "seed0"
            (gdir / "metadata_foldLH.json").write_text(json.dumps({}))
            (gdir / "preds_foldLH.npz").write_bytes(b"x")
            self.assertEqual(self._run(tmp, **env), "REACHED RH:[7]")

    def test_refuses_other_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(self._run(tmp, PANEL="full500", RUNS_DIR=tmp).startswith("EXIT"))


if __name__ == "__main__":
    unittest.main()
