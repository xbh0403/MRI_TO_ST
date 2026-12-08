"""20-gene panel selection: voxelwise MERFISH-MRI correlation, top 20.

Selection rule (the only one). For each of the 500 non-Blank MERFISH genes:

1. Map MERFISH cells into native CCFv3 50 um voxels (shared build_bin_assignments). Keep voxels
   inside the annotation mask that contain at least 1 cell.
2. Per voxel, sum raw counts, normalize each voxel to 1e4 over the non-Blank genes and apply
   log1p (raw_bin_log1p).
3. Compute the Pearson r between that expression and each of the six P56 MRI contrasts:
   T2, ADC, DWI, FA, A0, MTR. The CCFv3 Template is excluded.
4. Score each gene by the maximum |r| across the six contrasts. Rank by that score and take
   the top 20.

rank_genes.py implements steps 1-4 (`make rank-genes`) and writes the full ranking to
config.RANKING_CSV; this module reads it. `make select-panel` writes the top 20 in rank order to
the tracked file 01_exploration/panel20.txt.

This is NOT the BrainSMASH association table (run_brainsmash.py: processed-log2 cell means in
bins with >= 10 cells); that table gives a different top 20 and is not used for selection.

Leakage: the ranking uses all voxels in both hemispheres and no model. It never sees model
predictions, but it does see the expression of the held-out (test) hemisphere of each
hemisphere-transfer fold.

    python gene_selection.py            # print the ranking, check panel20.txt
    python gene_selection.py --write    # write panel20.txt from the ranking
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path


def _own_config():
    """01_exploration/config.py loaded by path, so this module can also be loaded by path from
    another directory (03_models) whose own `config` would otherwise shadow it."""
    spec = importlib.util.spec_from_file_location(
        "exploration_config", Path(__file__).resolve().with_name("config.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


C = _own_config()


def load_ranking(path=C.RANKING_CSV, meta_path=C.RANKING_META):
    """All ranked genes (rank order) from rank_genes.py; asserts the ranking's grid."""
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `make rank-genes`")
    grid = json.loads(meta_path.read_text()).get("grid")
    if grid != C.GRID_TAG:
        raise ValueError(f"{meta_path}: grid {grid!r} != {C.GRID_TAG!r}; rerun `make rank-genes`")
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["rank"] = int(r["rank"])
        for key in ("max_abs_r", "signed_r"):
            r[key] = float(r[key])
    return sorted(rows, key=lambda r: r["rank"])


def select_panel(k=C.PANEL_SIZE, path=C.RANKING_CSV):
    """Genes with correlation rank <= k, in rank order."""
    return [r["gene"] for r in load_ranking(path) if r["rank"] <= k]


def load_panel(path=C.PANEL_TXT):
    """The selected panel as written by `make select-panel` (rank order)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `make rank-genes select-panel`")
    return [g.strip() for g in path.read_text().splitlines() if g.strip()]


def __getattr__(name):
    if name == "PANEL20":                     # derived from the ranking, never hard-coded
        return select_panel()
    raise AttributeError(name)


def main():
    ap = argparse.ArgumentParser(description="Print the MRI-correlation ranking / write panel20.txt")
    ap.add_argument("--write", action="store_true", help=f"write the top {C.PANEL_SIZE} to {C.PANEL_TXT}")
    args = ap.parse_args()

    ranking = load_ranking()
    selected = select_panel()
    print("rank  gene             max|r|  contrast  signed r")
    for r in ranking[:C.PANEL_SIZE + 12]:
        mark = "*" if r["rank"] <= C.PANEL_SIZE else " "
        print(f"{r['rank']:>3}{mark} {r['gene']:<15} {r['max_abs_r']:.7f}  {r['contrast']:<8} "
              f"{r['signed_r']:+.7f}")
    if args.write:
        C.PANEL_TXT.write_text("\n".join(selected) + "\n")
        print(f"\nwrote {C.PANEL_TXT}")
    ok = load_panel() == selected and len(selected) == C.PANEL_SIZE
    print(f"\npanel20.txt == top-{C.PANEL_SIZE} by max |r|: {ok}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
