"""The 20-gene panel is exactly the top 20 of the voxelwise MRI-correlation ranking (rank_genes.py
output), and every stage (targets, baselines, models, verifiers) reads that panel from the single
tracked copy 01_exploration/panel20.txt."""
import csv
import importlib.util
import json
import unittest
from collections import defaultdict
from pathlib import Path

import config as C
import gene_selection

ROOT = Path(__file__).resolve().parents[1]
HAVE_RANKING = C.RANKING_CSV.exists()
HAVE_PANEL = C.PANEL_TXT.exists()


def _load(path, name):
    """Import ROOT/path under `name` (every component has its own config.py)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(HAVE_RANKING, f"{C.RANKING_CSV} missing; run `make rank-genes`")
class RankingTest(unittest.TestCase):
    def test_ranking_covers_all_500_genes_on_this_grid(self):
        meta = json.loads(C.RANKING_META.read_text())
        self.assertEqual(meta["grid"], C.GRID_TAG)
        ranking = gene_selection.load_ranking()
        self.assertEqual([r["rank"] for r in ranking], list(range(1, 501)))
        genes = [r["gene"] for r in ranking]
        self.assertEqual(len(set(genes)), 500)
        self.assertFalse(any(g.lower().startswith("blank") for g in genes))
        scores = [r["max_abs_r"] for r in ranking]
        self.assertEqual(scores, sorted(scores, reverse=True))
        genes500 = json.loads((ROOT / "03_models/data/genes_full500.json").read_text())
        self.assertEqual(set(genes), set(genes500))

    def test_ranking_matches_full_correlation_table(self):
        with open(C.CORRELATIONS_CSV) as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 3000)
        self.assertEqual(len({r["n_voxels"] for r in rows}), 1)
        by_gene = defaultdict(dict)
        for r in rows:
            by_gene[r["gene"]][r["contrast"]] = float(r["r"])
        for r in gene_selection.load_ranking():
            rs = by_gene[r["gene"]]
            self.assertEqual(sorted(rs), sorted(C.MRI_CONTRASTS))
            self.assertAlmostEqual(r["max_abs_r"], max(abs(v) for v in rs.values()), places=12)
            self.assertAlmostEqual(r["signed_r"], rs[r["contrast"]], places=12)

    def test_panel20_is_top20(self):
        panel = gene_selection.PANEL20
        self.assertEqual(len(panel), 20)
        self.assertEqual(panel, [r["gene"] for r in gene_selection.load_ranking()[:20]])


@unittest.skipUnless(HAVE_RANKING and HAVE_PANEL,
                     f"{C.PANEL_TXT} or the ranking missing; run `make rank-genes select-panel`")
class PanelFileTest(unittest.TestCase):
    def test_panel_file_is_top20_of_ranking(self):
        self.assertEqual(gene_selection.load_panel(), gene_selection.select_panel())


@unittest.skipUnless(HAVE_PANEL, f"{C.PANEL_TXT} missing; run `make rank-genes select-panel`")
class PanelSingleSourceTest(unittest.TestCase):
    def test_every_stage_reads_panel20_txt(self):
        from modeling.shared.config import PANEL20_TXT, load_target_genes
        panel = gene_selection.load_panel()
        self.assertEqual(len(panel), C.PANEL_SIZE)
        self.assertEqual(len(set(panel)), C.PANEL_SIZE)
        self.assertEqual(PANEL20_TXT.resolve(), C.PANEL_TXT.resolve())
        self.assertEqual(load_target_genes(), panel)
        self.assertEqual(_load("02_baselines/config.py", "baselines_config").GENES, panel)
        self.assertEqual(_load("03_models/config.py", "models_config").PANEL20, panel)
        self.assertNotIn("pilot20_gene_order",
                         json.loads((ROOT / "verification" / "expected_results.json").read_text()))


if __name__ == "__main__":
    unittest.main()
