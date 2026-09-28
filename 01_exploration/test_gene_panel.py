"""The 20-gene panel is exactly the top 20 of the voxelwise MRI-correlation ranking, and every
hardcoded copy of the panel is identical."""
import ast
import json
import unittest
from pathlib import Path

import gene_selection

ROOT = Path(__file__).resolve().parents[1]


def _literal(path, name):
    tree = ast.parse((ROOT / path).read_text())
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found in {path}")


class GenePanelTest(unittest.TestCase):
    def test_panel_is_top20_by_max_abs_r(self):
        ranking = gene_selection.load_ranking()
        self.assertEqual([r["rank"] for r in ranking], list(range(1, len(ranking) + 1)))
        scores = [r["max_abs_r"] for r in ranking]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(set(gene_selection.select_panel()), set(gene_selection.PANEL20))
        self.assertEqual(len(set(gene_selection.PANEL20)), 20)

    def test_rank_boundaries(self):
        by_gene = {r["gene"]: r for r in gene_selection.load_ranking()}
        self.assertGreater(by_gene["Egr2"]["max_abs_r"], by_gene["Pde1a"]["max_abs_r"])
        self.assertEqual(by_gene["Hs3st2"]["rank"], 17)
        self.assertEqual(by_gene["Nfix"]["rank"], 31)
        self.assertEqual(gene_selection.PANEL20[19], "Hs3st2")
        self.assertNotIn("Nfix", gene_selection.PANEL20)

    def test_all_panel_copies_identical(self):
        copies = {
            "shared TARGET_GENES": _literal("shared/modeling/shared/config.py", "TARGET_GENES"),
            "01 PILOT20": _literal("01_exploration/config.py", "PILOT20"),
            "02 GENES": _literal("02_baselines/config.py", "GENES"),
            "03 _PILOT20": _literal("03_models/config.py", "_PILOT20"),
            "expected_results": json.loads(
                (ROOT / "expected_results.json").read_text())["pilot20_gene_order"],
        }
        for name, genes in copies.items():
            self.assertEqual(genes, gene_selection.PANEL20, name)

    def test_panel_genes_in_full500(self):
        genes500 = json.loads((ROOT / "03_models/data/genes_full500.json").read_text())
        self.assertEqual(len(genes500), 500)
        self.assertLessEqual(set(gene_selection.PANEL20), set(genes500))
        self.assertLessEqual({r["gene"] for r in gene_selection.load_ranking()}, set(genes500))


if __name__ == "__main__":
    unittest.main()
