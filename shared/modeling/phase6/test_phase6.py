"""Package-level import test for Phase 6.

Per-module unit tests live in test_augment.py, test_datasets.py,
test_models.py, test_losses.py, test_tta.py, test_tent.py,
test_aux_targets.py.
"""

import unittest


class TestPackageImport(unittest.TestCase):
    def test_import_package(self) -> None:
        import modeling.phase6  # noqa: F401


if __name__ == "__main__":
    unittest.main()
