import unittest

import numpy as np

from data import _sagittal


class DataSupportTest(unittest.TestCase):
    def test_sagittal_targets_are_limited_to_anatomical_support(self):
        ap, lr, dv = 8, 24, 4
        x = np.ones((ap, 1, lr, dv), dtype=np.float32)
        brain = np.zeros((ap, lr, dv), dtype=bool)
        brain[:, 1:-1, 1:3] = True
        y = np.ones((ap, 2, lr, dv), dtype=np.float32)
        valid = np.ones_like(y, dtype=bool)

        fold = _sagittal("left", x, brain, y, valid, context=0)
        self.assertTrue(np.all(~fold.train_mask | fold.train_input_support[:, None]))

        sagittal_brain = np.ascontiguousarray(np.transpose(brain, (1, 2, 0)))
        test_support = sagittal_brain[np.asarray(fold.test_slice_k)]
        self.assertTrue(np.all(~fold.test_mask | test_support[:, None]))


if __name__ == "__main__":
    unittest.main()
