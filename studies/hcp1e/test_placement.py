"""Mutation controls for the paired manifest and external study receipts."""
from copy import deepcopy
import unittest

import numpy as np

from assess import complete, required, request, summaries, tables
from model import Cell, LOADS
from placement import cells


class Placement(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(required()), (308+84)+28)
        self.assertEqual(cells(4, 10), [Cell("ti", 4, 773, r, 10) for r in (.2, 1.)])
        for m, p in ((8, 0), (4, 11), (2, 3), (2, -1)):
            with self.assertRaises(ValueError):
                cells(m, p)

    def test_wrong_permutation_or_load(self):
        cell = dict(family="ti", K=773, r=.2, m=4, perm=1)
        record = dict(cell=cell, bc="periodic", load="MIX", imposed=LOADS["MIX"].tolist(),
                      identity="abc")
        request(record, cell, "periodic", "MIX", "abc")
        for change in ("permutation", "shear", "identity"):
            x = deepcopy(record)
            if change == "permutation":
                x["cell"]["perm"] = 2
            elif change == "shear":
                x["imposed"][4] /= 2
            else:
                x["identity"] = "def"
            with self.assertRaises(ValueError):
                request(x, cell, "periodic", "MIX", "abc")

    def test_missing_column_or_pair(self):
        names = required()
        complete(names)
        for suffix in ("-periodic-G12", "-affine-MIX", ".pair"):
            name = "ti-773-r1-m4-p07"+suffix+".json.gz"
            with self.assertRaises(ValueError):
                complete(names-{name})

    def test_anchor_exclusion(self):
        rows = []
        for p in range(11):
            for r in (.2, 1.):
                for bc in ("affine", "periodic"):
                    y = (p if p else 100)*(bc == "periodic")*r
                    rows.append([4, p, r, bc]+[y]*10)
        original = tables({}, rows, [], [])["paired"]
        table = summaries(original)
        test = table[(table.contrast == "equiaxed") & (table.series == "change")]
        np.testing.assert_allclose(test["mean"], 5.5)
        np.testing.assert_allclose(test.sample_sd, np.std(np.arange(1, 11), ddof=1))
        self.assertTrue((test.below_P00 == 10).all())
        with self.assertRaises(AssertionError):
            summaries(original.iloc[:-1])


if __name__ == "__main__":
    unittest.main()
