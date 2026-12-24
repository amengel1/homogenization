"""Mutation controls for the paired manifest and external study receipts."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from assess import complete, physical_moments, required, request, summaries, tables
from model import Cell, LOADS
from moments import stats
from readback import snapshot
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

    def test_remapping_grain_fields_is_detected(self):
        # Same prescribed strain, distinct crystal stresses, unchanged global mean.
        e = LOADS["E33"]
        crystals = np.array([np.eye(6)*k for k in (100000., 150000.)])
        order = np.array([1, 0])
        x = stats(crystals[order]@e, np.array([.5, .5]), np.arange(2), order, {})
        x.update(strain=e, mean_strain=e, energy=.5*e@x["stress"], errors={})
        snapshot(x, crystals, e, order)
        with self.assertRaises(AssertionError):
            snapshot(x, crystals, e, order[::-1])

    def test_shuffled_witness(self):
        # One stress row per grain and six basis responses per component.
        C = np.arange(100000., 100064.)[:, None, None]*np.eye(6)
        order = np.roll(np.arange(64), 1)
        cases = {}
        for load, strain in LOADS.items():
            cases[load] = {"class": {"mean": C@strain, "cov": np.zeros_like(C)},
                           "grain": {"mean": C[order]@strain, "cov": np.zeros_like(C)}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"sample.npz"
            np.savez(path, mean=C[order].reshape(64, 36)*.001, cov=np.zeros((64, 36, 36)))
            physical_moments(path, cases, C.mean(0))
            cases["MIX"]["grain"] = cases["MIX"]["class"]
            with self.assertRaises(AssertionError):
                physical_moments(path, cases, C.mean(0))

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
