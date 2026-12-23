"""Tests of portable study metadata, conditioning and estimands, without solver runs."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from analysis import METRICS, distributions, neighborhoods
from host import atomic, read
from model import Cell, DIRECTIONS, axial
from moments import stats
from reduction import metric_rows
from study import REPEATS, SETTINGS, schedule
from transfer import ortho


class Reduction(unittest.TestCase):
    def test_missing_controls(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            atomic(root/"identity.json", dict(hashes={"nautilus":"missing"}))
            contract = ortho(root, root)
            self.assertEqual(contract["meshes"][1]["free_nodes"], 1)
            self.assertEqual(len(contract["incomplete"]), 21)
            self.assertEqual(contract["bc"], "affine")
            path = root/"checkpoint.json.gz"
            atomic(path, dict(requested=np.eye(3)))
            np.testing.assert_array_equal(read(path)["requested"], np.eye(3))

    def test_sampling(self):
        a = []
        for m, n in REPEATS.items():
            for K, r in SETTINGS:
                for i in range(n):
                    a.append(dict(method="FE", family="ti", load="E33", K=K, r=r, m=m,
                                  perm=i, **dict.fromkeys(METRICS, i+K+10*r+m)))
        df = distributions(pd.DataFrame(a))
        self.assertTrue((df.query("contrast=='flat_minus_cube'")["mean"] == -8).all())
        self.assertTrue((df.query("contrast=='hot_minus_cold'").mc_se == 0).all())
        self.assertTrue((df.query("m==4").n_random == 99).all())
        self.assertEqual(len(set(schedule())), 619)

    def test_conditioning(self):
        a = Cell("classes", 4, 298)
        sample = []
        ref = {("classes", 298, 1., "E33"): {"class": {"mean":np.zeros((3,6)), "cov":np.zeros((3,6,6))}}}
        for p in range(3):
            labels = replace(a, perm=p).classes()
            means = np.ones((64, 6))*(p+2)
            cov = np.tile(np.eye(6), (64, 1, 1))
            sample.append((np.full(64, p), labels, np.ones(64)/64, means,
                           means[:, :, None]*means[:, None, :]+cov, cov))
        df = neighborhoods({("classes",298,1.):sample}, ref, {})
        whole = df[df.region == "all"]
        np.testing.assert_allclose(whole.across_33_33, 2/3)
        np.testing.assert_allclose(whole.same_run_33_33, 0, atol=1e-24)
        np.testing.assert_allclose(whole.cov_33_33, 5/3)

    def test_projection(self):
        n = DIRECTIONS["T45"]
        t, p = axial(n)
        s = np.outer([98., 102.], t)
        a = stats(s, np.array([.5, .5]), np.array([0, 0]), np.array([0]), {})
        a.update(strain=.001*p, energy=.05)  # engineering shear of n tensor n
        row, _ = metric_rows("test", Cell("ti",4,298), "T45", a)
        self.assertAlmostEqual(row["E_GPa"], 100.)
        self.assertAlmostEqual(row["sd"], 2.)
        self.assertAlmostEqual(row["between"], 0)
        self.assertAlmostEqual(row["within"], 2.)


if __name__ == "__main__":
    unittest.main()
