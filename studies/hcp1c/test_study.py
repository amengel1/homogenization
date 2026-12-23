"""Fast tests without a solver or material library."""
import unittest

import numpy as np
from model import (Cell, LOADS, PERMS, SYNTHETIC, axial, config, deck, frame,
                   population, rotate, rotation, stiffness, tensor)
from moments import check, independent, stats, superpose


class Study(unittest.TestCase):
    def test_frames(self):
        a = rotation([1., 0., 1., 0.])
        np.testing.assert_allclose(a[:, 2], [1, 0, 0], atol=1.e-15)
        R = frame([1, 1, 1])
        np.testing.assert_allclose(R.T@R, np.eye(3), atol=1.e-15)
        C = stiffness(SYNTHETIC)
        self.assertAlmostEqual(rotate(C, a)[0, 0], C[2, 2])
        with self.assertRaises(ValueError):
            check({}, "swap", rotate(C, a)-C, C.max())
        n = np.array([1, 0, 1])/np.sqrt(2)
        t, p = axial(n)
        self.assertAlmostEqual(p@t, 1)
        with self.assertRaises(ValueError):
            check({}, "shear", t@t-1, 1)

    def test_grid(self):
        for m in (1, 2, 4):
            cell = Cell("ortho", m)
            x, b, con, g, h = cell.mesh()
            self.assertEqual((~b).sum(), (2*m-1)**3)
            np.testing.assert_array_equal(np.bincount(g), np.full(8, m**3))
            self.assertEqual(len(np.unique(con)), len(x))
            self.assertIn("dense" if m == 1 else "mumps", config(cell))
            lines = deck(cell, LOADS["MIX"]).split("*Boundary\n")[1].splitlines()[:-1]
            self.assertEqual(len(lines), 3*b.sum())
            for row in lines:
                i, j, k, v = map(float, row.split(","))
                self.assertTrue(b[int(i)-1] and j == k)
                self.assertAlmostEqual(v, (tensor(LOADS["MIX"], True)@x[int(i)-1])[int(j)-1])
        x, _, _, _, h = Cell("ti", 2, 298, .2).mesh()
        self.assertAlmostEqual(np.prod(x.max(axis=0)), 1.)
        self.assertAlmostEqual(h[2]/h[0], .2)
        self.assertAlmostEqual(np.ptp(Cell("stack", 2, 298, .2).mesh()[0].max(axis=0)), 0.)

    def test_assignments(self):
        self.assertEqual(len(np.unique(PERMS, axis=0)), 100)
        np.testing.assert_array_equal(PERMS[0], np.arange(64))
        for i, row in enumerate(PERMS):
            np.testing.assert_array_equal(np.sort(row), np.arange(64))
            self.assertEqual(Cell("ti", 4, 773, .2, i).classes().tolist(), row.tolist())
            np.testing.assert_array_equal(np.bincount(Cell("classes", 4, 298, 1, i).classes()),
                                          population(True)[:, 0]*64)

    def test_weights(self):
        v = np.array([.1, .2, .2, .5])
        s = np.tile([1., 2., 4., 5.], (6, 1)).T
        a = stats(s, v, np.array([0, 0, 1, 2]), np.array([0, 1, 1]), {})
        self.assertAlmostEqual(a["stress"][2], 3.8)
        self.assertAlmostEqual(a["cov"][1, 4], v@(s[:, 0]-3.8)**2)
        self.assertGreater(a["class"]["within"][0, 0], a["grain"]["within"][0, 0])

    def test_superposition(self):
        solve = lambda e: independent(Cell("ortho", 1), e)[1]
        fields = [np.column_stack([np.ones(27), solve(e)]) for e in .001*np.eye(6)]
        mix = LOADS["MIX"]
        np.testing.assert_allclose(superpose(fields, mix)[:, 1:], solve(mix), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
