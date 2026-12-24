"""Fast BC and discrete virtual-work checks without a solver."""
from io import StringIO
import math
import unittest
from unittest.mock import patch

import pandas as pd
from readback import read_table

import numpy as np

from fields import _periodic, _plan, _projection, config, deck
from model import Cell, LOADS, tensor
from moments import quadrature


class MatchedFields(unittest.TestCase):
    def test_stress_difference_after_csv(self):
        data = StringIO("affine,periodic\n100.0,100.00000000000001\n")
        # Some pandas versions already default to round-trip conversion.
        with patch.object(pd, "read_csv", wraps=pd.read_csv) as reader:
            row = read_table(data).iloc[0]
        self.assertEqual(row.periodic - row.affine, math.ulp(100.0))
        self.assertEqual(reader.call_args.kwargs["float_precision"], "round_trip")

    def test_pairing(self):
        strain = LOADS["MIX"]
        for ratio in (.2, 1.):
            cell = Cell("ortho", 2, r=ratio)
            affine = deck(cell, strain, "affine")
            periodic = deck(cell, strain, "periodic")
            self.assertEqual(affine.partition("*Step,")[0], periodic.partition("*Equation\n")[0])
            self.assertEqual(config(cell, "affine"), config(cell, "periodic"))
            self.assertIn('factor_package = "mumps"', config(cell, "periodic"))
            self.assertEqual(periodic.split("*Boundary\n")[1].count("\n"), 13)
            self.assertEqual(len(_plan(cell).pairs), 5**3-4**3-3)
        with self.assertRaises(ValueError):
            deck(cell, strain, "natural")

    def test_images(self):
        cell = Cell("ortho", 2, r=.2)
        rows = []
        for p in _plan(cell).pairs:
            for k in range(3):
                rows.append([(p.node-1, k, 1.)]+[(n-1, k, -w) for n, w in p.parents])
        constraints = dict(multipliers=np.zeros(len(rows)), normalized_residual=0.,
                           force_recovery_error=0.)
        u = cell.mesh()[0] @ tensor(LOADS["MIX"], True)
        zero = np.zeros_like(u)

        def verify(actual):
            return _periodic(cell, rows, constraints, actual, zero, zero, u)

        self.assertEqual(verify(u)["jump_mm"], 0.)
        altered = u.copy()
        altered[-1, 0] += 1.e-7
        with self.assertRaises(AssertionError):
            verify(altered)
        constraints["multipliers"][2] = 1.
        with self.assertRaises(AssertionError):
            verify(u)
        constraints["multipliers"][2] = 0.
        rows[-1][0] = rows[2][0]
        with self.assertRaises(AssertionError):
            verify(u)

    def test_adjoint(self):
        cell = Cell("homogeneous", 1, r=.2)
        xyz, _, conn, _, edge = cell.mesh()
        strain = LOADS["MIX"]
        stress = np.array([48., -51., 12., 44., -32., 92.])
        u = xyz @ tensor(strain, True)
        fields = np.tile([quadrature(cell)[2], *strain, *stress], (len(conn)*8, 1))
        # Independent surface tractions integrated on bilinear faces.
        lengths = xyz.max(axis=0)
        f = np.zeros_like(u)
        for axis in range(3):
            normal = np.eye(3)[axis]
            area = np.prod(np.delete(edge, axis))
            for side, sign in ((0., -1), (lengths[axis], 1)):
                faces = conn[xyz[conn, axis] == side]
                np.add.at(f, faces, sign*area/4*tensor(stress)@normal)
        _projection(cell, fields, u, f, {})
        with self.assertRaises(ValueError):
            _projection(cell, fields, u, -f, {})
        fields[:, 4:7] *= .5
        with self.assertRaises(ValueError):
            _projection(cell, fields, u, f, {})


if __name__ == "__main__":
    unittest.main()
