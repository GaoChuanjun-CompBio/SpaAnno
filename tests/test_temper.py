"""Structural invariants of the physical-graph update."""
import unittest
import numpy as np
from scipy import sparse
from spaanno.enhancement import dual


class TemperTests(unittest.TestCase):
    def setUp(self):
        self.graph = sparse.csr_matrix([[0.,1.,0.],[1.,0.,0.],[0.,0.,1.]])
        self.a = np.array([[4.,1.,0.],[0.,0.,0.],[9.,1.,0.]])

    def test_preserves_total_and_support(self):
        b = dual._temper_spatial(self.a, self.graph)
        np.testing.assert_allclose(b.sum(axis=1), self.a.sum(axis=1))
        np.testing.assert_array_equal(b>0, self.a>0)
        np.testing.assert_allclose(b[0], [10./3.,5./3.,0.])

    def test_isolated_and_scaled(self):
        b = dual._temper_spatial(self.a, self.graph)
        np.testing.assert_array_equal(self.a[2], b[2])
        np.testing.assert_allclose(dual._temper_spatial(self.a*7., self.graph), 7.*b)

    def test_weights_leave_composition_unchanged_if_uniform(self):
        a = np.ones_like(self.a)
        np.testing.assert_allclose(dual._temper_spatial(a, self.graph), a)
