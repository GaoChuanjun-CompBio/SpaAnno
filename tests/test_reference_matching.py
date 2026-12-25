"""In-memory diagnostics for the external-reference matching rule."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from spaanno.annotation import external as ext
from spaanno.annotation.inputs import Counts
from spaanno.annotation.matching import choose_match, _matching_weight


def sample(sizes=(40, 40, 40), x=(90, 5, 5), offset=False):
    # Three abstract molecular profiles. No biological hold-out annotations.
    means = np.ones((3, 24), int)
    for j in range(3):
        means[j, j::3] = 15
    types = np.repeat(['x', 'y', 'z'], sizes)
    ref = np.repeat(means, sizes, axis=0)
    if offset:
        query = np.tile(np.array(x) @ means, (12, 1))
        query[:, ::2] *= 12
    else:
        query = np.tile(np.array(x) @ means, (12, 1))
    return sparse.csr_matrix(ref), types, sparse.csr_matrix(query), np.array(sizes)


def decision(data):
    r, labels, q, prior = data
    gap = ext.marginal_gap(r, q)
    w, info = choose_match(r, labels, q, gap, prior)
    assert info['matched_weight'] == w
    assert np.isfinite(w) and 0 <= w <= 1
    return w, info


def pair(data):
    r, names, q, _ = data
    genes = pd.Index(['g%02d' % i for i in range(r.shape[1])])
    return (Counts(r, pd.Index(['r%d' % i for i in range(len(names))]), genes, names),
            Counts(q, pd.Index(['s%d' % i for i in range(q.shape[0])]), genes))


class ReferenceMatchingTests(unittest.TestCase):
    def test_matched(self):
        w, _ = decision(sample(x=(1, 1, 1)))
        self.assertEqual(w, 1.)

    def test_ratio_change(self):
        w, info = decision(sample(x=(65, 22, 13)))
        self.assertGreater(info['raw_gap'], .15)
        self.assertGreater(w, .50)

    def test_gene_specific_bias(self):
        w, _ = decision(sample(x=(1, 1, 1), offset=True))
        self.assertLess(w, .10)

    def test_row_order(self):
        r, labels, q, prior = sample(x=(52, 25, 23))
        z = np.random.default_rng(11).permutation(r.shape[0])
        x, _ = decision((r, labels, q, prior))
        y, _ = decision((r[z], labels[z], q[::-1], prior))
        self.assertAlmostEqual(x, y, 10)

    def test_scaled_query(self):
        r, labels, q, n = sample(x=(57, 22, 21))
        self.assertAlmostEqual(decision((r, labels, q, n))[0],
                               decision((r, labels, 3*q, n))[0], 9)

    def test_duplicate_profiles(self):
        r, labels, q, prior = sample(offset=True)
        r = sparse.csr_matrix(np.ones(r.shape, int))
        w, _ = decision((r, labels, q, prior))
        self.assertTrue(np.isfinite(w))

    def test_low_support(self):
        ref, query = pair(sample((50, 40, 8), x=(3, 2, 1), offset=True))
        def component(r, q, genes, labels, target, prior, gap, match, xy, sec, seed, mode, minsize):
            self.assertEqual(minsize, 8)
            self.assertEqual(set(labels), set(['x', 'y', 'z']))
            self.assertEqual(len(prior), 3)
            p = np.tile(prior / prior.sum(), (len(target.rows), 1))
            return p, {'reference_fit': 'matched' if match else 'shifted', 'geometry': []}
        with patch.object(ext, '_component', component):
            out, info = ext.predict_external(ref, query)
        self.assertEqual(list(out), ['x','y','z'])
        self.assertEqual(info['reference_matching']['low_support_types'], 1)
        self.assertEqual(list(ext.panel(ref, query)[4]), ['x','y'])

    def test_low_count_fallback(self):
        w, _ = decision(sample((12, 18, 9), offset=True))
        self.assertEqual(w, 1.)

    def test_same_axes_and_mixing(self):
        ref, query = pair(sample())
        def component(r, q, genes, labels, target, prior, gap, match, *args):
            p = np.array([.5,.5,0.]) if match else np.array([.2,.3,.5])
            key = 'matched' if match else 'shifted'
            return np.tile(p,(len(target.rows),1)), dict(geometry=[],reference_fit=key)
        for w in [0., .25, 1.]:
            with patch.object(ext, '_component', side_effect=component) as f, \
                 patch.object(ext,'choose_match',return_value=(w,{'matched_weight':w})):
                out, _ = ext.predict_external(ref,query)
                self.assertEqual(f.call_count, 2 if 0 < w < 1 else 1)
                np.testing.assert_allclose(out.iloc[0], [w*.3+.2, w*.2+.3, (1.-w)*.5])
                self.assertTrue(out.index.equals(query.rows))

    def test_thresholds(self):
        eps = 1.e-9
        for distance in (.10, .15, .20):
            for residual in (.01,.12,.18,.31):
                wl = _matching_weight(distance-eps, residual)[1]
                wr = _matching_weight(distance+eps, residual)[1]
                self.assertAlmostEqual(wl, wr, 6)
        self.assertEqual(_matching_weight(.15,.15)[1], 1.)
        self.assertAlmostEqual(_matching_weight(.175,.18)[1], .5)
        self.assertEqual(_matching_weight(.25,.24)[1], 0.)
        self.assertEqual(_matching_weight(.23,.01)[1], 1.)

    def test_weight_monotonic(self):
        for r in (.05, .19, .35):
            w = [_matching_weight(x, r)[1] for x in np.linspace(.01, .99, 110)]
            self.assertLessEqual(float(np.max(np.diff(w))), 1.e-12)

    def test_nonfinite_distance(self):
        r, t, q, n = sample()
        for gap in (-.01, 1.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                choose_match(r,t,q,gap,n)

    def test_unaligned_input(self):
        r,t,q,n=sample()
        with self.assertRaises(ValueError):
            choose_match(r,t,q[:,1:],.3,n)

    def test_invalid_selector(self):
        with self.assertRaises(ValueError):
            ext.predict_external(*pair(sample()), reference_matching='autoX')

    def test_legacy_selector(self):
        data = sample(x=(75,15,10))
        ref, query = pair(data)
        self.assertGreater(ext.marginal_gap(ref.matrix,query.matrix), .15)
        with patch.object(ext,'choose_match',side_effect=AssertionError), \
             patch.object(ext,'_component',return_value=(np.ones((12,3))/3.,{'reference_fit':'shifted'})):
            _, info = ext.predict_external(ref, query, reference_matching='legacy')
        self.assertEqual(info['reference_matching']['matched_weight'], 0.)

if __name__ == '__main__':
    unittest.main()

