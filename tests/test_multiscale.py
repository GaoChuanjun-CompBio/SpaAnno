"""Numerical checks of multi-scale propagation and local coherence."""
from dataclasses import replace
import unittest
import numpy as np
from scipy import sparse
from spaanno.enhancement import dual, adaptive

class MultiScale(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(319)
        self.r = rng.poisson(2.,(26,20)).astype(float)
        self.xy = np.column_stack(np.unravel_index(np.arange(64),(8,8))).astype(float)
        self.x = rng.poisson(1.,(64,20)).astype(float)
        self.x[:32,:10] += 13.
        self.x[32:,10:] += 13.
        self.m = dual.fit(self.x, self.r, self.xy)

    def test_diffusion(self):
        g = self.m.spatial_graph
        y = dual._diffuse(g, self.x, 4)
        half = (np.eye(64)+g.toarray())/2.
        np.testing.assert_allclose(y,np.linalg.matrix_power(half,3)@g.toarray()@self.x,atol=1.e-12)
        np.testing.assert_allclose(dual._diffuse(g,np.ones((64,3)),12),1.)

    def test_spatial_order_supports_coherence(self):
        m = self.m
        perm = np.random.default_rng(912).permutation(64)
        reverse = dual.fit(self.x, self.r, self.xy[perm])
        self.assertGreater(m.coherence.mean(),reverse.coherence.mean())
        self.assertTrue(np.all((m.alpha>=0.) & (m.alpha<=m.coherence)))
        np.testing.assert_allclose(reverse.exposure(),m.exposure())

    def test_separate_components(self):
        m = self.m
        x = m.components[0]
        f = dual._multiscale(x,m.spatial_graph,m.boundary_graph,0.)
        np.testing.assert_allclose(f,dual._spatial_message(x,m.boundary_graph))
        full = dual._multiscale(x,m.spatial_graph,m.boundary_graph,1.)
        np.testing.assert_allclose(full,dual._diffuse(m.spatial_graph,x,12))
        links = sparse.block_diag([m.spatial_graph,m.spatial_graph],format='csr')
        v = np.r_[np.ones((64,1)),np.zeros((64,1))]
        np.testing.assert_allclose(dual._diffuse(links,v,12),v)

    def test_order_invariance(self):
        p = np.random.default_rng(625).permutation(len(self.x))
        shuffled = dual.fit(self.x[p],self.r,self.xy[p])
        np.testing.assert_allclose(shuffled.scores(),self.m.scores()[p],atol=1.e-10)
        np.testing.assert_allclose(shuffled.alpha,self.m.alpha[p],atol=1.e-10)

    def test_identity_fallback(self):
        ident = sparse.eye(len(self.x),format='csr')
        np.testing.assert_array_equal(dual._coherence(self.x,self.r,ident),0.)

    def test_altered_boundary_only_changes_physical_channel(self):
        actual = adaptive.Recovery(self.x,self.xy,self.m)
        replace_graph = replace(self.m,boundary_graph=self.m.profile_graph)
        alt = adaptive.Recovery(self.x,self.xy,replace_graph)
        np.testing.assert_allclose(actual.anchor.adjusted,alt.anchor.adjusted)
        self.assertGreater(np.linalg.norm(actual.physical.adjusted-alt.physical.adjusted),.01)
