"""Geometry, target isolation, fallback, and accelerator compatibility."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from spaanno.neighborhood import local_graph
from spaanno.enhancement import regional, dual, adaptive, accelerator


def sample(hexagon=False):
    rng = np.random.default_rng(7459)
    xy = np.column_stack(np.unravel_index(np.arange(143), (13,11))).astype(float)
    labels = np.floor(xy[:,0]/4.).astype(int)
    if hexagon:
        xy[:,0] += .5*(xy[:,1]%2)
        xy[:,1] *= np.sqrt(.75)
    x = np.zeros((len(xy), 24))
    for q in range(4):
        use = labels == q
        x[use, 4*q:4*q+4] = rng.poisson(6., (use.sum(),4))
    ref = rng.poisson(.4,(20,x.shape[1])).astype(float)
    ref[:,18:] += 7.
    y = rng.poisson(2.,(len(x),5)).astype(float)
    y[:,1] += labels**2
    return x,xy,ref,y,rng.poisson(2.,(len(ref),5)).astype(float)


def getplan(x, xy, ref, r, backend="cpu"):
    model = dual.fit(x, ref, xy, backend=backend)
    proj = {arm:model.scores(arm) @ r for arm in ('learned','self')}
    return adaptive.Recovery(x,xy,model),proj


class TestRegional(unittest.TestCase):
    def test_active_and_solve(self):
        x,xy,ref,y,r = sample()
        rec,p = getplan(x,xy,ref,r)
        region = rec.conditions.region
        self.assertEqual(region.reason, 'available')
        i = np.arange(101)
        j = np.arange(101,len(x))
        d = adaptive.observed(rec.physical.plan,i,j,y[i])
        self.assertGreater(region.fraction(i),0.)
        self.assertEqual(region.fraction(i[:x.shape[1]]),0.)
        a = rec.conditions.estimate(rec.anchor,d,p['learned'],p['self'],rec.conditions.expression)
        ans = rec.predict(i,j,y[i],p)
        tr = region.design[i]
        te = region.design[j]-tr.mean(0)
        tr = tr-tr.mean(0)
        mat = tr.T@tr
        reg = 3.*np.trace(mat)/len(tr)+1.e-9
        betas = np.linalg.solve(mat+reg*np.eye(mat.shape[0]),tr.T@a.residual)
        self.assertEqual(region.fraction(i),1.)
        b = rec.conditions.estimate(rec.physical,d,p['learned'],p['self'],rec.conditions.spatial)
        local = a.predicted + ans.comparison['dual_fraction_by_spot'][:,None]*(b.predicted-a.predicted)
        # Derive the dense reference independently from raw Euclidean distances.
        dist = np.sum((xy[:,None]-xy[None,:])**2,axis=2)
        K = np.exp(-dist/18.)*(dist<=7.5**2)
        K /= K.sum(1)[:,None]
        B = K[np.ix_(j,i)]
        T = K[np.ix_(j,j)]
        T /= T.sum(1)[:,None]
        broad = a.predicted + .5*te@betas
        detail = local-broad
        check = broad+.5*B@(a.residual-.5*tr@betas)+np.sqrt(B.sum(1)[:,None])*(detail-T@detail)
        np.testing.assert_allclose(ans.prediction,np.maximum(0.,check),atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(ans.comparison['detail_weight_by_spot'],np.sqrt(B.sum(1)),atol=1.e-12)
        self.assertGreaterEqual(ans.summary['dual_fraction'],0.)
        self.assertEqual(ans.summary['regional_fraction'],1.)

    def test_independent_of_held_values_order_and_neighbors_outside_test_batch(self):
        x,xy,ref,y,r = sample(True)
        rec,p = getplan(x,xy,ref,r)
        self.assertEqual(rec.conditions.region.reason,'available')
        i,j = np.arange(90), np.arange(99,142)
        a = rec.predict(i,j,y[i],p)
        y[j] = 12345.
        b = rec.predict(i[::-1],j[::-1],y[i[::-1]],p)
        c = rec.predict(i,j[:4],y[i],p)
        np.testing.assert_allclose(a.prediction,b.prediction[::-1],atol=2.e-10,rtol=0)
        np.testing.assert_allclose(a.prediction[:4],c.prediction,atol=2.e-10,rtol=0)

    def test_rigid_transformation_and_units(self):
        x,xy,ref,y,r = sample(True)
        a,p = getplan(x,xy,ref,r)
        loc = 1.e-3*xy@np.array([[.6,.8],[-.8,.6]]) + [.1,-.3]
        b,q = getplan(x,loc,ref,r)
        first = a.conditions.region
        second = b.conditions.region
        self.assertEqual(first.support, second.support)
        self.assertGreater(first.support,first.n_features)
        np.testing.assert_allclose(first.design,second.design,atol=1.e-11,rtol=0.)

    def test_sparse_linear_and_no_structure(self):
        x,xy,ref,y,r = sample()
        line = np.column_stack((np.arange(len(x)),np.zeros(len(x))))
        graph = local_graph(line,radius=2.25)[0]
        m = SimpleNamespace(coordinates=line,mismatch=1.,density=0.,spatial_graph=graph)
        reg = regional.RegionalField(x,m)
        self.assertEqual(reg.reason,'too_few_planar_sites')
        o = np.zeros((10,2))
        self.assertIs(o,reg.apply(SimpleNamespace(train=np.arange(51)),None,o))
        reg = regional.RegionalField(np.ones_like(x),m)
        self.assertEqual(reg.reason,'no_profile_gain')
        m.density=1.
        self.assertEqual(regional.RegionalField(x,m).reason,'small_mismatch_or_dense')

    def test_ignore_disconnected_detail(self):
        from scipy.sparse import eye
        x,xy,ref,y,r = sample()
        rec,p = getplan(x,xy,ref,r)
        reg = rec.conditions.region
        i,j = np.arange(101),np.arange(101,len(xy))
        a = np.ones_like(y[j])
        expected = regional._field(reg.design,i,j,y[i])[1]+a
        for u in [np.zeros_like(a),5.*a]:
            pred = regional._regional_update(reg.design,eye(len(xy),format="csr"),i,j,y[i],a,u)
            np.testing.assert_allclose(pred,expected,atol=1.e-12)

    def test_many_queries_equal_one_block(self):
        x,xy,ref,y,r = sample()
        rec,proj = getplan(x,xy,ref,r)
        i,j = np.arange(81), np.arange(81,len(x))
        ref_output = rec.predict(i,j,y[i],proj)
        for part in np.array_split(j[::-1],4):
            sub = rec.predict(i,part,y[i],proj)
            np.testing.assert_allclose(sub.prediction,ref_output.prediction[part-81],rtol=0.,atol=1.e-12)
            np.testing.assert_array_equal(sub.degree,ref_output.degree[part-81])

    def test_no_silent_detail_when_ineligible(self):
        x,xy,ref,y,r = sample()
        rec,proj = getplan(x,xy,ref,r)
        i,j=np.arange(15),np.arange(15,26)
        pred=rec.predict(i,j,y[i],proj)
        self.assertEqual(pred.summary['regional_fraction'],0.)
        np.testing.assert_array_equal(pred.comparison['detail_weight_by_spot'],np.zeros(len(j)))

    def test_fractional_gate(self):
        x,xy,ref,y,r = sample()
        m = SimpleNamespace(coordinates=xy,mismatch=.7,density=.3,spatial_graph=local_graph(xy,2.25)[0])
        reg = regional.RegionalField(x,m)
        idx = np.arange(90)
        self.assertAlmostEqual(reg.fraction(idx),.4)
        base = np.full((3,2),5.)
        anchor = SimpleNamespace(predicted=np.ones((3,2)),residual=np.zeros((90,2)))
        data = SimpleNamespace(train=idx,test=np.arange(100,103))
        ans = reg.apply(data,anchor,base)
        np.testing.assert_allclose(ans,3.4)

    def test_backend_support_and_fallback(self):
        x,xy,ref,y,r = sample()
        run1,p = getplan(x,xy,ref,r)
        run2,q = getplan(x,xy,ref,r,'fast-cpu')
        i,j = np.arange(90),np.arange(90,110)
        np.testing.assert_allclose(run1.predict(i,j,y[i],p).prediction,
                                   run2.predict(i,j,y[i],q).prediction,atol=1.e-9,rtol=1.e-9)
        ref[0]=0.
        a = dual.fit(x,ref,xy)
        b = dual.fit(x,ref,xy,backend='fast-cpu')
        self.assertIn('cpu_empty_reference_row',b.solver_path)
        np.testing.assert_array_equal(a.components,b.components)
        with self.assertRaises(ValueError):
            dual.fit(x,ref,xy,backend='nonexistent')
        with patch('torch.cuda.is_available',return_value=False):
            with self.assertRaises(RuntimeError):
                accelerator.check('cuda')

