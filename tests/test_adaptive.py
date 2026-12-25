"""Small, offline invariants for the public CLI's model components."""
import unittest
from dataclasses import replace

import numpy as np
from scipy import sparse

from spaanno.neighborhood import local_graph
from spaanno.annotation.fusion import Estimates, predict
from spaanno.enhancement import dual, context
from spaanno.enhancement.lag import routes, visible_lag
from spaanno.enhancement.residual import Recovery


def composition(x):
    return x / x.sum(-1, keepdims=True)


def grid(n):
    return np.array([(i % n, i // n) for i in range(n * n)], float)


class GraphChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(811)
        self.x = rng.poisson(3., (36, 14))
        self.xy = grid(6)
        self.r = rng.poisson(1., (12, 14))
        self.y = rng.poisson(1., (36, 4)).astype(float)
        self.v = rng.poisson(1., (12, 4))
        self.model = dual.fit(self.x, self.r, self.xy)

    def test_continuous_exposure_and_normalization(self):
        for diff in (0., .15, .20, .25, .30, .65):
            m = replace(self.model, gap=diff)
            for arm in ('self','expression','learned','spatial','fixed50'):
                w = m.exposure(arm)
                self.assertTrue(np.all((w >= .7-1.e-12) & (w <= 1.3+1.e-12)))
                np.testing.assert_allclose(m.scores(arm),m.scores(arm,adjust_load=False)*w[:,None])
            p, s = m.normalized()
            np.testing.assert_allclose(p.sum(1),1.,atol=1.e-12)
            np.testing.assert_allclose(s[:,None]*(p@self.v),m.scores()@self.v,atol=1.e-10)

    def test_visible_rows_only(self):
        m = self.model
        train=np.arange(0,18)
        test=np.arange(25,36)
        a=np.zeros((36,36))
        a[train[1:],train[:-1]]=1.
        a[test,19]=1.
        a[30,1]=1.
        b=visible_lag(sparse.csr_matrix(a),train,test)
        self.assertEqual(b.query_graph.shape, (11,18))
        self.assertEqual(b.query_graph.nnz, 1)
        self.assertEqual(np.count_nonzero(b.coverage), 1)
        for arm in ('expression','expression_matched','spatial','learned','fixed50'):
            A=routes(m,arm)
            np.testing.assert_allclose(A.diagonal(),0.)
            t=visible_lag(A,train,test)
            np.testing.assert_allclose(t.train_graph.diagonal(),0.)
            self.assertTrue(np.all(t.coverage<=1.))
        self.assertIsNone(routes(m,'self'))

    def test_conditional_correction_and_permutation(self):
        def run(order):
            m=dual.fit(self.x[order],self.r,self.xy[order])
            train=np.flatnonzero(order%4!=0)
            test=np.flatnonzero(order%4==0)
            P={key:m.scores(key)@self.v for key in ('learned','self')}
            r=Recovery(self.x[order],self.xy[order],m)
            pred=r.predict(train,test,self.y[order[train]],P,compare=True)
            off=Recovery(self.x[order],self.xy[order],m,extra_lag=False)
            np.testing.assert_allclose(off.predict(train,test,self.y[order[train]],P).prediction,
                                       pred.comparison['no_extra_lag'],rtol=0,atol=1.e-9)
            return pred.prediction[np.argsort(order[test])]
        a=run(np.arange(36))
        b=run(np.random.default_rng(37).permutation(36))
        self.assertTrue(np.isfinite(a).all() and (a>=0.).all())
        np.testing.assert_allclose(a,b,atol=1.e-7,rtol=0)

    def test_large_section_factorization(self):
        xy=grid(40)
        A=local_graph(xy,2.25)[0]
        z=context._basis(A,xy)
        self.assertEqual(z.shape,(1600,192))
        self.assertTrue(np.isfinite(z).all())
        self.assertAlmostEqual(np.square(z).sum()/1600,1.,places=9)
        q=np.random.default_rng(10).normal(size=(len(xy),4))
        f=context._basis(A,xy,interaction=q)
        self.assertEqual(f.shape,(1600,192))
        self.assertTrue(np.isfinite(f).all())


class FusionChecks(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(87)
        self.h=composition(rng.random((5,31,7)))
        self.anchor=composition(rng.random((31,7)))
        self.ridge=composition(rng.random((31,7)))

    def estimate(self, size=15):
        return Estimates(self.h,self.ridge,{'A':[size]*3,'B':[size]*3},np.full((31,1),size),1.)

    def test_dense_and_sparse_limits(self):
        for m in [5,20,30,40,90]:
            e=self.estimate(m)
            y,record=predict(e,self.anchor,soften=False)
            d=record['dense_pool_fraction']
            self.assertAlmostEqual(d,np.clip(m/20.-1.,0.,1.))
            a=predict(e,self.anchor,pooling='root',soften=False)[0]
            b=predict(e,self.anchor,pooling='linear',soften=False)[0]
            np.testing.assert_allclose(y,(1.-d)*a+d*b)
            for key in ['','dense_']:
                self.assertLessEqual(max(record[key+'reference_weight_by_column']),.35)
                self.assertLessEqual(max(record[key+'donor_ridge_weight_by_column']),.25)
            np.testing.assert_allclose(y.sum(1),1.)

    def test_removal_has_no_indirect_path(self):
        for size in [8,30,60]:
            e=self.estimate(size)
            p=predict(e,self.anchor,use_reference=False)[0]
            q=predict(e,None,use_reference=False)[0]
            np.testing.assert_array_equal(p,q)
            p=predict(e,self.anchor,use_ridge=False)[0]
            q=predict(replace(e,ridge=np.zeros_like(e.ridge)),self.anchor,use_ridge=False)[0]
            np.testing.assert_array_equal(p,q)
            both,record=predict(e,None,use_reference=False,use_ridge=False,soften=False)
            np.testing.assert_allclose(both,self.h.mean(0),atol=1.e-12)
            self.assertEqual(sum(record['dense_reference_weight_by_column']),0.)
            self.assertEqual(sum(record['dense_donor_ridge_weight_by_column']),0.)

    def test_invalid_weights_and_types(self):
        for kw in [{'fixed_ridge':.5},{'fixed_reference':.5},{'min_dense_weight':.5},{'pooling':'unknown'}]:
            with self.assertRaises(ValueError):predict(self.estimate(),self.anchor,**kw)
        with self.assertRaises(ValueError):predict(self.estimate(),self.anchor[:,:3])
        with self.assertRaises(ValueError):predict(self.estimate(0),self.anchor)


if __name__=='__main__':
    unittest.main()
