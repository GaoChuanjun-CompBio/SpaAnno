"""Analytical checks that need no study data."""
import unittest
import numpy as np
from scipy import sparse
from spaanno.neighborhood import layout, local_graph, weighted_graph
from spaanno.annotation.matched import refine
from spaanno.annotation.transfer import features
from spaanno.enhancement.dual import fit, _channels
from spaanno.enhancement.residual import Recovery, _fixed, _Ridge


def points(kind="square", n=7):
    if kind == "hexagonal":
        return np.array([(i+.5*(j % 2), j*np.sqrt(3)/2) for j in range(n) for i in range(n)])
    return np.array([(i,j) for j in range(n) for i in range(n)],float)


class NeighborhoodTests(unittest.TestCase):
    def test_first_shell(self):
        for kind,k in [("hexagonal",6),("square",4)]:
            xy=points(kind)
            a,info=local_graph(xy)
            self.assertEqual(info["shape"],kind)
            self.assertEqual(a.getrow(24).nnz,k)
            np.testing.assert_allclose(a.getrow(24).data,1/k)
            np.testing.assert_allclose(a.sum(1),1.)

    def test_isometry_and_permutation(self):
        u=np.deg2rad(37.)
        rot=np.array([[np.cos(u),np.sin(u)],[-np.sin(u),np.cos(u)]])
        rng=np.random.default_rng(1)
        for xy in [points(),points("hexagonal"),rng.uniform(size=(36,2))]:
            a,info=local_graph(xy)
            order=rng.permutation(len(xy))
            b,diag=local_graph((xy[order]@rot)*7.4+12.)
            self.assertEqual(info["shape"],diag["shape"])
            np.testing.assert_allclose(b.toarray(),a[order][:,order].toarray(),atol=1.e-12)

    def test_isolation(self):
        xy=np.vstack((points(),[900,900]))
        a,_=local_graph(xy)
        self.assertEqual(a[-1,-1],1.)
        self.assertEqual(a.getrow(49).nnz,1)
        self.assertEqual(layout(np.zeros((1,2)))["shape"],"singleton")
        with self.assertRaises(ValueError):
            local_graph(np.array([[0,0],[0,0]],float))

    def test_boundary_weights(self):
        xy=points()
        p=np.zeros((len(xy),2))
        p[:,0]=xy[:,0]<3
        p[:,1]=1-p[:,0]
        graph,_=local_graph(xy)
        w=weighted_graph(graph,p,.45)
        self.assertLess(w[2,3],graph[2,3])
        result,info=refine(p,xy,None,True)
        np.testing.assert_allclose(result,p)
        np.testing.assert_allclose(result.sum(1),1.)

    def test_two_sections_no_cross_talk(self):
        xy=points()
        rng=np.random.default_rng(127)
        p=rng.dirichlet([1.,2.,3.],size=len(xy))
        x=np.tile(xy,(2,1))
        f=np.vstack((p,p[::-1]))
        s=np.repeat([0,1],len(p))
        for matched in (True,False):
            a,_=refine(p,xy,None,matched)
            b,notes=refine(f,x,s,matched)
            self.assertEqual(len(notes),2)
            np.testing.assert_allclose(b[:len(a)],a,rtol=0,atol=1.e-12)
            c,_=refine(f,None,None,matched)
            np.testing.assert_array_equal(c,f)

    def test_distances_tied_at_fifth(self):
        xy=points()
        tr=np.delete(np.arange(len(xy)),24)
        p=_fixed(xy,tr,np.array([24]),5)
        self.assertEqual(p.nnz,8)
        np.testing.assert_allclose(p[0,np.flatnonzero(np.isin(tr,[16,18,30,32]))].toarray(),p[0,16])
        # Identical expression vectors cannot be distinguished by their index.
        _,g,_=_channels(np.ones((49,4)),xy)
        self.assertEqual(g.getrow(3).nnz,48)
        self.assertEqual(g[3,3],0.)

    def test_mapping_and_prediction_invariants(self):
        rng=np.random.default_rng(91)
        for kind in ("square","hexagonal"):
            xy=points(kind)
            X=rng.poisson(2.,(len(xy),16))
            R=rng.poisson(1.,(8,16))
            Z=rng.poisson(1.,(8,5))
            y=rng.poisson(.3,(len(X),5))
            def trial(z):
                g=fit(X[z],R,xy[z])
                P,m=g.normalized()
                np.testing.assert_allclose(P.sum(1),1.,atol=1.e-10)
                self.assertTrue((P>=0.).all())
                np.testing.assert_allclose((P@Z)*m[:,None],g.scores()@Z,atol=1.e-10)
                arms={k:g.scores(k)@Z for k in ("learned","self")}
                i,j=np.flatnonzero(z%5!=0),np.flatnonzero(z%5==0)
                a=Recovery(X[z],xy[z]).predict(i,j,y[z[i]],arms)
                return a.prediction[np.argsort(z[j])]
            ref=trial(np.arange(len(xy)))
            np.testing.assert_allclose(ref,trial(rng.permutation(len(xy))),atol=2.e-10,rtol=0)

    def test_square_transfer_features(self):
        xy=points()
        axis=[f's:{int(i)}:{int(j)}' for i,j in xy]
        feats=features(np.ones((len(xy),6)),axis,"local")
        self.assertEqual(feats[24,-3],1.)
        self.assertEqual(feats[0,-3],3./8.)
        self.assertAlmostEqual(feats[24,-2],(1+np.sqrt(2))/2,places=6)

    def test_press_matches_explicit_omission(self):
        rng=np.random.default_rng(51)
        for n,p in [(7,10),(12,5)]:
            x=rng.normal(size=(n+2,p))
            y=rng.normal(size=(n,3))
            r=_Ridge(x,np.arange(n),np.arange(n,n+2))
            pred,press=r.apply(y)
            tau=.75*np.square(x[:n]-x[:n].mean(0)).sum()/n
            def direct(ix,z):
                q=x[ix]-x[ix].mean(0)
                b=np.linalg.solve(q.T@q+tau*np.eye(p),q.T@(y[ix]-y[ix].mean(0)))
                return y[ix].mean(0)+(z-x[ix].mean(0))@b
            np.testing.assert_allclose(pred,direct(np.arange(n),x[n:]),atol=1.e-11)
            for j in range(n):
                np.testing.assert_allclose(press[j],y[j]-direct(np.delete(np.arange(n),j),x[j]),atol=1.e-11)


if __name__=="__main__":
    unittest.main()

