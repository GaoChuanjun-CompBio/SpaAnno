"""Numerical, masking and input-contract tests with synthetic count matrices."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from spaanno.enhancement.workflow import enhance
from spaanno.annotation.inputs import read_counts, Counts
from spaanno.annotation.external import panel, optional_locations
from spaanno.annotation.matched import profile_regression, mixtures
from spaanno.annotation.donors import training_grids
from spaanno.enhancement.residual import Recovery


def fixture():
    rng=np.random.default_rng(163)
    columns=pd.Index([f"g{j}" for j in range(15)])
    r=ad.AnnData(sparse.csr_matrix(rng.poisson(3,(30,15))),
                 obs=pd.DataFrame({"cell_type":np.repeat(["a","b","c"],10)},index=[f"c{i}" for i in range(30)]),
                 var=pd.DataFrame(index=columns))
    s=ad.AnnData(sparse.csr_matrix(rng.poisson(9,(36,14))),
                 obs=pd.DataFrame({"cells":rng.integers(2,6,36),"fold":np.arange(36)%5,"section":np.repeat(["one","two"],18)},
                                  index=[f"p{i}" for i in range(36)]),var=pd.DataFrame(index=columns[:-1]))
    s.obsm["spatial"]=np.array([[i%6,(i//6)%3] for i in range(36)],float)
    return r,s


KW=dict(fit_genes=[f"g{i}" for i in range(10)],genes=["g10","g11","g12","g13","g14"],
        cells_per_spot_key="cells",fold_key="fold",section_key="section")


class IntegrationTests(unittest.TestCase):
    def test_hidden_values_and_occupancy_are_excluded(self):
        ref,q=fixture()
        a=enhance(ref,q,**KW)
        xx=q.X.toarray()
        held=q.obs.fold.to_numpy()==0
        xx[held,10:]=500000
        other=q.copy()
        other.X=sparse.csr_matrix(xx)
        other.obs.loc[held,"cells"]=5000
        b=enhance(ref,other,**KW)
        np.testing.assert_array_equal(a.X[held],b.X[held])
        np.testing.assert_array_equal(a.layers['reference_baseline'],b.layers['reference_baseline'])
        self.assertTrue(np.any(a.X[~held]!=b.X[~held]))
        self.assertTrue((a.X>=0).all())
        self.assertFalse(a.var.used_for_mapping.any())

    def test_section_isolation(self):
        ref,q=fixture()
        a=enhance(ref,q,**KW)
        xx=q.X.toarray()
        xx[18:]*=100
        q.X=sparse.csr_matrix(xx)
        b=enhance(ref,q,**KW)
        np.testing.assert_allclose(a.X[:18],b.X[:18],atol=1.e-12)
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            enhance(ref,q,**dict(KW,section_key=None))

    def test_mapping_formula_and_missing_gene(self):
        r,q=fixture()
        out=enhance(r,q,**KW)
        rows=out.uns['reference_cell_ids']
        w=out.obsm["spot_to_reference"]
        p=out.obs["reference_scale"].to_numpy()
        ref=r[rows,out.var_names].X.toarray()
        np.testing.assert_allclose(w.sum(1),1.,atol=1.e-12)
        np.testing.assert_allclose(p[:,None]*(w@ref),out.layers["reference_baseline"],atol=1.e-12)
        self.assertEqual(out.var.loc["g14","source"],"reference_projection")
        np.testing.assert_array_equal(out.X[:,-1],out.layers['reference_baseline'][:,-1])
        qq=q[:,KW["fit_genes"]].copy()
        pred=enhance(r,qq,fit_genes=KW["fit_genes"],genes=KW["genes"],section_key="section",projection_only=True)
        np.testing.assert_allclose(out.layers["reference_baseline"],pred.X)
        self.assertFalse(pred.obs.n_residual_neighbors.any())

    def test_defaults_are_permutation_stable_and_preserve_zero(self):
        r,q=fixture()
        v=q.X.toarray()
        v[1,11]=0
        q.X=sparse.csr_matrix(v)
        opt=dict(cells_per_spot_key="cells",section_key="section",genes=KW["genes"])
        out=enhance(r,q,**opt)
        ix=np.random.default_rng(83).permutation(len(q))
        shuffled=enhance(r,q[ix,:].copy()[:,list(reversed(q.var_names))].copy(),**opt)
        np.testing.assert_allclose(shuffled.X,out.X[ix],atol=2.e-10,rtol=0)
        np.testing.assert_array_equal(shuffled.obs.reconstruction_fold,out.obs.reconstruction_fold.to_numpy()[ix])
        self.assertFalse(out.var.used_for_mapping.any())
        self.assertEqual(out.var.loc["g11","source"],"reference_and_neighbors")
        self.assertEqual(q.X[1,11],0)

    def test_fold_without_visible_targets(self):
        r,q=fixture()
        q.obs["fold"]="single"
        out=enhance(r,q,**KW)
        np.testing.assert_array_equal(out.X,out.layers["reference_baseline"])
        self.assertTrue((out.var.source=="reference_projection").all())

    def test_small_section(self):
        plan=Recovery(np.ones((3,2)),np.array([[0,0],[1,0],[0,1]]))
        a=plan.predict([0],[2,1],np.array([[3.]]),{"learned":np.ones((3,1))})
        np.testing.assert_allclose(a.prediction,3.)
        self.assertEqual(a.summary['mode'],'small_section')
        with self.assertRaises(ValueError):
            plan.predict([0],[0],np.ones((1,1)),{"learned":np.ones((3,1))})

    def test_invalid_units_and_features(self):
        r,q=fixture()
        with self.assertRaises(ValueError):
            enhance(r,q)
        with self.assertRaises(ValueError):
            enhance(r,q,**KW,per_cell=True)
        with self.assertRaises(ValueError):
            enhance(r,q,**dict(KW,genes=["g0"]))
        q.obs["cells"]=np.nan
        with self.assertRaises(ValueError):
            enhance(r,q,**KW)
        r.X=r.X.astype(float)*.5
        with self.assertRaises(ValueError):
            enhance(r,q,**KW)

    def test_reference_alignment_readback(self):
        r,q=fixture()
        with tempfile.TemporaryDirectory() as t:
            a,b=Path(t)/'r.h5ad',Path(t)/'q.h5ad'
            r.write_h5ad(a)
            q.obs['cell_type']="do_not_read"
            q.write_h5ad(b)
            ref=read_counts(a,"X","cell_type")
            data=read_counts(b,"X")
            self.assertIsNone(data.labels)
            xy,sec=optional_locations(b,"section",len(q))
            np.testing.assert_array_equal(xy,q.obsm['spatial'])
            np.testing.assert_array_equal(sec,q.obs.section.to_numpy())
            R,Q,g,sel,pop,gap,matched=panel(ref,data)
            self.assertTrue(matched)
            self.assertEqual(R.shape,(30,14))
            self.assertEqual(Q.shape,(36,14))
            self.assertEqual(pop,{"a":10,"b":10,"c":10})
            self.assertLessEqual(gap,.15)

    def test_shifted_route_and_ambiguous_ids(self):
        ids=pd.Index(["g0","g1","g2"])
        r=Counts(sparse.csr_matrix([[20,1,1],[10,2,1]]*30),pd.Index([f"a{i}" for i in range(60)]),
                 ids,np.tile(["A","B"],30))
        q=Counts(sparse.csr_matrix([[1,2,17],[1,1,12]]),pd.Index(["u","v"]),ids)
        _,_,_,_,_,gap,compatible=panel(r,q)
        self.assertGreater(gap,.15)
        self.assertFalse(compatible)
        q.genes=pd.Index(["g1","G1","g2"])
        with self.assertRaises(ValueError):
            panel(r,q)

    def test_measured_per_cell(self):
        r,q=fixture()
        corrected=enhance(r,q,**KW)
        q.obs["cells"]=1
        one=enhance(r,q,**KW)
        opt=KW.copy()
        del opt['cells_per_spot_key']
        per=enhance(r,q,per_cell=True,**opt)
        np.testing.assert_array_equal(one.X,per.X)
        self.assertTrue(np.any(one.X!=corrected.X))

    def test_fraction_inputs_and_noise_recipe(self):
        rng=np.random.default_rng(14)
        for n,p in [(20,6),(12,18)]:
            r=rng.poisson(4.,size=(n,p)).astype("f4")
            q=rng.poisson(12.,size=(18,p)).astype("f4")
            lab=np.tile(["a","b"],n//2)
            for c in (True,False):
                y=profile_regression(r,lab,q,variance=c)
                np.testing.assert_allclose(y.sum(1),1.)
                self.assertTrue(np.min(y)>=0.)
            for rec in ("counts","dense","noise"):
                X,Y=mixtures(r,lab,q,rec,123,n=128)
                np.testing.assert_allclose(Y.sum(1),1.)
                self.assertTrue(np.min(Y)>=0.)
                self.assertEqual(X.shape,(128,p))

    def test_training_labels_aggregated_with_other(self):
        mat=sparse.csr_matrix(np.ones((10,4)))
        lab=np.array(["A","A","A","B","C"]*2)
        sec=np.repeat(["a","b"],5)
        xs,a,p,n=training_grids(mat,np.zeros((10,2)),sec,lab,["A","B"],1.,(0.,0.))
        self.assertEqual(len(a),2)
        np.testing.assert_array_equal(n,[5,5])
        np.testing.assert_allclose(p,np.array([[.6,.2,.2]]*2))


if __name__=="__main__":
    unittest.main()

