"""Exact identities with shuffled, incomplete requests and nonzero buffers."""
import unittest
import numpy as np
from scipy import sparse
from spaanno import devices
from spaanno.enhancement.gpu_solver import Bank
from spaanno.enhancement.calibration import Solver


class HardwareRidge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d=devices.inspect_devices()
        cls.dev=[k for k in ('cuda','directml') if d[k]['usable']]
        if not cls.dev:
            raise unittest.SkipTest('Optional hardware unavailable')

    def sample(self,width,gram,training,constant=False,folds=None):
        rng=np.random.default_rng(570)
        x=rng.normal(size=(91,width))
        if constant:x[:]=1.
        mat=x@x.T if gram else x
        perm=rng.permutation(91)
        train,test=perm[:training],perm[training:training+7]
        y=rng.gamma(.4,3.,size=(training,37))
        adj=sparse.diags([1.,.5],[1,-1],shape=(training,training)).tocsr()
        for dev in self.dev:
            bank=Bank(dev,folds)
            for penalty in (.25, .75, 2.25):
                with self.subTest(device=dev,width=width,gram=gram,n=training,penalty=penalty):
                    actual=bank.make(mat,penalty,train,test,gram)
                    expected=Solver(mat,penalty,train,test,gram)
                    for a,b in zip(expected.apply(y),actual.apply(y)):
                        np.testing.assert_allclose(b,a,rtol=1.e-5,atol=1.e-6)
                    np.testing.assert_allclose(actual.pair_operator(adj).toarray(),
                                               expected.pair_operator(adj).toarray(),rtol=1.e-5,atol=1.e-6)
                    other=bank.make(mat,penalty,train,test[::-1].copy(),gram)
                    np.testing.assert_allclose(other.apply(y)[0][::-1],actual.apply(y)[0],atol=1.e-8)
            self.assertTrue(bank.stats['cuda']>0 if dev=='cuda' else bank.stats['dml_products']>0)

    def test_gram_and_buffers(self):
        self.sample(99,True,78)

    def test_multi_batch_reuse(self):
        rng=np.random.default_rng(920)
        x=rng.normal(size=(60,110))
        k=x@x.T
        train,test=np.arange(45),np.arange(45,60)
        for dev in self.dev:
            bank=Bank(dev,5,repeat_masks=True)
            original=bank.make(k,.38,train,test,True)
            second=bank.make(k,.38,train.copy(),test.copy(),True)
            self.assertIs(original,second)
            y=rng.poisson(2.,size=(45,11)).astype(float)
            fresh=Solver(k,.38,train,test,True)
            for a,b in zip(fresh.apply(y), second.apply(y)):
                np.testing.assert_allclose(a,b,rtol=1.e-5,atol=1.e-6)
            self.assertIsNot(original,bank.make(k,.38,train,test[::-1],True))
            self.assertIsNot(original,bank.make(k,.39,train,test,True))
            self.assertIsNot(original,bank.make(k,.38,train[::-1],test,True))
            self.assertEqual(bank.stats['reused_operators'],1)
            self.assertLessEqual(bank.stats['cached_bytes'],192 << 20)
            bank._remaining=0
            size=len(bank._by_mask)
            bank.make(k,.7,train,test,True)
            self.assertEqual(len(bank._by_mask),size)

    def test_few_visible(self):
        self.sample(98,True,21)

    def test_explicit_solve(self):
        self.sample(32,False,69)
        self.sample(110,False,69)

    def test_unamortized_five_folds(self):
        self.sample(110,False,69,folds=5)
        self.sample(54,True,69,folds=5)

    def test_flat_fit_features(self):
        self.sample(12,True,72,constant=True)
        self.sample(22,False,70,constant=True)

    def test_products_change_shape(self):
        if 'directml' not in self.dev:
            self.skipTest('Requires DirectML')
        from spaanno.enhancement.gpu_solver import _product
        rng=np.random.default_rng(417)
        sizes=[(51,51,13),(51,51,12),(32,32,69),(21,21,7),
               (72,72,7),(22,22,70),(69,69,7),(12,12,1),(3,3,9),
               (127,127,32),(29,29,5),(128,128,64),(1,1,1)]
        for m,k,n in sizes+sizes[::-1]:
            a=rng.normal(size=(m,k)).astype('f')
            b=rng.normal(size=(k,n)).astype('f')
            for rhs in [b,b*0]:
                np.testing.assert_allclose(_product(a,rhs),a@rhs,atol=3.e-5,rtol=1.e-5)
