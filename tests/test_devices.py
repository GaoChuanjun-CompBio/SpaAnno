"""No CUDA device is needed to check routing and PyTorch numerical identities."""
from unittest import TestCase, mock
import unittest
import numpy as np
import torch

from spaanno import devices
from spaanno.enhancement.calibration import Solver
from spaanno.enhancement.gpu_solver import _torch_ridge


class Selection(TestCase):
    def test_priority(self):
        with mock.patch.object(devices.sys, 'platform', 'win32'):
            for supported in [('cpu',), ('directml','cpu'), ('cuda','directml','cpu')]:
                def probe(dev, pid):
                    if dev not in supported:
                        raise devices.DeviceError('injected unavailable test device')
                    return 'mock'
                with mock.patch.object(devices,'_probe',side_effect=probe), \
                     mock.patch.object(devices,'_precision',return_value=__import__('contextlib').nullcontext()):
                    name, r = devices.execute('auto','probe_only',devices.current)
                    self.assertEqual(supported[0], name)
                    self.assertEqual(r['selected'], name)
                    self.assertFalse(devices.active())

    def test_recovery_after_backend_failure(self):
        calls=[]
        def task():
            calls.append(devices.current())
            if devices.current()=='directml':
                raise devices.DeviceError("unavailable operator")
            return 2
        with mock.patch.object(devices,'candidates',return_value=('directml','cpu')), \
             mock.patch.object(devices,'_probe',return_value='mock'):
            with self.assertWarns(RuntimeWarning):
                value,r=devices.execute('auto','replay',task)
            self.assertEqual(value,2)
            self.assertEqual(r['skipped'][0]['where'],'replay')
            self.assertEqual(calls,['directml','cpu'])
        self.assertFalse(devices.active())

    def test_strict_requests_and_bad_inputs(self):
        with mock.patch.object(devices,'_probe',side_effect=RuntimeError('fault')):
            with self.assertRaises(devices.DeviceError):
                devices.execute('cuda','test',lambda: None)
        with mock.patch.object(devices,'candidates',return_value=('directml','cpu')), \
             mock.patch.object(devices,'_probe',return_value='mock'):
            with self.assertRaisesRegex(ValueError,'invalid assay'):
                devices.execute('auto','test',lambda: (_ for _ in ()).throw(ValueError('invalid assay')))
        self.assertFalse(devices.active())
        with self.assertRaises(ValueError):
            devices.execute('unlisted','stage',lambda: None)

    def test_nested(self):
        def nested():
            devices.note('outer', n=1)
            result, inner = devices.execute('auto', 'child', devices.current)
            self.assertEqual(inner['stage'], 'outer')
            return result
        v,r=devices.execute('cpu','outer',nested)
        self.assertEqual(v,'cpu')
        self.assertEqual(r['stages'],[{'stage':'outer','n':1}])
        self.assertFalse(devices.active())


class RidgeMath(TestCase):
    def check(self, f, small):
        rng=np.random.default_rng(873)
        a=rng.normal(size=(47,f))
        train=rng.permutation(47)[:38]
        test=np.setdiff1d(np.arange(47),train)[1:6][::-1].copy()
        y=rng.normal(size=(len(train),11))
        kernel=a@a.T if small else a
        expected=Solver(kernel,.37,train,test,small)
        for d in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
            # Running the equations on CPU here is an algebra test, not CUDA evidence.
            op=_torch_ridge(kernel,.37,train,test,small,d)
            for r,s in zip(op.apply(y),expected.apply(y)):
                np.testing.assert_allclose(r,s,atol=1.e-10,rtol=1.e-10)
            i=rng.integers(0,len(train),24);j=rng.integers(0,len(train),24)
            np.testing.assert_allclose(op._entry(i,j),expected._entry(i,j),atol=1.e-11)

    def test_explicit(self):
        self.check(16,False)

    def test_overcomplete(self):
        self.check(60,False)

    def test_gram(self):
        self.check(30,True)


class TorchUpdateMath(TestCase):
    def test_small_heads_training_sequence(self):
        from spaanno import gpu_heads
        from spaanno.annotation import matched, transfer
        from scipy.special import softmax
        import time
        torch.set_num_threads(1)
        rng=np.random.default_rng(977)
        xs=[rng.normal(size=(54+j,30)).astype('f') for j in (4,1)]
        ys=[softmax(rng.normal(size=(len(a),5)),axis=1).astype('f') for a in xs]
        q=rng.normal(size=(13,30)).astype('f')
        def torch_small(net,x,y,Q,kind,sample,batch):
            return gpu_heads._fit(net,x,y,Q,kind,sample,batch,'cpu',time.perf_counter())
        # Exercise CPU tensor placement in the device-agnostic math path.
        for k in ('balanced','tv'):
            a=transfer._train(xs,ys,q,k,103)
            with mock.patch.object(devices,'current',return_value='cuda'), \
                 mock.patch.object(gpu_heads,'small',side_effect=torch_small):
                b=transfer._train(xs,ys,q,k,103)
            np.testing.assert_array_equal(a,b)
        ref=rng.poisson(1,(72,34)).astype('f')
        labels=np.repeat(np.arange(3),24)
        q=rng.poisson(4,(26,34)).astype('f')
        a=matched.mixture_prediction(ref,labels,q,'counts',backend='cpu')
        with mock.patch.object(devices,'current',return_value='cuda'), \
             mock.patch.object(gpu_heads,'small',side_effect=torch_small):
            b=matched.mixture_prediction(ref,labels,q,'counts',backend='cpu')
        np.testing.assert_array_equal(a,b)


if __name__=='__main__':
    unittest.main()
