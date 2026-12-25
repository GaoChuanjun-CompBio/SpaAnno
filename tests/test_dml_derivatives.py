"""Validate the exported analytical differentiation against PyTorch autograd."""
import copy
import inspect
import unittest

import numpy as np
import torch
from torch import nn
from spaanno.dml_step import Step, Engine, coefficients
from spaanno.model_v2 import SpaAnnoV2Config, SpaAnnoV2TypeModule
from spaanno.losses_v2 import supervised_pseudo_loss
from spaanno import devices


def flat(net):
    return nn.utils.parameters_to_vector(net.parameters()).detach().clone()


def native_loss(net, x, y, kind, lambdas):
    if kind == 'shifted':
        return supervised_pseudo_loss(net(x)['type_probs'],y,*lambdas)['loss']
    logp=net(x).log_softmax(1)
    err=logp.exp()-y
    if kind=='matched':
        return (-(logp*y).sum(1)+.6*err.abs().sum(1)+2*err.square().sum(1)).mean()
    ce=-(logp*y).sum(1).mean()
    tv=(err.square()+.0005**2).sqrt().sum(1).mean()/2
    return tv+.35*ce+.8*err.square().sum(1).mean() if kind=='balanced' else tv+.12*ce


class Gradients(unittest.TestCase):
    def check_loss(self, kind, run_graph=False):
        torch.set_num_threads(1)
        torch.manual_seed(830)
        d=66
        X=torch.randn(64,d)
        Y=torch.softmax(torch.randn(64,9)*4,1)
        Y[Y<.005]=0
        Y/=Y.sum(1,keepdims=True)
        deep=kind=='shifted'
        if deep:
            net=SpaAnnoV2TypeModule(SpaAnnoV2Config(d,9,hidden_dim=32))
        else:
            net=nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.Dropout(.12),
                              nn.Linear(128,64),nn.SiLU(),nn.Dropout(.08),nn.Linear(64,9))
        batch=37
        idx=torch.randint(len(X),(batch-7,))
        clip=.017
        lambdas=(.9,1.25,.11)
        original=flat(net)
        clone=copy.deepcopy(net)
        opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.003)
        before=torch.random.get_rng_state()
        loss=native_loss(net,X[idx],Y[idx],kind,lambdas)
        loss.backward()
        if deep: torch.nn.utils.clip_grad_norm_(net.parameters(),max_norm=clip)
        grads=torch.cat([p.grad.ravel() for p in net.parameters()])
        after=torch.random.get_rng_state()
        opt.step()
        torch.random.set_rng_state(before)
        if run_graph:
            e=Engine(clone,kind,X,Y,batch,lambdas=lambdas,clip=clip)
            e.update(idx,.0005,.003)
            self.assertTrue(torch.equal(after,torch.random.get_rng_state()))
            value=e.sync()
            grad=torch.from_numpy(e.tensors[1][1].numpy().copy())*10
            first=flat(clone)
        else:
            masks=[]
            sizes=[a.out_features for a in clone.modules() if isinstance(a,nn.Linear)]
            rates=[a.p for a in clone.modules() if isinstance(a,nn.Dropout)]
            for p,u in zip(rates,sizes[:2]):
                masks.append(nn.functional.dropout(torch.ones(len(idx),u),p=p,inplace=True))
            self.assertTrue(torch.equal(after,torch.random.get_rng_state()))
            step=Step(clone,kind,lambdas=lambdas,clip=clip)
            par=torch.tensor(coefficients(1,.0005,.003))
            z=torch.zeros_like(original)
            first,m,v,observed=step(X,Y,idx,*masks,torch.ones(len(idx),1)/len(idx),
                                    par,original,z,z,torch.zeros(1))
            grad=m*10
            value=observed.item()
        self.assertLess(abs(value-loss.item()),1.e-5)
        self.assertLess((grads-grad).abs().max().item(),1.e-6)
        self.assertLess((first-flat(net)).abs().max().item(),1.e-4)

    def test_analytic(self):
        for kind in ('matched','balanced','tv','shifted'):
            with self.subTest(kind=kind):
                self.check_loss(kind)

    def test_directml_partial_batches(self):
        if not devices.inspect_devices()['directml']['usable']:
            self.skipTest('DirectML adapter unavailable')
        for kind in ('matched','balanced','tv','shifted'):
            with self.subTest(kind=kind):
                self.check_loss(kind,True)
