"""DirectML training graph for the three SpaAnno networks.

Build a single shape-specialized ONNX step with analytic reverse-mode
derivatives. Data, weights, Adam moments and gradients remain on the device.
Minibatch indices and Bernoulli masks follow the original CPU generator.
Only checkpoints and the accumulated loss must be read back to the host.
"""
from __future__ import annotations
import io
import math
import inspect
import warnings
import numpy as np
import torch
from torch import nn
from . import dml_ops

def norm_probs(x):
    pos = x.clamp_min(1.e-8)
    z = pos.sum(1, keepdim=True).clamp_min(1.e-8)
    return pos / z, z

def dnorm(grad, out, total, before):
    g = (grad - (grad*out).sum(1, keepdim=True)) / total
    return torch.where(before >= 1.e-8, g, torch.zeros_like(g))

class Step(nn.Module):
    def __init__(self, net, kind, *, lambdas=(1.,1.,.5), clip=5.):
        super().__init__()
        self.shapes = [tuple(p.shape) for p in net.parameters()]
        self.sizes = [math.prod(d) for d in self.shapes]
        self.kind = kind
        self.lambdas = tuple(map(float, lambdas))
        self.clip = float(clip)
        self.deep = kind == 'shifted'
        assert len(self.shapes) == (10 if self.deep else 6)
        assert kind in ('matched','balanced','tv','shifted')

    def unpack(self, flat):
        return [v.reshape(shape) for v,shape in zip(flat.split(self.sizes), self.shapes)]

    def hidden(self, x, m, par):
        # X W^T + b; PyTorch linear weights are stored with outputs first.
        u = torch.nn.functional.linear(x, par[0], par[1])
        if self.deep:
            v = u-u.mean(1,keepdim=True)
            inv = torch.rsqrt((v*v).mean(1,keepdim=True)+1.e-5)
            z = v*inv
            h = z*par[2]+par[3]
            cdf = .5*(1.+torch.erf(h*(1./math.sqrt(2.))))
            prime = cdf + h*torch.exp(-.5*h*h)*(1./math.sqrt(2.*math.pi))
            return h*cdf*m,(x,m,par,prime,z,inv)
        sigmoid = torch.sigmoid(u)
        return u*sigmoid*m,(x,m,par,sigmoid*(1.+u*(1.-sigmoid)),None,None)

    def back(self, d, cache, need_input):
        x,m,par,prime,z,inv = cache
        g = (d*m)*prime
        layer = []
        if self.deep:
            layer = [(g*z).sum(0), g.sum(0)]
            q = g*par[2]
            g = (q-q.mean(1,keepdim=True)-z*(q*z).mean(1,keepdim=True))*inv
        return (g@par[0] if need_input else None), [g.T@x, g.sum(0)]+layer

    def deltas(self, logits, target, weight):
        if self.deep:
            raw = logits.softmax(1)
            p1,s1 = norm_probs(raw)
            t1,_ = norm_probs(target)
            p2,s2 = norm_probs(p1)
            t2,_ = norm_probs(t1)
            mid = (.5*(p2+t2)).clamp_min(1.e-8)
            logp = p2.log()
            logt = t2.log()
            logm = mid.log()
            a,b,c = self.lambdas
            diff = p2-t2
            grad = (a/self.shapes[-1][0])*torch.sign(diff)+.5*b*(logp-logm)-c*(t2/p2)
            cost = (a/self.shapes[-1][0])*diff.abs()+.5*b*(p2*(logp-logm)+t2*(logt-logm))+c*t2*(logt-logp)
            g = dnorm(grad*weight,p2,s2,p1)
            g = dnorm(g,p1,s1,raw)
            return raw*(g-(raw*g).sum(1,keepdim=True)), (cost*weight).sum()
        logp = torch.log_softmax(logits,dim=1)
        p = logp.exp()
        diff = p-target
        if self.kind == 'matched':
            g = -target + (.60*diff.sign()+4.*diff)*p
            cost = -logp*target+.60*diff.abs()+2.*diff*diff
        else:
            c = .35 if self.kind == 'balanced' else .12
            q = .8 if self.kind == 'balanced' else 0.
            a = torch.sqrt(diff*diff+2.5e-7)
            g = -c*target + (.5*diff/a+2.*q*diff)*p
            cost = .5*a-c*logp*target+q*diff*diff
        g = g*weight
        return g-p*g.sum(1,keepdim=True),(cost*weight).sum()

    def forward(self, X,Y,idx,drop1,drop2,row,controls,theta,first,second,total):
        x = torch.index_select(X, 0, idx)
        y = torch.index_select(Y, 0, idx)
        t = self.unpack(theta)
        k = 4 if self.deep else 2
        u, c1 = self.hidden(x,drop1,t[:k])
        v, c2 = self.hidden(u,drop2,t[k:2*k])
        logits = torch.nn.functional.linear(v,t[-2],t[-1])
        error, loss = self.deltas(logits,y,row)
        head = [error.T@v,error.sum(0)]
        di = error@t[-2]
        dh, tail = self.back(di,c2,True)
        _, body = self.back(dh,c1,False)
        grad = torch.cat([q.reshape(-1) for q in body+tail+head])
        if self.deep:
            size = torch.sqrt((grad*grad).sum())
            grad = grad * (self.clip/(size+1.e-6)).clamp_max(1.)
        # AdamW, decoupled weight decay. All bias corrections are host scalars.
        m = first + .1*(grad-first)
        s = .999*second + .001*grad*grad
        denom = torch.sqrt(s) / controls[2:3] + 1.e-8
        w = theta*controls[:1] - (controls[1:2]*m)/denom
        return w,m,s,total+loss

def make_graph(step, data_shape, yshape, batch, hidden):
    import onnx
    # Export with dummy data only. Patient data, learned weights and seeds are
    # never serialized. Isolate exporter RNG consumption from training.
    p = sum(step.sizes)
    with torch.random.fork_rng(devices=[]), torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        q = io.BytesIO()
        # Zero-stride expand avoids allocating large real training sets for tracing.
        dummy = (torch.ones((1,data_shape[1])).expand(data_shape),
                 torch.ones((1,yshape[1])).expand(yshape),
                 torch.zeros(batch,dtype=torch.int32),torch.ones(batch,hidden[0]),
                 torch.ones(batch,hidden[1]),torch.ones(batch,1)/batch,torch.ones(3),
                 torch.zeros(p),torch.zeros(p),torch.zeros(p),torch.zeros(1))
        opts = dict(opset_version=17, input_names=['X','Y','idx','mask1','mask2','row','params','theta','first','second','acc'],
                    output_names=['next','m','v','sum_loss'],do_constant_folding=True)
        if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
            opts['dynamo'] = False
        torch.onnx.export(step.eval(), dummy, q, **opts)
        return q.getvalue()

def coefficients(n,lr,decay):
    return np.array([1.-lr*decay,lr/(1.-.9**n),math.sqrt(1.-.999**n)],dtype='f')

class Engine:
    def __init__(self, model, kind, X, Y, bs, *, lambdas=(1.,1.,.5), clip=5., profile=None):
        step = Step(model, kind, lambdas=lambdas, clip=clip)
        masks = [q.p for q in model.modules() if isinstance(q,nn.Dropout)]
        self.widths = [s[0] for s in step.shapes if len(s)==2][:2]
        assert len(masks)==2
        self.model = model
        self.dropout = masks
        self.bs = bs
        self.step = 0
        self.data = [dml_ops.to_device(t.numpy()) for t in (X,Y)]
        blob = make_graph(step,tuple(X.shape),tuple(Y.shape),bs,self.widths)
        self.session = dml_ops.session(blob,profile=profile)
        self.controls = np.ones(3,'f')
        self.row = np.zeros((bs,1),'f')
        self.idx = np.zeros(bs,np.int32)
        self.masks = [torch.zeros(bs,d) for d in self.widths]
        self.feeds = dict(mask1=self.masks[0].numpy(),mask2=self.masks[1].numpy(),
                          params=self.controls,idx=self.idx,row=self.row)
        w = torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy()
        state = [w,np.zeros_like(w),np.zeros_like(w),np.zeros(1,dtype='f')]
        self.tensors = [[dml_ops.to_device(t) for t in state],
                        [dml_ops.empty(t.shape) for t in state]]
        self.bindings = []
        for k in (0,1):
            io = self.session.io_binding()
            for name,value in zip(['X','Y'],self.data):
                io.bind_ortvalue_input(name,value)
            for name,value in zip(['theta','first','second','acc'],self.tensors[k]):
                io.bind_ortvalue_input(name,value)
            for name,value in zip(['next','m','v','sum_loss'],self.tensors[1-k]):
                io.bind_ortvalue_output(name,value)
            self.bindings.append(io)

    def update(self, index, lr, decay, *, masks=None):
        i = np.asarray(index,dtype=np.int32)
        n = len(i)
        if not 0<n<=self.bs:raise ValueError('Invalid minibatch size')
        self.idx[:n] = i
        self.row[:n] = 1./n
        self.row[n:] = 0.
        for j,(out,p) in enumerate(zip(self.masks,self.dropout)):
            if masks is None:
                out[:n].fill_(1.)
                torch.nn.functional.dropout(out[:n],p=p,inplace=True)
            else:
                out[:n].copy_(masks[j])
        self.controls[:] = coefficients(self.step+1,lr,decay)
        io = self.bindings[self.step%2]
        for name,value in self.feeds.items():
            io.bind_cpu_input(name,value)
        self.session.run_with_iobinding(io)
        self.step += 1

    def sync(self):
        tensors = self.tensors[self.step%2]
        vec = tensors[0].numpy()
        total = float(tensors[-1].numpy()[0])
        if not np.isfinite(vec).all() or not np.isfinite(total):
            raise FloatingPointError('DirectML training produced non-finite parameters or loss')
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(torch.from_numpy(vec.copy()), self.model.parameters())
        return total
