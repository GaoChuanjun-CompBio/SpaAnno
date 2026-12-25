"""Mixed precision warm start for ridge NNLS. Only a certified FP64 point is returned."""
from functools import lru_cache
from threading import Lock

_DML_LOCK = Lock()
import time
import numpy as np

@lru_cache(2)
def _dml(niter):
    import onnxruntime as ort
    from onnx import helper as h, TensorProto as p
    def inp(name, dims):
        return h.make_tensor_value_info(name,p.FLOAT,dims)
    graph=[]
    def add(op,args,name):
        graph.append(h.make_node(op,args,[name]))
        return name
    x=v=add('Relu',['B'],'s0')
    for j in range(1,niter):
        z=str(j)
        a=add('MatMul',[v,'Q'],'m'+z)
        t=add('Add',[a,'B'],'d'+z)
        new=add('Relu',[t],'s'+z)
        if j+1<niter:
            diff=add('Sub',[new,x],'sub'+z)
            inc=add('Mul',[diff,'momentum'],'inc'+z)
            v=add('Add',[new,inc],'v'+z)
        x=new
    nodes=h.make_graph(graph,'nonnegative_warm_start',
                        [inp('Q',['d','d']),inp('B',['n','d']),inp('momentum',[1])],[inp(x,['n','d'])])
    model=h.make_model(nodes,opset_imports=[h.make_opsetid('',17)],ir_version=9)
    opt=ort.SessionOptions()
    opt.enable_mem_pattern=False
    opt.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    opt.intra_op_num_threads=1
    opt.add_session_config_entry('session.disable_cpu_ep_fallback','1')
    sess=ort.InferenceSession(model.SerializeToString(),sess_options=opt,providers=['DmlExecutionProvider'])
    sess.disable_fallback()
    if sess.get_providers()[0]!='DmlExecutionProvider':
        raise RuntimeError('No DirectML execution provider.')
    return sess

def _warm(q,b,mom,niter,backend):
    if backend=='directml':
        with _DML_LOCK:
            return _dml(niter).run(None,{'B':b,'Q':q,'momentum':np.array([mom],'f')})[0]
    if backend=='cuda':
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('A CUDA-enabled PyTorch installation and GPU are required.')
        with torch.inference_mode():
            r=torch.from_numpy(b).cuda()
            g=torch.from_numpy(q).cuda()
            x=v=r.relu()
            for j in range(1,niter):
                new=torch.addmm(r,v,g).relu_()
                if j+1<niter:
                    v=torch.add(new,new-x,alpha=float(mom))
                x=new
            return x.cpu().numpy()
    if backend!='host':
        raise ValueError('Unknown backend.')
    x=v=np.maximum(b,0.)
    for j in range(1,niter):
        new=v@q
        new+=b
        np.maximum(new,0,out=new)
        if j+1<niter:
            v=new+mom*(new-x)
        x=new
    return x

def _polish(gram,rhs,active,iterations=10):
    # Block principal-pivot refinement. Only the single-precision support is used.
    # Every accepted solution satisfies primal/dual feasibility and complementarity.
    a=np.zeros_like(rhs)
    todo=np.arange(len(rhs))
    scale=np.maximum(np.max(np.abs(rhs),axis=1),np.finfo(float).tiny)
    tol=2.e-13*scale
    passes=[]
    for k in range(iterations):
        if not len(todo):
            break
        passes.append(len(todo))
        sizes=active[todo].sum(1)
        a[todo]=0.
        for n in np.unique(sizes):
            if not n:continue
            indices=todo[sizes==n]
            batch=max(1,min(128,2_000_000//(n*n)))
            for start in range(0,len(indices),batch):
                t=indices[start:start+batch,None]
                cols=np.where(active[t[:,0]])[1].reshape(-1,n)
                m=gram[cols[:,:,None],cols[:,None,:]]
                a[t,cols]=np.linalg.solve(m,rhs[t,cols,None])[...,0]
        diff=rhs[todo]-a[todo]@gram
        bad=(a[todo]<0.)
        add=~active[todo]&(diff>tol[todo,None])
        active[todo]=(active[todo]&~bad)|add
        todo=todo[np.any(bad|add,axis=1)]
    gap=rhs-a@gram
    bad=(a<0.) | (gap>tol[:,None]) | ((a>0.) & (np.abs(gap)>tol[:,None])) | ~np.isfinite(a)
    miss=np.flatnonzero(np.any(bad,axis=1))
    if len(miss):
        from scipy.linalg import solve_triangular
        from scipy.optimize import nnls
        L=np.linalg.cholesky(gram)
        actual=solve_triangular(L,rhs[miss].T,lower=True,check_finite=False).T
        design=np.ascontiguousarray(L.T)
        a[miss]=np.stack([nnls(design,b,maxiter=20*len(gram))[0] for b in actual])
    if len(miss):
        gap=rhs[miss]-a[miss]@gram
        kkt=np.where(a[miss]>0.,np.abs(gap),gap)
        if (not np.isfinite(kkt).all() or np.any(kkt>1.e-10*scale[miss,None])
                or (a[miss]<0.).any()):
            raise ArithmeticError("Unable to certify the nonnegative regression.")
    return a,passes,len(miss)

def solve(gram,rhs,penalty,backend,niter=48,*,log=None):
    t0=time.perf_counter()
    d=1./np.sqrt(gram.diagonal())
    g=gram*d[:,None]*d
    v=np.ones(len(g))
    for _ in range(5):
        v=g@v
    # Upper bound by Collatz-Wielandt for the nonnegative Gram matrix.
    top=np.max((g@v)/v)*1.00001
    bottom=penalty*min(d)**2
    momentum=np.float32((np.sqrt(top)-np.sqrt(bottom))/(np.sqrt(top)+np.sqrt(bottom)))
    q=np.ascontiguousarray(np.eye(len(g))-g/top,dtype='f')
    b=np.ascontiguousarray((rhs*d)/top,dtype='f')
    chunk=max(1,1_000_000//len(q))
    p=np.empty_like(b)
    for start in range(0,len(b),chunk):
        sl=slice(start,start+chunk)
        p[sl]=_warm(q,b[sl],momentum,niter,backend)
    if not np.isfinite(p).all():
        raise FloatingPointError("Numerical error in accelerator warm start.")
    t1=time.perf_counter()
    active=p>0
    a,passes,missed=_polish(gram,rhs,active)
    if log is not None:
        log.update(warm_s=t1-t0,total_s=time.perf_counter()-t0,passes=passes,missed=missed)
    return a



def check(backend):
    if backend not in {'cpu','fast-cpu','cuda','directml'}:
        raise ValueError("Expected cpu, fast-cpu, cuda or directml.")
    if backend == 'cuda':
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requires a compatible GPU and CUDA-enabled PyTorch.")
    if backend=='directml':
        try:
            import onnxruntime as ort
            import onnx
        except ImportError as exc:
            raise RuntimeError("Install the directml extra on Windows.") from exc
        if 'DmlExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError("This ONNX Runtime installation does not provide DirectML.")


def solve_compatible(gram, rhs, penalty, backend, log):
    check(backend)
    method='host' if backend=='fast-cpu' else backend
    value=solve(gram,rhs,penalty,method,48)
    log.append(backend)
    return value
