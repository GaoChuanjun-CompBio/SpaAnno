"""Small public hardware checks. Generates its entire input from seed 20261218."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys,os,json,time,io,contextlib,argparse
import numpy as np,torch,pandas as pd,anndata as ad
from threadpoolctl import threadpool_limits
import spaanno
from spaanno import devices
from spaanno.annotation import matched,transfer
from spaanno.enhancement import adaptive,dual
from spaanno.cli import main

def data(genes):
    rng=np.random.default_rng(20261218)
    types=8
    a=rng.gamma(.15,.45,size=(types,genes))
    a[:,:types]+=np.eye(types)
    labels=np.repeat(np.arange(types),36)
    cells=np.ascontiguousarray(rng.poisson(a[labels]*5),dtype='f4')
    ids=rng.integers(len(cells),size=(96,7))
    spots=cells[ids].sum(1)
    return cells,labels,spots

def head(device, genes):
    cells,names,q=data(genes)
    p=matched.mixture_prediction(cells,names,q,'noise',123)
    return p

def spatial(device,genes):
    rng=np.random.default_rng(7719)
    x=[rng.normal(size=(i,genes)).astype('f') for i in (240,380,510,256,410,190)]
    y=[rng.dirichlet([.4]*10,size=len(a)).astype('f') for a in x]
    q=rng.normal(size=(132,genes)).astype('f')
    with torch.random.fork_rng(devices=[]):
        return np.stack([transfer._train(x,y,q,t,123) for t in ('tv','balanced')])

def expression(device, n):
    rng=np.random.default_rng(517)
    x=rng.poisson(1,size=(n,84)).astype(float)
    r=rng.poisson(1,size=(48,84)).astype(float)
    y=rng.poisson(.3,size=(n,20)).astype(float)
    yr=rng.poisson(.3,size=(len(r),20)).astype(float)
    u=np.arange(n)
    xy=np.c_[u%32,u//32].astype(float)
    mod=dual.fit(x,r,xy,backend=device)
    plan=adaptive.Recovery(x,xy,mod,backend=device,expected_folds=5)
    projections={k:mod.scores(k)@yr for k in ('learned','self')}
    p=np.zeros_like(y)
    order=rng.permutation(n)%5
    for k in np.unique(order):
        i,j=u[order!=k],u[order==k]
        p[j]=plan.predict(i,j,y[i],projections).prediction
    devices.note("expression.test",backend=device,counts=plan.stats)
    return p

def standalone(device, genes, temp, size, epochs):
    x,n,y=data(genes)
    t=Path(temp)/device
    t.mkdir()
    r=ad.AnnData(x,obs=pd.DataFrame({'cell_type':['T'+str(v) for v in n]}, index=['c'+str(i) for i in range(len(n))]))
    q=ad.AnnData(y)
    rp,qp=t/'ref.h5ad',t/'q.h5ad'
    r.write_h5ad(rp)
    q.write_h5ad(qp)
    start=time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        main(['train','--device',device,'--reference',str(rp),'--query',str(qp),
              '--epochs',str(epochs),'--n-pseudo',str(size),'--out-dir',str(t/'fit')])
    step=time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        main(['predict','--backend',device,'--checkpoint',str(t/'fit/type_head_pretrained.pt'),
              '--query',str(qp),'--temperature','1.2','--batch-size','35','--out-dir',str(t/'prediction')])
    fin=time.perf_counter()
    p=pd.read_csv(t/'prediction/proportions.csv',index_col=0).values
    hist=pd.read_csv(t/'fit/training_history.csv')
    assert len(hist)==epochs
    assert np.all(np.isfinite(p)) and np.max(np.abs(p.sum(1)-1))<1e-5
    return p,dict(train=step-start,predict=fin-step,epochs=epochs,best_epoch=int(hist.best_epoch.iloc[-1]),
           fit=json.loads((t/'fit/execution.json').read_text()),infer=json.loads((t/'prediction/execution.json').read_text()))

def compare(a,b):
    assert np.isfinite(b).all() and a.shape==b.shape
    diff=abs(a-b)
    return dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()),
        strict=bool(np.allclose(a,b,atol=1e-6,rtol=1e-5)),exact=bool(np.array_equal(a,b)))

def test(options):
    torch.set_num_threads(1)
    active=devices.inspect_devices()
    route=options.target
    print('device checks',active,flush=True)
    if route!='cpu' and active['auto']!=route:
        raise RuntimeError("Missing expected device, cancelling hardware checks")
    reports=dict(spaanno=spaanno.__version__,torch=torch.__version__,numpy=np.__version__,
                 device_checks=active,case=options.mode,results=[])
    large=options.mode=='bench'
    modes=['cpu','auto']
    tests=[
        ('matched',head,2048 if large else 196),
        ('donor',spatial,1024 if large else 163),
        ('expression',expression,1024 if large else 146),
    ]
    if options.large_section:tests.append(('expression_large',expression,1568))
    def write():
        Path(options.report).write_text(json.dumps(reports,indent=2,allow_nan=False),encoding='utf-8')
    for key,op,m in tests:
        if options.only and key not in options.only:continue
        scores=dict(name=key,size=m)
        out=[]
        for dev in modes:
            t0=time.perf_counter()
            p,log=devices.execute(dev,key,lambda:op(devices.current(),m))
            scores[dev]=dict(seconds=time.perf_counter()-t0,receipt=log)
            assert log['selected']==('cpu' if dev=='cpu' else route)
            out.append(p)
        scores.update(compare(*out))
        if key in ('matched','donor'):
            scores.update(tv=float(abs(out[0]-out[1]).sum(-1).mean()/2),
                          match=float((out[0].argmax(-1)==out[1].argmax(-1)).mean()))
        reports['results'].append(scores);write()
        print(key, *(round(scores[k]['seconds'],4) for k in modes),scores['max_abs'],scores['strict'],flush=True)
    if not options.only or 'shifted' in options.only:
        with TemporaryDirectory() as td:
            scores=dict(name='shifted')
            preds=[]
            for dev in modes:
                p,log=standalone(dev,2048 if large else 192,td,20000 if large else 1531,18 if large else 3)
                assert log['fit']['selected']==log['infer']['selected']==('cpu' if dev=='cpu' else route)
                preds.append(p);scores[dev]=log
            scores.update(compare(*preds));scores['tv']=float(abs(preds[0]-preds[1]).sum(1).mean()/2)
            scores['match']=float((preds[0].argmax(1)==preds[1].argmax(1)).mean())
            reports['results'].append(scores);write()
            print('shifted',*(round(scores[k]['train'],3) for k in modes),scores['max_abs'],scores['strict'],flush=True)
    if route=='cuda':
        reports['peak_cuda_mib']=torch.cuda.max_memory_allocated()/2**20
        reports['torch_cuda']=torch.version.cuda
    if route!='cpu':
        reports['expression_within_tolerance']=all(e['strict'] for e in reports['results']
                                                     if e['name'].startswith('expression'))
    reports['finished']=True
    write()
    if not reports.get('expression_within_tolerance',True):
        raise AssertionError('Expression recovery exceeded the CPU comparison tolerance. See the report.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('target', choices=['cuda','directml','cpu'])
    p.add_argument('report')
    p.add_argument('--mode',default='smoke',choices=['smoke','bench'])
    p.add_argument('--large-section',action='store_true')
    p.add_argument('--only',nargs='+')
    with threadpool_limits(1):test(p.parse_args())
