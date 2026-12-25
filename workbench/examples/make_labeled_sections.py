"""Small simulated labeled sections, generated locally. For interface practice only."""
import argparse,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy import sparse
import anndata as ad

def example():
    rng=np.random.default_rng(4874)
    rates=rng.uniform(.2,.85,(4,72))
    for t in range(4):rates[t,5*t:5*t+5]+=2.8
    genes=pd.DataFrame(index=['SIM_G'+str(i).zfill(3) for i in range(72)])
    labels=np.array(['Type A','Type B','Type C','Type D'])
    def probs(xy,period,phase):
        y=xy[:,1]+.12*period*np.sin(2*np.pi*xy[:,0]/period+phase)
        bands=np.clip((4*y/period).astype(int),0,3)
        return np.eye(4)[bands]*.76+.06
    def matrix(a,ids,coords,**metadata):
        out=ad.AnnData(sparse.csr_matrix(a.astype('i4')),obs=pd.DataFrame(metadata,index=ids),var=genes.copy())
        out.obsm['spatial']=coords.astype(float)
        return out
    def sample(p):
        return (rng.random(len(p))[:,None]>=np.cumsum(p,1)).sum(1).clip(0,3)
    n=36
    ids=np.arange(n*n)
    one=np.c_[ids%n,ids//n]
    coords=np.tile(one,(3,1))
    types=np.concatenate([sample(probs(one,n,phase)) for phase in (0.12,-.3,.46)])
    d=np.repeat(np.arange(3),len(one))
    cond=rng.uniform(.9,1.1,(4,len(genes)))
    ref=matrix(rng.poisson(3*rates[types]*cond[d]),['R%05d'%i for i in range(len(d))],coords,
               donor=['D%d'%(i+1) for i in d],section=['S%d'%(i+1) for i in d],cell_type=labels[types])
    # The fourth simulated donor shares the profile model, never any sampled cell or target labels.
    ids=np.arange(20*16)
    xy=np.c_[ids%20,ids//20]
    p=probs(xy,16,.3)
    tt=sample(np.repeat(p,12,axis=0))
    counts=rng.poisson(3*rates[tt]*cond[3]).reshape(len(xy),12,-1).sum(1)
    query=matrix(counts,['Q%04d'%i for i in ids],xy,section='S4',donor='D4',n_cells=12)
    return ref,query

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('dest',type=Path)
    p=args.parse_args().dest
    p.mkdir(parents=True,exist_ok=False)
    ref,query=example()
    ref.write_h5ad(p/'ref_in.h5ad',compression='gzip')
    query.write_h5ad(p/'query_in.h5ad',compression='gzip')
    with zipfile.ZipFile(p/'inputs.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in ('ref_in.h5ad','query_in.h5ad'):z.write(p/f,f)
    print('Synthetic labeled sections, grid width 4',ref.shape,query.shape)
