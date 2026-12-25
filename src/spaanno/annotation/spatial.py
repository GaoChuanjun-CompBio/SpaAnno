"""Spatial features, donor-balanced prediction and ridge validation."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fractions(counts):
    counts=np.asarray(counts,dtype=float)
    if np.min(counts)<0 or not np.isfinite(counts).all() or np.any(counts.sum(axis=1)<=0):
        raise ValueError("Invalid bin counts")
    return np.sqrt(counts/counts.sum(axis=1,keepdims=True))


def simplex(values):
    # Euclidean projection onto the probability simplex, independently per row.
    sorted_values=np.sort(values,axis=1)[:,::-1]
    cum=np.cumsum(sorted_values,axis=1)-1
    axis=np.arange(1,values.shape[1]+1)
    rho=np.sum(sorted_values-cum/axis>0,axis=1)-1
    theta=cum[np.arange(len(values)),rho]/(rho+1)
    return np.maximum(values-theta[:,None],0)


def ridge(source, target, query, alpha):
    scaler=StandardScaler().fit(source)
    model=Ridge(alpha=alpha).fit(scaler.transform(source),target)
    return simplex(model.predict(scaler.transform(query)))


def fit_internal_ridge(primary, query):
    """Same donor CV as physical_transfer.predict, omit its standalone KNN prediction."""
    x={s:fractions(p[0]) for s,p in primary.items()}
    y={s:p[1] for s,p in primary.items()}
    cv={}
    for a in (1000,100,10,1):
        errors=[]
        for s in primary:
            train=[v for v in primary if v!=s]
            pred=ridge(np.vstack([x[v] for v in train]),np.vstack([y[v] for v in train]),x[s],a)
            errors.append(float(np.abs(pred-y[s]).sum(axis=1).mean()/2))
        cv[a]=float(np.mean(errors))
    a=min(cv,key=cv.get)
    return ridge(np.vstack(list(x.values())),np.vstack(list(y.values())),fractions(query),a),a


def features(x,axis):
    counts=x.toarray().astype(np.float32)
    total=counts.sum(axis=1)
    profile=np.sqrt(counts/total[:,None])
    near=np.zeros_like(profile)
    local=np.zeros((len(axis),3),dtype=np.float32)
    parts=[a.rsplit(":",2) for a in axis]
    sections=np.array([p[0] for p in parts])
    xy=np.array([[float(p[1]),float(p[2])] for p in parts])
    for sec in np.unique(sections):
        rows=np.flatnonzero(sections==sec)
        local[rows,2]=np.log((total[rows]+.5)/(np.median(total[rows])+.5))
        if len(rows)==1:
            near[rows]=profile[rows]
            continue
        d,j=cKDTree(xy[rows]).query(xy[rows],k=min(7,len(rows)))
        d,j=d[:,1:],j[:,1:]
        weights=np.exp(-.5*(np.minimum(d,12)/1.5)**2)
        weight_sum=weights.sum(axis=1)
        near[rows]=np.einsum("ij,ijk->ik",weights/weight_sum[:,None],profile[rows[j]])
        local[rows,0]=weight_sum/6.
        local[rows,1]=np.minimum(d.mean(axis=1),8)/8.
    return np.concatenate([profile,near,local],axis=1)


def fit(source,query,augment):
    torch.manual_seed(62212)
    rng=np.random.default_rng(62212)
    def stack(pairs,k):
        return np.concatenate([p[k] for p in (pairs if augment else pairs[:1])])
    inputs=[stack(pairs,0) for pairs in source.values()]
    labels=[torch.tensor(stack(pairs,1),dtype=torch.float32) for pairs in source.values()]
    all_inputs=np.concatenate(inputs)
    mean=all_inputs.mean(axis=0,dtype=np.float64).astype(np.float32)
    sd=np.maximum(all_inputs.std(axis=0,dtype=np.float64),.02).astype(np.float32)
    def normalize(a):
        return torch.from_numpy(np.clip((a-mean)/sd,-8,8))
    data=[normalize(a) for a in inputs]
    nclasses=labels[0].shape[1]
    model=nn.Sequential(nn.Linear(query.shape[1],128),nn.SiLU(),nn.Dropout(.1),
                        nn.Linear(128,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,nclasses))
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.001)
    for _ in range(600):
        ids=[rng.integers(0,len(x),size=64) for x in data]
        x=torch.cat([a[i] for a,i in zip(data,ids)])
        y=torch.cat([a[i] for a,i in zip(labels,ids)])
        logp=model(x).log_softmax(dim=1)
        tv=.5*((logp.exp()-y).square()+.0005**2).sqrt().sum(dim=1).mean()
        loss=tv-.12*(y*logp).sum(dim=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(normalize(query)).softmax(dim=1).numpy()
