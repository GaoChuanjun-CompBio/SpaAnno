"""Reference marker evidence and proportional calibration."""
import numpy as np
from scipy.optimize import nnls
from scipy import sparse


def predict(native, reference_log_means, panel_counts):
    """Aligned inputs: spot by type, type by gene and spot by gene, respectively."""
    p = np.asarray(native, dtype=float)
    r = np.asarray(reference_log_means, dtype=float)
    x = np.array(panel_counts, dtype=float, copy=True)
    if p.ndim != 2 or r.ndim != 2 or x.shape != (len(p), r.shape[1]) or p.shape[1] != len(r):
        raise ValueError("Incompatible model, reference and query axes")
    if min(p.shape) < 2 or any(not np.isfinite(a).all() or np.min(a) < 0 for a in (p, r, x)):
        raise ValueError("Invalid inputs")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-5) or np.any(x.sum(axis=1) <= 0):
        raise ValueError("Expected simplex predictions and positive spot libraries")
    p = p / p.sum(axis=1, keepdims=True)
    # These are geometric reference profiles, not arithmetic estimates of cell RNA content.
    profile = np.expm1(r)
    if np.any(profile.sum(axis=1) <= 0):
        raise ValueError("Empty reference class")
    profile /= profile.sum(axis=1, keepdims=True)
    x /= x.sum(axis=1, keepdims=True)
    eligible = np.count_nonzero(x, axis=0) >= min(len(x), max(2, int(np.ceil(len(x)*0.01))))
    markers = set()
    other = (r.sum(axis=0) - r) / (len(r) - 1)
    for contrast in r - other:
        candidates = np.flatnonzero(eligible & (contrast > 0))
        if len(candidates):
            order = np.argsort(-contrast[candidates], kind="stable")
            markers.update(candidates[order[:36]].tolist())
    idx = np.asarray(sorted(markers), dtype=int)
    if len(idx) < len(r):
        raise ValueError("Too few measured discriminating genes for reference regression")
    pool = p.mean(axis=0) @ profile
    epsilon = 0.1 / x.shape[1]
    correction = np.sqrt(np.clip((x.mean(axis=0) + epsilon) / (pool + epsilon), 0.25, 4))
    weights = 1 / np.sqrt(pool[idx] + epsilon)
    design = (profile[:, idx] * correction[idx] * weights).T
    targets = x[:, idx] * weights
    evidence = np.zeros_like(p)
    fallbacks = 0
    for i, row in enumerate(targets):
        coef, _ = nnls(design, row, maxiter=20*len(r))
        if coef.sum() > 0:
            evidence[i] = coef / coef.sum()
        else:
            evidence[i] = p[i]
            fallbacks += 1
    hybrid = 0.5*p + 0.5*evidence
    for a in (hybrid, evidence):
        if not np.isfinite(a).all() or (a < 0).any() or not np.allclose(a.sum(axis=1), 1):
            raise ArithmeticError("Invalid outputs")
    return hybrid, evidence, {"expression_markers": len(idx), "no_evidence_fallback_spots": fallbacks}


def correct(estimate, prior, strength=.5):
    p=np.asarray(estimate,dtype=float)
    q=np.asarray(prior,dtype=float)
    assert p.ndim==2 and q.shape==(p.shape[1],) and np.isfinite(p).all() and np.isfinite(q).all()
    assert min(p.min(),q.min())>=0 and np.allclose(p.sum(axis=1),1,atol=1e-5) and np.isclose(q.sum(),1)
    p=p/p.sum(axis=1,keepdims=True)
    modelled=np.any(p>0,axis=0)
    mean=p.mean(axis=0)[modelled]
    target=mean**(1-strength)*np.maximum(q[modelled],1e-12)**strength
    target=target/target.sum()
    x=np.maximum(p[:,modelled],1e-12)
    for iteration in range(500):
        x*=target/x.mean(axis=0)
        x/=x.sum(axis=1,keepdims=True)
        if np.abs(x.mean(axis=0)-target).max()<1e-7:
            break
    else:
        raise ValueError('IPF did not reach specified aggregate mass')
    result=np.zeros_like(p);result[:,modelled]=x
    return result


def normalized_log(a):
    a = sparse.csr_matrix(a).astype(np.float64)
    depth = np.asarray(a.sum(axis=1)).ravel()
    if np.any(depth<=0):
        raise ValueError("Empty library")
    a = a.multiply((1e4/depth)[:,None]).tocsr()
    np.log1p(a.data,out=a.data)
    return a
