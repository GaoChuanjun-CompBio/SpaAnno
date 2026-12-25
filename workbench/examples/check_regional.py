"""Exercise the public enhancement API on a generated section with a blocked holdout."""
import argparse
import json

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from spaanno.enhancement.workflow import enhance


def generated():
    rng = np.random.default_rng(8311)
    xy = np.indices((17, 19)).reshape(2, -1).T.astype(float)
    lab = (xy[:, 0] // 5).astype(int)
    fit = np.zeros((len(xy), 36))
    for k in range(4):
        ix = lab == k
        fit[ix, k*6:(k+1)*6] = rng.poisson(5., (ix.sum(), 6))
    y = rng.poisson(2., (len(fit), 5))
    y[:, 1] += lab**2
    ref_x = rng.poisson(.4, (32, 42))
    ref_x[:, 25:36] += 7
    genes = np.array([f'g{j}' for j in range(42)])
    reference = ad.AnnData(sparse.csr_matrix(ref_x),
        obs=pd.DataFrame({'cell_type':(np.arange(32)%4).astype(str)},
                         index=[f'c{i}' for i in range(32)]),
        var=pd.DataFrame(index=genes))
    # Reserve a rectangle and a one-site margin. Only the rectangle is scored.
    low = np.array([4., 5.])
    high = low + 7.
    held = np.all((xy >= low) & (xy < high), axis=1)
    gap = np.maximum(np.maximum(low-xy,xy-high),0.)
    visible = np.linalg.norm(gap,axis=1) > 1.+1.e-6
    query = ad.AnnData(sparse.csr_matrix(np.column_stack((fit,y))),
        obs=pd.DataFrame({'fold':np.where(visible,'train','reserved')},
                         index=[f's{i}' for i in range(len(y))]),
        var=pd.DataFrame(index=genes[:-1]))
    query.obsm['spatial'] = xy
    return reference,query,held,visible,genes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['auto','cpu','fast-cpu','cuda','directml'], default='auto')
    backend = parser.parse_args().backend
    ref,query,held,visible,genes = generated()
    kwargs = dict(per_cell=True, fold_key='fold', fit_genes=genes[:36], genes=genes[36:], backend=backend)
    ans = enhance(ref, query, **kwargs)
    modified = query.copy()
    counts = query.X.toarray()
    counts[~visible,36:] = 99999.
    modified.X = sparse.csr_matrix(counts)
    again = enhance(ref, modified, **kwargs)
    np.testing.assert_allclose(ans.X[held],again.X[held],rtol=1.e-10,atol=1.e-10)
    np.testing.assert_array_equal(ans.X[:,-1],ans.layers['reference_baseline'][:,-1])
    fraction = ans.obs['regional_fraction'].to_numpy()
    assert np.all(fraction[held]>0.)
    assert np.isfinite(ans.X).all() and ans.X.min()>=0.
    report = {'requested':backend,'device':ans.uns['mapping_backend'], 'section':json.loads(ans.uns['sections_json'])[0]['regional'],
              'visible':int(visible.sum()),'held':int(held.sum()),'buffer':int((~visible & ~held).sum()),
              'mean_regional_fraction':float(fraction[held].mean()),
              'max_leakage_check':float(np.max(np.abs(ans.X[held]-again.X[held])))}
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
