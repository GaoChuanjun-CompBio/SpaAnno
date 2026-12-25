"""Optional native SpaGE. Model inputs contain no target columns on the spatial side."""
from pathlib import Path
import hashlib,json,sys,os,time
from importlib import metadata

ROOT=Path(__file__).resolve().parent
SPA=ROOT.parent/'optional'/'SpaGE'
CHECK={'main.py':'32030e441e37a5075c2682cf8b5074e9c2fc094818a4ad9b9352bfb27a253f3b',
       'dimensionality_reduction.py':'47f5bb301685005d3854807f0cfc8a696c2988a8fdaebf75a97988bd60fe0e1c',
       'principal_vectors.py':'47f857a5d502782bc5e033091caee6c40b424a113af9ff841f62e26183a4b8fd',
       'LICENSE':'de439b8700c109b46cca18db34de36344ea0cb09e421257187c87264eeb0cf10'}

def available():
    return all((SPA/k).is_file() and not (SPA/k).is_symlink() and hashlib.sha256((SPA/k).read_bytes()).hexdigest()==v for k,v in CHECK.items())
def native():
    if not available():raise ValueError('SpaGE 组件或许可证缺失或版本不符，请解压配套的 SpaGE 可选包。')
    import types
    pkg=types.ModuleType('SpaGE');pkg.__path__=[str(SPA)];sys.modules['SpaGE']=pkg
    from SpaGE.main import SpaGE
    return SpaGE

def run(p):
    start=time.monotonic()
    func=native()
    import numpy as np,pandas as pd,anndata as ad,h5py
    from scipy.sparse import issparse
    cfg=json.loads((p/'config.json').read_text(encoding='utf-8'))
    if cfg['mode']!='projection':raise ValueError('SpaGE 只用于整基因投影。')
    genes=cfg['genes']
    # Use the exact retained cells and fitting panel, never SpaAnno predictions.
    with h5py.File(p.parents[1]/'enhanced.h5ad','r') as z:
        fit=list(ad.io.read_elem(z['uns/fit_genes']).astype(str))
        refids=list(ad.io.read_elem(z['uns/reference_cell_ids']).astype(str))
    assert set(fit).isdisjoint(genes)
    if len(refids)<50:raise ValueError('原版 SpaGE 需要至少 50 个参考细胞，本次不修改邻居数。')
    r=ad.read_h5ad(p/'reference.h5ad');q=ad.read_h5ad(p/'query.h5ad')
    def read(z):
        x=z.X
        return x.toarray().astype(float) if issparse(x) else np.asarray(x,dtype=float)
    rr=read(r[refids,fit]);y=read(r[refids,genes]);xx=read(q[:,fit])
    lib=np.maximum(1,rr.sum(1)+y.sum(1))[:,None]
    ref=np.log1p(rr/lib*1e6);target=np.log1p(y/lib*1e6)
    native_pred=np.empty((q.n_obs,len(genes)))
    pred=np.empty_like(native_pred);reports=[]
    sections=q.obs['section'].astype(str).to_numpy()
    for sec in pd.unique(sections):
        mask=sections==sec;x=xx[mask]
        lib_q=x.sum(1);qx=np.log1p(x/np.maximum(lib_q[:,None],1)*np.median(lib_q))
        use=(qx.std(axis=0)>1e-12)&(ref.std(axis=0)>1e-12)
        n=min(50,int(use.sum())-1,len(x)-1,len(rr)-1)
        if use.sum()<5 or n<2:raise ValueError('SpaGE 每片需要至少 5 个非恒定拟合基因和 3 个点位。')
        fg=np.asarray(fit)[use]
        sp=pd.DataFrame(qx[:,use],index=q.obs_names[mask],columns=fg)
        # Upstream computes the weights on the common features alone. Simultaneously
        # project raw targets and logCPM targets with exactly the same native weights.
        extra=['__native_'+str(k) for k in range(len(genes))]
        if set(extra).intersection(genes+fit):raise ValueError('请更换与内部输出冲突的基因名。')
        g=genes+extra;rna=pd.DataFrame(np.hstack([ref[:,use],y,target]),index=refids,columns=list(fg)+g)
        np.random.seed(42)
        out=func(sp,rna,n_pv=n,genes_to_predict=g)
        pred[mask]=out[genes].to_numpy();native_pred[mask]=out[extra].to_numpy()
        reports.append(dict(section=sec,requested_pv=n,n_spots=len(x),effective_fit_genes=fg.tolist()))
    if not (np.isfinite(pred).all() and np.isfinite(native_pred).all() and (pred>=0).all()):raise ValueError('SpaGE 返回无效预测，已隔离此结果。')
    save=lambda f,v:(p/f).write_text(json.dumps(v,allow_nan=False,ensure_ascii=False),encoding='utf-8')
    for f,a in [('projection.csv',pred),('native_logCPM.csv',native_pred)]:
        pd.DataFrame(a,index=q.obs_names,columns=genes).to_csv(p/f,index_label='spot')
    units='estimated molecules per cell'
    save('result.json',dict(method='SpaGE',task='enhance',mode='projection',ids=q.obs_names.tolist(),names=genes,
        xy=q.obsm['spatial'].tolist(),sections=sections.tolist(),device='cpu',units=units,values=pred.tolist(),
        raw=None,projection=pred.tolist(),detail=dict(source=['reference_projection']*len(genes))))
    save('run.json',dict(method='SpaGE',source_sha256=CHECK,seed=42,device='cpu',k=50,units=units,
        preprocessing='Same cells and non-target fitting panel as SpaAnno. Median-library log1p query, log1p CPM reference. Constant features omitted per section. Unmodified native SpaGE projects raw targets and logCPM targets together. Only the former are comparable with SpaAnno. Reference depth uses the fitting and target panels once.',
        reference_ids=refids,sections=reports,genes=genes,seconds=time.monotonic()-start,
        packages={k:metadata.version(k) for k in ['numpy','pandas','anndata','scikit-learn','scipy']}))
if __name__=='__main__':
    p=Path(sys.argv[1]).resolve()
    try:run(p)
    except Exception as ex:
        (p/'error.txt').write_text(str(ex),encoding='utf-8');raise
