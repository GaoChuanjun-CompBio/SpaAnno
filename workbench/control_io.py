"""Shared input boundary for CPU control workers. Uses no scores or test labels."""
from pathlib import Path
import os,sys,time,hashlib,json,random
from importlib import metadata
os.environ['HDF5_PLUGIN_PRELOAD']='::'
os.environ['MPLBACKEND']='Agg'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
os.environ['NUMBA_NUM_THREADS']='1'
import numpy as np
import pandas as pd
from scipy import sparse
from baselines import panel
BASE=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')
    os.replace(tmp,p)
def dense(a):return a.toarray() if sparse.issparse(a) else np.asarray(a)
def seed():
    np.random.seed(42);random.seed(42)
    if 'torch' in sys.modules:sys.modules['torch'].manual_seed(42)
def version(name):
    try:return metadata.version(name)
    except metadata.PackageNotFoundError:return None
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()

class Input:
    def __init__(self,p,m):
        self.path=p;self.method=m;self.c=read(p/'config.json');self.report=read(p/'report.json')
        self.whole=self.c['mode']=='projection'
        self.meta={'method':m,'seed':42,'execution':{'device':'cpu','threads':1},'sections':[]}
        self.y=None
        if self.whole:
            import anndata as ad,h5py
            with h5py.File(p.parents[1]/'enhanced.h5ad') as f:
                fit=ad.io.read_elem(f['uns/fit_genes']).astype(str).tolist()
                refids=ad.io.read_elem(f['uns/reference_cell_ids']).astype(str).tolist()
            rr=ad.read_h5ad(p/'reference.h5ad');qq=ad.read_h5ad(p/'query.h5ad')
            self.names=list(self.c['genes'])
            if set(fit).intersection(self.names) or not fit or len(fit)!=len(set(fit)):raise ValueError('拟合面板与目标基因重叠或为空。')
            self.genes=fit;self.r=sparse.csr_matrix(rr[refids,fit].X,dtype=float)
            self.labels=rr[refids].obs.cell_type.astype(str).to_numpy()
            self.y=dense(rr[refids,self.names].X).astype(float)
            self.q=sparse.csr_matrix(qq[:,fit].X,dtype=float)
            self.ids=qq.obs_names.tolist();self.xy=np.asarray(qq.obsm['spatial'],float)
            self.sections=qq.obs.section.astype(str).to_numpy()
            self.meta.update(reference_cell_ids=refids,training_genes=fit,excluded_query_targets=self.names,
                             input='Matched panel and reference cells. Target expression only in the reference.')
        elif self.c['mode']=='reference':
            self.r,self.labels,genes,self.q,self.ids,self.xy,sections,prep=panel(p,self.report)
            self.genes=genes.tolist();self.names=sorted(set(map(str,self.labels)))
            self.sections=np.asarray(sections).astype(str)
            self.meta.update(preprocessing=prep)
        else:raise ValueError('本对照仅适用于普通注释或整基因预测。')
        if len(set(self.ids))!=len(self.ids):raise ValueError('重复的点位编号。')
        self.types=sorted(set(map(str,self.labels)))
        self.codes=['ct'+str(j+1) for j in range(len(self.types))]
        typecodes=dict(zip(self.types,self.codes));self.labels=np.array([typecodes[str(a)] for a in self.labels])
        self.meta['reference_label_codes']=dict(zip(self.codes,self.types))
        self.values=np.full((len(self.ids),len(self.names)),np.nan)
        self.native=np.full_like(self.values,np.nan)
        self.sec_order=list(pd.unique(self.sections))
    def steps(self):
        for i,section in enumerate(self.sec_order):
            self.i=i;self.section=section;self.rows=np.flatnonzero(self.sections==section)
            self.note={'section':section,'spots':len(self.rows)}
            self.meta['sections'].append(self.note)
            self.progress(.005,self.method,self.method)
            yield self.q[self.rows,:].copy()
    def progress(self,frac,zh,en):
        obj=dict(fraction=(self.i+max(0,min(float(frac),.999)))/len(self.sec_order),
                 zh=f'切片 {self.i+1}/{len(self.sec_order)} · {zh}',en=f'Section {self.i+1}/{len(self.sec_order)} · {en}')
        try:write(self.path/'progress.json',obj)
        except PermissionError:pass
        print(obj['en'],flush=True)
    def store(self,values,native=None):
        a=np.array(values,dtype='float64')
        if a.shape!=(len(self.rows),len(self.names)):raise ValueError('输出维度不完整，请检查类型或目标基因。')
        if not np.isfinite(a).all() or (a<0).any():raise ValueError('算法返回负数或非有限值。已隔离该对照，请检查日志。')
        if native is not None:
            self.native[self.rows]=np.asarray(native)
        if not self.whole:
            if (a.sum(1)<=0).any():raise ValueError('有点位的类型总量为零，无法计算占比。')
            a=a/a.sum(1,keepdims=True)
        self.values[self.rows]=a
    def finish(self,seconds):
        dump(self.path,self.method,self.c,self.meta,self.ids,self.names,self.xy,self.sections,self.values,seconds,self.native)
def dump(path,m,c,meta,ids,names,xy,sections,values,seconds,native=None):
    if not (np.isfinite(values).all() and (values>=0).all()):raise ValueError('有点位未计算或含无效值。')
    whole=c['mode']=='projection'
    units='estimated molecules per cell' if whole else 'fraction'
    if not whole and not np.allclose(values.sum(1),1,rtol=1e-7,atol=1e-7):raise ValueError('比例和不为 1。')
    frame=pd.DataFrame(values,index=ids,columns=names)
    frame.to_csv(path/('projection.csv' if whole else 'fractions.csv'),index_label='spot')
    if native is not None and np.isfinite(native).all():pd.DataFrame(native,index=ids,columns=names).to_csv(path/'native.csv',index_label='spot')
    meta.update(seconds=seconds,units=units,spots=len(ids),names=names,mode=c['mode'])
    meta['packages']={n:v for n in ['numpy','pandas','scipy','anndata','scikit-learn','scanpy','torch','torch-geometric','cell2location','scvi-tools','pyro-ppl','tangram-sc','jax','flax','optax'] if (v:=version(n))}
    write(path/'run.json',meta)
    write(path/'result.json',dict(task=c['task'],mode=c['mode'],method=m,ids=list(ids),sections=list(sections),
               xy=None if xy is None else np.asarray(xy).tolist(),names=list(names),device='cpu',units=units,
               values=values.tolist(),detail={'method':m}))
def worker(func):
    path=Path(sys.argv[1]).resolve();method=sys.argv[2]
    start=time.monotonic()
    try:
        if (path/'result.json').exists():raise FileExistsError('结果已存在，请另建任务。')
        seed();job=Input(path,method);func(job);job.finish(time.monotonic()-start)
    except Exception as e:
        (path/'error.txt').write_text(str(e) or type(e).__name__,encoding='utf8');raise
