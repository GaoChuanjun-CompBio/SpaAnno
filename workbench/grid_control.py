"""Additional training donors only. Select hyperparameters inside training donors."""
from control_io import *
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
from spaanno.annotation.inputs import read_counts,align
from spaanno.annotation.donors import training_grids
import h5py

def normal(x):
    x=np.maximum(x,0.);s=x.sum(1,keepdims=True)
    return np.divide(x,s,out=np.full_like(x,1./x.shape[1]),where=s>1.e-15)
def fit(blocks,q,m,value):
    x=np.sqrt(normal(np.vstack([b[0] for b in blocks]).astype(float)))
    y=np.vstack([b[1] for b in blocks]).astype(float)
    q=np.sqrt(normal(np.asarray(q,float)))
    w=np.concatenate([np.full(len(b[0]),1./len(b[0])) for b in blocks]);w/=w.mean()
    if m=='Grid_ExtraTrees':
        from sklearn.ensemble import ExtraTreesRegressor
        model=ExtraTreesRegressor(n_estimators=64,max_features='sqrt',random_state=42,n_jobs=1,min_samples_leaf=value)
        model.fit(x,y,sample_weight=w)
        return normal(model.predict(q))
    if m=='Grid_kNN':
        out=[]
        batch=max(1,min(160,2000000//len(x)))
        for lo in range(0,len(q),batch):
            d=cdist(q[lo:lo+batch],x,'sqeuclidean')
            k=np.argsort(d,axis=1,kind='stable')[:,:value]
            weight=normal(1./np.sqrt(np.maximum(np.take_along_axis(d,k,axis=1),1.e-10)))
            out.append(np.einsum('ij,ijg->ig',weight,y[k]))
        return normal(np.vstack(out))
    sd=x.std(0);scale=np.maximum(sd,max(.05*sd.mean(),1e-10))
    mx=np.average(x,axis=0,weights=w);my=np.average(y,axis=0,weights=w)
    x=(x-mx)/scale;q=(q-mx)/scale
    a=np.sqrt(w[:,None]);x*=a;y=(y-my)*a
    dual=len(x)<=x.shape[1]
    gram=x@x.T if dual else x.T@x
    rhs=y if dual else x.T@y
    gram.flat[::len(gram)+1]+=value*max(np.trace(gram)/len(x),1e-12)
    co=cho_solve(cho_factor(gram,overwrite_a=True,check_finite=False),rhs,check_finite=False)
    return normal(my+q@(x.T@co if dual else co))
def main(p,m):
    start=time.monotonic();c=read(p/'config.json')
    if c['mode']!='transfer':raise ValueError('需使用已标注训练切片。')
    opts={'Grid_ExtraTrees':[3,12],'Grid_kNN':[5,15,45,135],'Grid_Ridge':[.01,.1,1.,10.]}[m]
    def counts(name,ref):
        f=p/(name+'.h5ad')
        with h5py.File(f) as h:layer='counts' if 'layers/counts' in h else 'X'
        return read_counts(f,layer,'cell_type' if ref else None,True,'donor' if ref else None,'section')
    ref=counts('reference',True);target=counts('query',False)
    r,q,genes,_,pop=align(ref,target,True);classes=list(pop)
    donors=sorted(set(ref.donor))
    if len(donors)<2:raise ValueError('至少需要两位不同的训练供体。')
    shifts=[(0.,0.),(.5,0.),(0.,.5),(.5,.5)]
    tr={};val={};width=float(c['grid_width'])
    for donor in donors:
        mask=ref.donor==donor;blocks=[]
        for off in shifts:
            grid,ids,y,sizes=training_grids(r[mask],ref.xy[mask],ref.section[mask],ref.labels[mask],classes,width,off)
            blocks.append((grid.toarray().astype('f4'),y.astype('f4')))
        val[donor]=blocks[0]
        tr[donor]=tuple(np.vstack([x[i] for x in blocks]) for i in (0,1))
    hold=min(tr,key=lambda v:hashlib.sha256(('nested-grid-cv|'+str(v)).encode()).digest())
    train=[v for key,v in tr.items() if key!=hold];vx,vy=val[hold]
    errors=[float(np.abs(fit(train,vx,m,z)-vy).sum(1).mean()/2) for z in opts]
    choice=opts[int(np.argmin(errors))]
    out=fit(list(tr.values()),q.toarray(),m,choice)
    meta=dict(method=m,seed=42,grid_width=width,origins=shifts,held_out_training_donor=hold,
              settings=opts,inner_tv=errors,selected=choice,training_grid_count_by_donor={str(k):len(v[0]) for k,v in tr.items()},
              input='square-root fractions of training-grid expression; training donors only',fit_genes=list(genes),
              execution=dict(device='cpu',threads=1))
    dump(p,m,c,meta,target.rows,classes+['__other__'],target.xy,target.section,out,time.monotonic()-start)
if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve()
    try:main(folder,sys.argv[2])
    except Exception as e:(folder/'error.txt').write_text(str(e),encoding='utf8');raise
