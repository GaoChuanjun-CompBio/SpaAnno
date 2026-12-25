"""File exchange with a separately installed R runtime. No identifiers in R command arguments."""
from control_io import *
from r_env import environment
import shutil,tempfile,subprocess
from scipy.io import mmwrite
def run(j):
    rscript=shutil.which('Rscript')
    if not rscript:raise ValueError('安装 R 后请将 Rscript 加入 PATH，再重开界面。')
    if j.method not in ['dtangle','Seurat','RCTD'] or j.whole and j.method!='Seurat':raise ValueError('不支持该任务。')
    rc=j.r;codes=np.asarray([j.codes.index(i)+1 for i in j.labels])
    if j.method=='dtangle':
        rng=np.random.default_rng(42);groups=[];numbers=[]
        for i in range(len(j.codes)):
            ids=rng.permutation(np.flatnonzero(codes==i+1))
            for section in np.array_split(ids,min(10,len(ids))):
                groups.append(np.asarray(rc[section].sum(0)).ravel());numbers.append(i+1)
        rc=sparse.csr_matrix(np.stack(groups))
        codes=np.array(numbers)
        j.meta['reference_pseudobulks']='sum up to 10 disjoint pools per type, seed 42'
    if j.method=='RCTD':
        if j.xy is None:raise ValueError('RCTD 需要提供空间坐标。')
        j.meta['preprocessing']['uses_coordinates_for_fit']=True
    j.meta['r_worker_sha256']=digest(BASE/'r_native.R')
    if j.method=='Seurat':j.meta['normalization']='LogNormalize CP10K'
    for q in j.steps():
        with tempfile.TemporaryDirectory(prefix='spaanno-') as work:
            work=Path(work)
            mmwrite(str(work/'spatial.mtx'),q.T.astype('float64'),field='real',symmetry='general')
            mmwrite(str(work/'reference.mtx'),rc.T.astype('float64'),field='real',symmetry='general')
            np.savetxt(work/'types.txt',codes,fmt='%d')
            if j.whole:mmwrite(str(work/'targets.mtx'),sparse.coo_matrix(j.y.T),field='real',symmetry='general')
            if j.xy is not None:np.savetxt(work/'coords.csv',j.xy[j.rows],delimiter=',')
            j.progress(.03,'正在运行 R 包','Running R')
            proc=subprocess.run([rscript,'--vanilla',str(BASE/'r_native.R'),j.method,j.c['mode']],cwd=work,
                stdin=subprocess.DEVNULL,env=environment(),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if proc.returncode:
                reason=(work/'error.txt').read_text(encoding='utf8',errors='replace').strip() if (work/'error.txt').exists() else f'R exited ({proc.returncode}). Check the R log.'
                raise ValueError(f'{j.method} · {reason}')
            df=pd.read_csv(work/'data.csv',index_col=0)
            keys=['s'+str(n+1) for n in range(len(j.rows))]
            cols=['tg'+str(n+1) for n in range(len(j.names))] if j.whole else j.codes
            if df.index.tolist()!=keys or df.columns.tolist()!=cols:raise ValueError('R 输出行列顺序错误。')
            j.note.update(read(work/'metadata.json'))
            j.store(df.to_numpy(),None if j.whole else df.to_numpy())
if __name__=='__main__':worker(run)
