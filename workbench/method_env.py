"""Local, independent optional environments. No installation, network or remote calls here."""
import os,sys,subprocess,shutil,hashlib,json,functools
from pathlib import Path
from r_env import environment
from optional_sources import verified
ROOT=Path(__file__).resolve().parent
R_LIBS={'RCTD':('spacexr','2.2.1'),'dtangle':('dtangle','2.0.10'),'Seurat':('Seurat','5.4.0')}
PY_LIBS={'Tangram':{'tangram-sc':'1.0.4','torch':None,'scanpy':None},
    'DestVI':{'scvi-tools':'1.4.0.post1','lightning':None,'scikit-misc':None,'pyro-ppl':'1.9.1'},
    'Cell2location':{'cell2location':'0.1.5','scvi-tools':'1.4.0.post1','pyro-ppl':'1.9.1','lightning':None},
    'ENVI':{'jax':None,'jaxlib':None,'clu':None,'optax':None,'flax':None,'scanpy':None},
    'SpaIM':{'torch':None,'scanpy':None,'seaborn':None},
    'STdGCN':{'torch':None,'scanpy':None,'tqdm':None},'SpaGE_SPRITE':{'scanpy':None,'scikit-learn':None}}
UPSTREAM={'ENVI':'ENVI','SpaGE_SPRITE':'SPRITE','SpaIM':'SpaIM','STdGCN':'STdGCN'}
def python(m):
    if m not in PY_LIBS:return sys.executable
    key='SPAANNO_ENVI' if m=='ENVI' else 'SPAANNO_METHODS'
    return os.environ.get(key) or sys.executable
def check(cmd,env=None,timeout=18):
    r=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,stdin=subprocess.DEVNULL,text=True,
                  errors='replace',timeout=timeout,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if r.returncode:raise RuntimeError('Exit '+str(r.returncode))
    return r.stdout
@functools.lru_cache(maxsize=4)
def pyversions(exe):
    keys=sorted({k for mapping in PY_LIBS.values() for k in mapping}|{'pandas','numpy','anndata','scipy','h5py','scikit-learn'})
    code="""import json,importlib.metadata as m
v={}
for k in %r:
    try:v[k]=m.version(k)
    except m.PackageNotFoundError:pass
print(json.dumps(v))""" % keys
    try:return json.loads(check([exe,'-B','-s','-c',code]))
    except Exception:return {}
@functools.lru_cache(maxsize=1)
def rversions():
    exe=shutil.which('Rscript')
    if not exe:return {}
    code=("for(p in c('spacexr','Seurat','dtangle','Matrix','jsonlite')){"
          "tryCatch({d<-find.package(p,quiet=TRUE);if(length(d))cat(p,readRDS(file.path(d[[1]],'Meta','package.rds'))$DESCRIPTION[['Version']],sep='=',fill=TRUE)},error=function(e)NULL)}")
    try:return dict(line.strip().split('=',1) for line in check([exe,'--vanilla','-e',code],environment()).splitlines() if '=' in line)
    except Exception:return {}
def issues(m):
    if m in UPSTREAM:
        try:verified(UPSTREAM[m])
        except (OSError,ValueError):
            return '缺少指定作者版本或源码校验未通过，请按 OPTIONAL.md 安装。','Missing or changed author files. See OPTIONAL.md.'
    if m in R_LIBS:
        lib,required=R_LIBS[m];versions=rversions()
        bad=[k for k,v in {lib:required,'jsonlite':None,'Matrix':None}.items() if k not in versions or v and versions[k]!=v]
        if bad:
            text=lib+' '+required+' · Matrix · jsonlite'
            return '请在独立 R 中配置 Rscript 和 '+text,'Check Rscript and install '+text
    if m in PY_LIBS:
        versions=pyversions(python(m))
        req={'numpy':None,'anndata':None,'h5py':None,'pandas':None,'scipy':None,'scikit-learn':None,**PY_LIBS[m]}
        bad=[k+('=='+v if v else '') for k,v in req.items() if k not in versions or v and versions[k]!=v]
        if bad:
            return ('按 OPTIONAL.md 配置可选环境，缺少或版本不符的包为 '+', '.join(bad),
                    'See OPTIONAL.md for this environment. Check '+', '.join(bad))
    return '',''
def related(script):
    extras={'models_control.py':['control_io.py','baselines.py'],
      'modern_control.py':['control_io.py','baselines.py','optional_sources.py','verified_sources.json'],
      'graph_control.py':['control_io.py','baselines.py','optional_sources.py','verified_sources.json'],
      'r_control.py':['control_io.py','baselines.py','r_native.R','r_env.py'],
      'grid_control.py':['control_io.py','baselines.py']}.get(script,[])
    return {s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in extras}
