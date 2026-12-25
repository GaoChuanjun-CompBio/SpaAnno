"""Rerun an exported, unpacked SpaAnno results bundle using this local application."""
import argparse,os,sys,subprocess,hashlib,json,tempfile,shutil
from pathlib import Path
from comparisons import ROOT,get,RUNNERS,validate,run_controls,python,related
def digest(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def replay(folder):
    folder=folder.resolve()
    p=get(folder/'provenance.json')
    assert_ok=lambda key:kcheck(folder,key,p['inputs_sha256'])
    for name in ['config.json','reference.h5ad','query.h5ad']:assert_ok(name)
    if digest(ROOT/'engine.py')!=p['engine_sha256']:raise ValueError('Engine version mismatch')
    code=ROOT/'src'/'spaanno'
    if {f.relative_to(code).as_posix():digest(f) for f in code.rglob('*.py')}!=p['source_sha256']:raise ValueError('SpaAnno source version mismatch')
    cfg=get(folder/'config.json');validate(cfg)
    if cfg.get('controls'):
        methods=get(folder/'comparison_status.json')['methods']
        if [r['id'] for r in methods]!=cfg['controls']:raise ValueError('Mismatch in control list')
        for row in methods:
            if row.get('support_sha256',{})!=related(RUNNERS[row['id']][1]):raise ValueError('Control modules changed: '+row['id'])
            if row['adapter_sha256']!=digest(ROOT/RUNNERS[row['id']][1]):raise ValueError('Control version mismatch: '+row['id'])
    dest=Path(tempfile.mkdtemp(prefix='replay-',dir=folder))
    for name in ['config.json','reference.h5ad','query.h5ad','report.json']:shutil.copyfile(folder/name,dest/name)
    env=dict(os.environ,PYTHONHASHSEED='42',PYTHONUTF8='1',PYTHONNOUSERSITE='1',PYTHONPATH=str(ROOT/'src')+os.pathsep+os.environ.get('SPAANNO_EXT',''))
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):env[k]='1'
    print(dest,flush=True)
    def invoke(path,script,*args):
        with (path/'analysis.log').open('ab') as f:
            return subprocess.run([python(args[0] if args else 'SpaAnno'),'-B','-u',str(ROOT/script),str(path),*args],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    if invoke(dest,'engine.py'):raise ValueError('SpaAnno failed. See analysis.log')
    run_controls(dest,invoke,lambda key:print(key,flush=True))
    if cfg.get('controls') and any(r['status']!='ok' for r in get(dest/'comparison_status.json')['methods']):raise ValueError('See comparison_status.json')
    print('Completed. Compare device records and numerical outputs before drawing conclusions.')
def kcheck(folder,name,hashes):
    if digest(folder/name)!=hashes[name]:raise ValueError(f'Input mismatch: {name}')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);replay(parser.parse_args().folder)
