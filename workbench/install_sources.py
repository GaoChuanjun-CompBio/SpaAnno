"""Install selected verified source files from local author downloads, never from the GUI."""
from pathlib import Path
import argparse,hashlib,os,tempfile,zipfile
from optional_sources import DETAILS,SRC

def install(method,archive,base):
    record=DETAILS[method]
    with archive.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=record['sha256']:
            raise ValueError('Different source archive. See OPTIONAL.md and verified_sources.json.')
    base.mkdir(parents=True,exist_ok=True)
    out=base/method
    if out.exists() or out.is_symlink():raise FileExistsError(f'Not overwriting {out}')
    wanted=set(record['files'])
    notes={'license','license.md','license.txt','copying','notice','readme.md','pyproject.toml','requirements.txt'}
    with zipfile.ZipFile(archive) as z,tempfile.TemporaryDirectory(dir=base) as td:
        root=Path(td)/'verified'
        for item in z.infolist():
            if item.is_dir() or item.filename.startswith('__'):continue
            rel=item.filename.split('/',1)[-1]
            if rel not in wanted and rel.lower() not in notes:continue
            if item.file_size>8*1024**2:raise ValueError('Unexpected file size')
            raw=z.read(item)
            if rel in wanted:
                if hashlib.sha256(raw).hexdigest()!=record['files'][rel]:raise ValueError(rel)
                wanted.remove(rel)
            dest=root/rel
            if not dest.resolve().is_relative_to(root.resolve()):raise ValueError('Invalid filename')
            dest.parent.mkdir(exist_ok=True,parents=True)
            with dest.open('xb') as f:f.write(raw)
        if wanted:raise ValueError('Missing source files: '+str(sorted(wanted)))
        if method in ('STdGCN','SpaIM'):
            attribution={'STdGCN':'STdGCN by Yawei Li and Luo Lab at Northwestern University\nhttps://zenodo.org/records/12775443',
                         'SpaIM':'SpaIM by Bo Li\nhttps://zenodo.org/records/16684835'}[method]
            (root/'ATTRIBUTION.txt').write_text(attribution+
                '\nCC BY 4.0 https://creativecommons.org/licenses/by/4.0/\nSelected unmodified Python files only. '
                'The separate local adapter implements CPU execution and runtime adjustments documented in OPTIONAL.md.\n',encoding='utf8')
        root.rename(out)
    print(method,'installed',len(record['files']),'verified files at',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method',choices=sorted(DETAILS))
    parser.add_argument('archive',type=Path)
    parser.add_argument('--dest',type=Path,default=SRC)
    options=parser.parse_args()
    install(options.method,options.archive,options.dest)
