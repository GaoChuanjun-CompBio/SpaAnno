"""File-set discovery for a single local user. Virtual names never become disk paths."""
from __future__ import annotations
import csv, gzip, hashlib, io, json, os, re, tarfile, zipfile, shutil
from pathlib import Path, PurePosixPath
import stat

GIB=1024**3
MAX_FILES=4096
MAX_EXPANDED=32*GIB
ARCHIVE=re.compile(r'\.(?:zip|tar|tar\.gz|tgz)$',re.I)
SUFFIX=re.compile(r'\.(?:h5ad|h5|hdf5|csv|tsv|txt|mtx|rds|parquet)(?:\.gz)?$',re.I)
MATRIX=re.compile(r'^(.*?)(?:matrix|counts|expression)\.mtx$',re.I)
PART=re.compile(r'^(.*?)(barcodes|features|genes)\.(tsv|txt|csv)$',re.I)
POS=re.compile(r'^(.*?)tissue_positions(?:_list)?\.(?:csv|tsv|parquet)$',re.I)
CELL=re.compile(r'^(.*?)cells\.(?:csv|tsv|parquet)$',re.I)
UNRELATED=re.compile(r'(?:^|[._-])(?:score_only|ifdata|truth|ground_truth|gold_standard|evaluation_only|benchmark_scores|prediction[s]?|test_labels|test_only|evaluation|tissue_hires_image|transcripts|molecule_info|metrics_summary|analysis_log|raw_feature_bc_matrix\.h5\.bak|cell_boundaries|nucleus_boundaries|cell_feature_matrix\.zarr|cloupe|README|license|citations|metadata_summary|provenance|run_log|spatial_enrichment|summary_stats|checksums?|SHA256SUMS?|scale_factors?|scalefactors_json|per_barcode_metrics)(?:\.|$)',re.I)
LABEL_KEYS=('cell_type','cell_ontology_class','celltype','cell_type_label','cell_type_name','celltype_label','celltype_name','cell_types','celltypes','cell_type_annotation','celltype_annotation','author_cell_type','cell_type_fine','cell_type_coarse','broad_cell_type','major_cell_type','major_celltype','annotated_cell_type','cell_type_final','celltype_final','celltype_level1','celltype_l1','celltype_l2','cell_annotation','cell_label','subclass_label','subclass','annotation','annotations','cellclass','cell_class','label','labels')
XY=(('x','y'),('x_centroid','y_centroid'),('center_x','center_y'),('centroid_x','centroid_y'),('xcoord','ycoord'),('x_coordinate','y_coordinate'),('spatial_x','spatial_y'),('x_location','y_location'),('pxl_col_in_fullres','pxl_row_in_fullres'),('imagecol','imagerow'),('global_x','global_y'),('x_global_px','y_global_px'),('centerx','centery'),('x_um','y_um'),('xcoord_um','ycoord_um'),('array_col','array_row'))
RID=('cell_id','cellid','spot_id','spotid','barcode','barcodes','cell_barcode','cell','id','obs_names','index','unnamed: 0')
SECTION=('section','section_id','slice','slice_id','fov_id','sample_id','sample','library_id','slide_id','slide','batch_id')
DONOR=('donor','donor_id','patient_id','patient','individual','subject_id','subject')
NCELLS=('n_cells','num_cells','cell_count','ncell','ncells','cells_per_spot','n_cells_per_spot')
def require(ok,msg):
    if not ok:raise ValueError(msg)
def norm(k):
    return re.sub(r'[\s.\-]+','_',str(k).strip().casefold())
def match_all(columns,alias):
    by_name={}
    for key in columns:by_name.setdefault(norm(key),[]).append(key)
    return list(dict.fromkeys(k for a in alias for k in by_name.get(norm(a),())))
def xy_pair(columns):
    for x,y in XY:
        a,b=match_all(columns,[x]),match_all(columns,[y])
        if len(a)==len(b)==1:return a[0],b[0]
    return None
def virtual(raw):
    require(isinstance(raw,str) and raw and len(raw)<=1200 and raw.isprintable(),'文件名为空、过长或包含控制字符。')
    s=raw.replace('\\','/')
    require(not s.startswith('/') and ':' not in s and '..' not in s.split('/'),'请检查压缩包的文件路径。')
    parts=[p for p in s.split('/') if p and p!='.']
    require(parts and len(parts)<=40,'目录层级过深。')
    return '/'.join(parts)
def allowed(name):
    f=PurePosixPath(name)
    if any(p.startswith('.') or p.lower() in ('__macosx','__pycache__','.git','node_modules','sealed_truth','test_only','evaluation_only') for p in f.parts):return False
    if UNRELATED.search(f.name):return False
    return bool(SUFFIX.search(name) or ARCHIVE.search(name))
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def canonical(name):
    return re.sub(r'\.gz$','',name,flags=re.I)
def load(path):
    return json.loads(path.read_text(encoding='utf-8'))
def save(path,obj):
    p=path.with_suffix('.tmp')
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(p,path)
def table_kind(f,name):
    if name.endswith('.parquet'):
        try:
            import pyarrow.parquet as pq
            return list(pq.ParquetFile(f).schema.names), 'parquet',False
        except ImportError:return [],'parquet',False
    with f.open('rb') as r:segment=r.readline(4*1024*1024)
    line=segment.decode('utf-8-sig')
    sep='\t' if line.count('\t')>line.count(',') else ','
    require(len(segment)<4*1024*1024,'表头超过 4 MiB，建议改用稀疏格式。')
    header=next(csv.reader([line],delimiter=sep),[])
    bare=len(header)==6 and header[1] in ('0','1') and all(re.fullmatch(r'-?\d+(\.\d+)?',x) for x in header[2:])
    if bare:header=['barcode','in_tissue','array_row','array_col','pxl_row_in_fullres','pxl_col_in_fullres']
    return header,sep,bare
def parts(name):
    s=PurePosixPath(canonical(name).casefold())
    return s.name,str(s.parent)
def prefix(n):
    return re.sub(r'[\W_]+$','',n.casefold())
def sample(n):
    return prefix(re.sub(r'(?:filtered_|raw_)?(?:feature_bc_matrix|gene_bc_matrices|cell_feature_matrix|counts|expression|matrix)$','',n,re.I))
def infer_role(label,features=(),xy=False):
    name=PurePosixPath(label.lower())
    key=re.sub(r'[^\w]+','_',name.stem).strip('_')
    if re.search(r'(?:^|_)(reference|ref|ref_in|scrna|scrnaseq|snrna|sc|atlas|training)(?:$|_)',key):return 'reference'
    if re.search(r'(?:^|_)(query|query_in|visium|spatial|st|target|xenium|spot|spots)(?:$|_)',key):return 'query'
    for tag in reversed(name.parts[:-1]):
        if tag in ('reference','ref','scrna','single_cell','single-cell','atlas','training'):return 'reference'
        if tag in ('query','target','st','visium','xenium'):return 'query'
    if match_all(features,LABEL_KEYS):return 'reference'
    if xy or 'feature_bc_matrix' in key or 'cell_feature_matrix' in key or name.parent.name in ('raw_feature_bc_matrix','filtered_feature_bc_matrix','cell_feature_matrix'):return 'query'
    return ''
def inspect_hdf(f,item):
    import h5py
    from prepare import check_hdf
    with h5py.File(f,'r') as h:
        check_hdf(h)
        if 'obs' in h and 'var' in h and ('X' in h or 'layers' in h):
            if isinstance(h['obs'],h5py.Dataset):
                var=h['var']
                item.update(kind='h5ad',fields=list(h['obs'].dtype.names or ()),obsm=list(h.get('obsm',{})),layers=['X']+(['raw.X'] if 'raw.X' in h else []),gene_keys=list(var.dtype.names or ()),shape=[len(h['obs']),len(var)],legacy=True)
                return
            item.update(kind='h5ad',fields=list(h['obs'].keys())[:512],layers=(['X'] if 'X' in h else [])+list(h.get('layers',{}).keys())+(['raw.X'] if 'raw/X' in h else []),obsm=list(h.get('obsm',{}).keys()),gene_keys=list(h['var'].keys())[:120])
            if 'X' in h:
                node=h['X']
                shape=node.shape if hasattr(node,'shape') else node.attrs.get('shape',())
                item['shape']=[int(i) for i in shape]
        elif 'matrix' in h and 'matrix/shape' in h:
            item.update(kind='10x H5',shape=[int(s) for s in h['matrix/shape'][:][::-1]])
        else:raise ValueError('H5 文件缺少标准 10x matrix 或 AnnData 结构。')
def identify(root,records,notes):
    matrices=[];tables=[];mtx=[];side=[]
    for row in records:
        path=row['name']
        n,d=parts(path);f=root/row['disk']
        item=dict(id=row['id'],name=path,fields=[],obsm=[],layers=[],files=[row['id']])
        if PART.match(n):side.append(row);continue
        try:
            if n.endswith(('.h5ad','.h5','.hdf5')):inspect_hdf(f,item)
            elif n.endswith('.rds'):item.update(kind='RDS')
            elif n.endswith('.mtx'):
                mtx.append(row);continue
            else:
                fields,sep,bare=table_kind(f,n)
                pos=bool(POS.match(n)) or 'in_tissue' in fields and 'pxl_col_in_fullres' in fields
                loc=xy_pair(fields) or pos or bool(CELL.match(n))
                cat=match_all(fields,LABEL_KEYS)
                is_key=bool(re.search(r'(label|annotat|cell.?types?|meta(data)?|barcode|coordinates?|positions?|spatial_locs?|obs[._])',n))
                if len(fields)<2 and sep!='parquet':continue
                if loc or cat or is_key or len(fields)<24 or sep=='parquet':
                    tables.append(dict(id=row['id'],name=path,fields=fields[:240],labels=cat,coords=bool(loc),position=pos,cells=bool(CELL.match(n)) or bool(match_all(fields,['x_centroid'])),bare=bare))
                if loc or cat or pos or sep=='parquet' or len(fields)<3 or (is_key and len(fields)<24):continue
                item.update(kind='TSV' if sep=='\t' else 'CSV',columns=len(fields)-1)
            matrices.append(item)
        except (ValueError,OSError,KeyError,TypeError,UnicodeError,csv.Error,IndexError,RuntimeError) as e:
            notes.append(path+' · '+(str(e)[:160] if type(e) is ValueError else '未识别或文件损坏，未自动使用。'))
    for row in mtx:
        n,d=parts(row['name']);m=MATRIX.match(n)
        lead=m.group(1) if m else n[:-4]
        cand=[r for r in side if parts(r['name'])[1]==d and prefix(PART.match(parts(r['name'])[0]).group(1))==prefix(lead)]
        genes=[r for r in cand if PART.match(parts(r['name'])[0]).group(2) in ('features','genes')]
        bar=[r for r in cand if PART.match(parts(r['name'])[0]).group(2)=='barcodes']
        if len(genes)!=1 or len(bar)!=1:
            notes.append(row['name']+' · 需要同目录、同前缀的 features.tsv 或 genes.tsv 以及 barcodes.tsv，各一份。')
            continue
        matrices.append(dict(id=row['id'],name=row['name'],kind='MTX',fields=[],layers=[],obsm=[],files=[row['id'],genes[0]['id'],bar[0]['id']]))
    for item in matrices:
        n,d=parts(item['name']);key=sample(n.rsplit('.',1)[0])
        base=PurePosixPath(d)
        if base.name in ('filtered_feature_bc_matrix','raw_feature_bc_matrix','cell_feature_matrix'):base=base.parent
        def proximity(s):
            name,folder=parts(s['name']);f=PurePosixPath(folder)
            tag=POS.match(name) or CELL.match(name)
            stem=prefix(tag.group(1)) if tag else ''
            if not stem and not tag:
                stem=prefix(re.sub(r'(?:cell[._-]?(?:types?|labels?)|annotations?|labels?|metadata|meta|obs|coordinates?|coords|positions?)$','',name.rsplit('.',1)[0]))
            if not stem:
                for part in reversed(f.parts):
                    part=ARCHIVE.sub('',part)
                    archive=re.match(r'^(.*?)[._-]spatial$',part)
                    if archive:
                        stem=prefix(archive.group(1));break
            same_geo=stem.startswith('gsm') and stem.split('_')[0]==key.split('_')[0]
            if stem and key and stem!=key and not same_geo:
                if tag or re.match('^gsm[0-9]+',stem):return 0
            if stem and key and (stem==key or same_geo):return 6 if f==base else 5
            if f==base or (f.name in ('spatial','metadata') and f.parent==base):return 4
            # Standard 10x sidecars are often supplied in a separate spatial.tar.gz.
            if base in f.parents and all(ARCHIVE.sub('',s) in ('spatial','metadata','positions','spatial_data')
                                         for s in f.relative_to(base).parts):return 3
            return 0
        def suggest(options):
            if not options:return ''
            best=max(proximity(s) for s in options)
            top=[s for s in options if proximity(s)==best]
            return top[0]['id'] if len(top)==1 and best>0 else ''
        locs=[s for s in tables if s['coords']]
        labs=[s for s in tables if s['labels'] or re.search('(?i)label|cell.?type|annotat',s['name'].split('/')[-1])]
        embedded=bool(xy_pair(item['fields']) or match_all(item['obsm'],['spatial','X_spatial','coordinates','xy']))
        item['coords']='' if embedded else suggest(locs)
        item['labels']='' if match_all(item['fields'],LABEL_KEYS) else suggest(labs)
        item['xy']=embedded or bool(item['coords'])
        item['role']=infer_role(item['name'],item['fields'],item['xy'])
        if not item['role'] and item['labels'] and not item['xy']:item['role']='reference'
        if item['role']=='reference' and not embedded and not any(t['id']==item['coords'] and t['labels'] for t in tables):
            item['coords']=''
        if item['role']=='query' and not match_all(item['fields'],LABEL_KEYS):item['labels']=''
        item['single']=('cell_feature_matrix' in n or 'cell_feature_matrix'==base.name or any(t['id']==item['coords'] and t['cells'] and match_all(t['fields'],['x_centroid','y_centroid']) for t in tables))
        item['unfiltered']='raw_feature_bc_matrix' in item['name'].lower()
        if item['role']=='query' and not item['xy'] and locs:
            notes.append(item['name']+' · 请手动核对坐标表。没有唯一匹配，未自动选择。')
    def choose(role):
        good=[m for m in matrices if m['role']==role]
        # 10x frequently provides H5 and MEX representations side by side.
        if role=='query':
            filtered=[m for m in good if 'filtered_feature_bc_matrix' in m['name'].lower()]
            if filtered:
                def sample_key(m):
                    n=str(PurePosixPath(canonical(m['name'].casefold())))
                    return re.sub(r'(filtered_|raw_)feature_bc_matrix(?=\.|/)', 'feature_bc_matrix',n).replace('/matrix.mtx','.h5')
                twins={sample_key(m) for m in filtered}
                good=[m for m in good if not (m['unfiltered'] and sample_key(m) in twins)]
            if len(good)==2 and sorted(m['kind'] for m in good)==['10x H5','MTX']:
                h=next(m for m in good if m['kind']=='10x H5')
                x=next(m for m in good if m['kind']=='MTX')
                if PurePosixPath(canonical(h['name'])).with_suffix('')==PurePosixPath(x['name']).parent:good=[h]
        return good[0]['id'] if len(good)==1 else ''
    ref,query=choose('reference'),choose('query')
    if len(matrices)==2 and bool(ref)!=bool(query):
        alt=next(m for m in matrices if m['id'] not in (ref,query))
        if ref and not alt['role']:query=alt['id']
        elif query and not alt['role']:ref=alt['id']
    if any(isinstance(m.get('shape'),list) and len(m['shape'])==2 and m['shape'][0]>1_000_000 for m in matrices):
        notes.append('数据超过 100 万行，建议先检查可用内存，按组织或切片分开处理。')
    return dict(matrices=matrices,tables=tables,reference=ref,query=query,notes=notes[:25],rscript=bool(shutil.which('Rscript')),files=len(records))
class Reader:
    def __init__(self,root):
        self.root=root;self.rows=[];self.notes=[];self.n=0;self.left=MAX_EXPANDED;self.seen=set()
    def copy(self,h):
        self.n+=1
        require(self.n<=MAX_FILES,'压缩包文件数量过多，请只选一个样本的目录。')
        dest=self.root/('item'+str(self.n))
        with dest.open('xb') as out:
            while block:=h.read(1024**2):
                self.left-=len(block)
                require(self.left>=0 and (out.tell()%(64*1024**2) or shutil.disk_usage(self.root).free>256*1024**2),'解压超过 32 GiB 或磁盘空间不足。')
                out.write(block)
        return dest
    def visit(self,f,name,depth=0):
        require(depth<=4,'压缩包层级过深，请先解压。')
        if ARCHIVE.search(name):
            if name.lower().endswith('.zip'):
                with zipfile.ZipFile(f) as z:
                    require(len(z.infolist())<=30000,'ZIP 条目过多，请按样本选择。')
                    for info in z.infolist():
                        if info.is_dir():continue
                        key=virtual(info.filename)
                        require(not stat.S_ISLNK(info.external_attr>>16),'不读取 ZIP 内的链接。')
                        if not allowed(key):continue
                        require(not info.flag_bits&1 and info.file_size<=self.left,'压缩文件需要密码或过大，请先解压。')
                        with z.open(info) as h:self.visit(self.copy(h),name+'/'+key,depth+1)
            else:
                with tarfile.open(f,'r|*') as tar:
                    for i,entry in enumerate(tar):
                        require(i<30000,'TAR 条目过多，请按样本选择。')
                        if entry.isdir():continue
                        key=virtual(entry.name)
                        require(entry.isfile() and not entry.issparse(),'不读取 TAR 内的链接、稀疏文件或特殊条目。')
                        if not allowed(key):continue
                        require(entry.size<=self.left,'压缩包展开后过大。')
                        with tar.extractfile(entry) as h:self.visit(self.copy(h),name+'/'+key,depth+1)
            if depth:f.unlink()
            return
        if name.lower().endswith('.gz'):
            with gzip.open(f) as h:out=self.copy(h)
            if depth:f.unlink()
            f=out
        require(name not in self.seen,'同一批文件出现重名，请按文件夹分别导入。')
        self.seen.add(name)
        self.rows.append(dict(id=str(len(self.rows)+1),name=name,disk=f.name,size=f.stat().st_size))
    def scan(self):
        for i,row in enumerate(load(self.root/'upload.json')):
            name=virtual(row['name'])
            f=self.root/f'in{i}'
            if allowed(name):
                require(f.stat().st_size==row['size'],'输入传输未完成。')
                self.visit(f,name)
        save(self.root/'index.json',self.rows)
        return identify(self.root,self.rows,self.notes)

if __name__=='__main__':
    import sys
    os.environ['HDF5_PLUGIN_PRELOAD']='::'
    root=Path(sys.argv[1])
    try:save(root/'scan.json',Reader(root).scan())
    except Exception as e:
        save(root/'scan.json',{'error': ('请检查文件和压缩包。'+(str(e)[:210] if isinstance(e,ValueError) else type(e).__name__))})
        sys.exit(1)
