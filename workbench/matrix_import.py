"""Convert trusted, local count matrices to sparse cells/spots by genes. No model fitting."""
from __future__ import annotations
import os,sys,io,csv,shutil,subprocess,re
from pathlib import Path
from tempfile import TemporaryDirectory
import prepare as prep
from prepare import require,InputError,identifiers,check_values
from bundle_reader import (LABEL_KEYS,SECTION,DONOR,NCELLS,XY,RID,match_all,xy_pair,norm,
                           canonical,table_kind)
import numpy as np
import pandas as pd
import h5py
import anndata as ad
from scipy import sparse
from scipy.io import mmread

def automatic(s):return s in ('','auto',None)
def name_of(columns,aliases,manual,desc,required=False,strict=False):
    cols=list(columns)
    if not automatic(manual):
        if manual in cols:return manual
        if required:raise InputError(f'{desc}找不到指定字段 {manual}。可用列 {", ".join(cols[:24])}')
        return None
    hits=match_all(cols,aliases)
    if strict and len(hits)>1:
        raise InputError(f'{desc}有多列匹配，请在高级设置明确指定一列。'+', '.join(hits[:18]))
    if not hits:
        if required:raise InputError(f'{desc}未识别。请在高级设置指定列名或补充标签表。可用列 {", ".join(cols[:24])}')
        return None
    return hits[0]

def table(path,name,manual=None):
    fields,sep,bare=table_kind(path,canonical(name).lower())
    if sep=='parquet':
        try:
            import pyarrow.parquet as pq
            df=pq.ParquetFile(path).read().to_pandas()
        except ImportError:raise InputError('Parquet 需安装 pyarrow 或另存为带表头的 CSV。')
        if df.index.name and df.index.name not in df:df=df.reset_index()
    else:
        require(len(fields)>=2 and len(set(fields))==len(fields),'请检查元数据表头、分隔符和重复字段。')
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('error',pd.errors.ParserWarning)
                df=pd.read_csv(path,header=None if bare else 0,names=fields,sep=sep,encoding='utf-8-sig',dtype=str,na_filter=False,index_col=False)
        except (pd.errors.ParserError,pd.errors.ParserWarning,ValueError):raise InputError('元数据表无法解析，请使用带唯一列名的 UTF-8 CSV 或 TSV。')
    require(len(df.columns)>1 and df.columns.is_unique,'元数据需要唯一 ID 和至少一列有效数据。')
    key=name_of(df.columns, RID,manual,'ID',not automatic(manual),strict=automatic(manual)) or df.columns[0]
    ids=identifiers(df.pop(key),'附表 ID')
    df.index=ids
    return df,str(key)

def matrix_text(p,n,orientation,external,integer):
    fields,sep,_=table_kind(p,n)
    require(len(fields)>=3,'表达矩阵需要 ID 列和数据列。')
    cols=identifiers(fields[1:],'矩阵表头')
    blocks=[];names=[]
    with pd.read_csv(p,sep=sep,encoding='utf-8-sig',dtype={0:str},na_filter=False,chunksize=max(1,min(3000,1200000//len(fields)))) as reader:
        for part in reader:
            require(part.shape[1]==len(fields) and isinstance(part.index,pd.RangeIndex),'矩阵各行列数与表头不符。')
            names.extend(part.iloc[:,0].astype(str))
            try:v=part.iloc[:,1:].to_numpy(dtype=float)
            except ValueError:raise InputError('表达矩阵首列以外只能有表达量，请把元数据放在附表。')
            check_values(v,'表达矩阵',integer)
            blocks.append(sparse.csr_matrix(v))
    ids=identifiers(names,'矩阵首列')
    a=sparse.vstack(blocks,format='csr')
    if automatic(orientation):
        row=len(ids.intersection(external.index))
        col=len(cols.intersection(external.index))
        if row and col and row==col:raise InputError('表格方向存在歧义，请在高级设置指定。')
        orientation='genes' if col>row or (not row and norm(fields[0]) in ('gene','gene_id','gene_name','genes','symbol','feature_id')) else 'rows'
    require(orientation in ('genes','rows'),'不支持的矩阵方向。')
    return (a.T.tocsr(),cols,ids,'genes') if orientation=='genes' else (a,ids,cols,'rows')

def mex_parts(mm,ff,bb,fn,bn):
    def read(p,n):
        sep=',' if canonical(n).lower().endswith('.csv') else '\t'
        return pd.read_csv(p,header=None,sep=sep,encoding='utf-8-sig',na_filter=False,dtype=str,quoting=csv.QUOTE_NONE)
    features=read(ff,fn);bar=read(bb,bn)
    require(bar.shape[1]==1 and features.shape[1]>=1,'请核对 features 和 barcodes 文件。')
    with mm.open('rb') as h:
        line=h.readline(4096).strip().lower()
        require(line.startswith(b'%%matrixmarket matrix coordinate ') and line.endswith(b' general'),'MTX 应为 Matrix Market 稀疏通用矩阵。')
        for i in range(50000):
            line=h.readline(4096).strip()
            if line and not line.startswith(b'%'):break
        dims=tuple(map(int,line.split()))
        require(len(dims)==3 and dims[:2]==(len(features),len(bar)) and 0<dims[2]<=min(1_000_000_000,mm.stat().st_size//5),'MTX 维度与 features / barcodes 不一致，或非零项过多。')
    from threadpoolctl import threadpool_limits
    with mm.open('rb') as h,threadpool_limits(limits=1):
        m=mmread(h)
    check_values(m.data,'MTX',True)
    return m.astype('int64').T.tocsr(),identifiers(bar[0],'MTX 条码'),features

def r_counts(f,role,opts,transfer):
    require(opts.get('trust_rds') is True,'需要先确认 RDS 来源可信。')
    import r_env
    rscript=shutil.which('Rscript')
    require(rscript,'未找到 Rscript，请安装 R 和对应对象的 R 包或先转为 H5AD。')
    with TemporaryDirectory(dir=f.parent) as td:
        dest=Path(td)
        key='ref_assay' if role=='reference' else 'query_assay'
        arg=opts.get(key) or 'auto'
        require(isinstance(arg,str) and re.fullmatch(r'[a-zA-Z0-9_.-]+',arg),'请核对 R assay 名。')
        cmd=[rscript,'--vanilla',str(Path(__file__).with_name('import_rds.R')),str(f),str(dest),arg,role,'yes' if transfer else 'no']
        r=subprocess.run(cmd,env=r_env.environment(),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=1800,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if r.returncode:
            detail=r.stdout.decode('utf8','replace').replace(str(f),'RDS').replace(td,'temp')
            raise InputError('RDS 读取失败。请核对 counts 表达层与 R 包。'+detail.strip()[-410:])
        meta,key=table(dest/'metadata.csv','metadata.csv','.barcode')
        with (dest/'matrix.mtx').open('rb') as stream:m=mmread(stream)
        with (dest/'genes.csv').open(encoding='utf-8-sig',newline='') as h:
            genes=identifiers([v[0] for v in csv.reader(h)],'RDS 基因名')
        info=(dest/'assay.txt').read_text(encoding='utf8').splitlines()
        return m.T.tocsr(),meta.index,genes,meta,dict(assay=info[0],R=info[1],SeuratObject=info[2] if len(info)>2 else '')

def read_anndata(f,role,opts,mode,integer,warning):
    ref=role=='reference';tag='ref' if ref else 'query'
    layer=opts.get(tag+'_layer')
    meta={}; obsm=None
    with h5py.File(f,'r') as h:
        prep.check_hdf(h)
        legacy=isinstance(h['obs'],h5py.Dataset)
        if legacy:
            require('index' in (h['obs'].dtype.names or ()),'旧版 H5AD 缺少 index 字段。')
            ids=identifiers(h['obs']['index'],'H5AD ID')
        else:ids=prep.read_ids(h['obs'])
        auto=automatic(layer)
        layers=list(h.get('layers',{}))
        if auto:
            if not integer:
                require('X' in h,'均值模式需指定每细胞均值层。')
                layer='X'
                warning.append('每细胞均值模式已选 X，请确认 X 的单位为每细胞均值。')
            else:
                layer=next(iter(match_all(layers,('counts','raw_counts','raw_count','umi_counts','counts_raw'))),None)
                if not layer:layer='X' if 'X' in h else 'raw.X'
        def read(chosen):
            group=h['raw'] if chosen=='raw.X' and 'raw' in h else h
            node={'X':'X','raw.X':'raw/X'}.get(chosen,'layers/'+prep.key_name(chosen))
            if legacy:
                raw=chosen=='raw.X'
                node='raw.X' if raw else node
                vk='raw.var' if raw else 'var'
                require(node in h and vk in h,'旧版 H5AD 缺少表达层或基因索引。')
                gk=opts.get(tag+'_axis') or 'index'
                if gk=='auto':gk='index'
                require(gk in h[vk].dtype.names,'请核对旧版 H5AD 的基因名称字段。')
                genes=identifiers(h[vk][gk],'基因标识')
                data=h[node]
                if isinstance(data,h5py.Group):
                    shape=tuple(map(int,data.attrs.get('h5sparse_shape',())))
                    fmt=prep.text(data.attrs.get('h5sparse_format',''))
                    require(shape==(len(ids),len(genes)) and fmt in ('csr','csc'),'旧版 H5AD 的稀疏矩阵格式不符。')
                    cls=sparse.csr_matrix if fmt=='csr' else sparse.csc_matrix
                    m=cls((data['data'][:],data['indices'][:],data['indptr'][:]),shape=shape)
                    m.check_format(full_check=True)
                    check_values(m.data,chosen,integer)
                    return m.tocsr(),genes
                return prep.read_h5_counts(data,(len(ids),len(genes)),chosen,integer),genes
            require(node in h and 'var' in group,f'{role} 缺少 {chosen} 表达层。')
            key=opts.get(tag+'_axis')
            if automatic(key) or key=='index':genes=prep.read_ids(group['var'])
            else:
                require(prep.key_name(key) in group['var'],f'var 缺少指定基因标识字段 {key}。')
                genes=identifiers(ad.io.read_elem(group['var'][key]),'var 基因标识')
            m=prep.read_h5_counts(h[node],(len(ids),len(genes)),chosen,integer)
            return m,genes
        try:m,genes=read(layer)
        except InputError as err:
            if not (auto and integer and layer=='X' and ('raw/X' in h or 'raw.X' in h) and ('非负' in str(err) or '原始整数' in str(err))):raise
            m,genes=read('raw.X');layer='raw.X'
            warning.append('X 不符合原始计数要求，已改读通过整数检查的 raw.X，请核对来源。')
        # Keep the index by default. Only one-to-one alternatives are eligible.
        # A strong increase in shared coverage is required before recommending one.
        alt_columns={}
        if not legacy and automatic(opts.get(tag+'_axis')):
            vv=h['raw/var'] if layer=='raw.X' else h['var']
            aliases=('gene_symbols','gene_symbol','gene_name','gene_names','symbol','feature_name','gene_ids','gene_id','ensembl_id','ensembl_gene_id','feature_id')
            for key in match_all(vv.keys(),aliases):
                try:ax=identifiers(ad.io.read_elem(vv[key]),'var '+key)
                except (InputError,ValueError,TypeError,KeyError,OSError):continue
                if len(ax)==len(genes) and not ax.equals(genes):alt_columns[key]=ax
        use_xy=not ref or mode=='transfer'
        keys=[]
        if ref:keys+=list(LABEL_KEYS)+[opts.get('label')]
        if use_xy:
            keys+=list(SECTION)+list(DONOR)+[opts.get('section'),opts.get('donor'),opts.get(tag+'_x'),opts.get(tag+'_y'),opts.get('x'),opts.get('y')]+[v for pair in XY for v in pair]
            if not ref:keys+=list(NCELLS)+[opts.get('cells'),'in_tissue']
        for key in match_all(h['obs'].dtype.names if legacy else h['obs'].keys(),[k for k in keys if k]):
            if legacy:
                value=h['obs'][key]
                if 'uns/'+key+'_categories' in h:
                    cat=h['uns/'+key+'_categories'][:]
                    require(np.issubdtype(value.dtype,np.integer) and (value>=-1).all() and (value<len(cat)).all(),'旧版 H5AD 的类别编码不正确。')
                    value=np.asarray([prep.text(cat[k]) if k>=0 else None for k in value],dtype=object)
                elif value.dtype.kind in 'OS':value=[prep.text(v) for v in value]
            else:value=ad.io.read_elem(h['obs'][key])
            if np.ndim(value)==1:meta[key]=value
        xy=opts.get('ref_xy' if ref else 'xy')
        xykey=None
        manual_xy=[not automatic(opts.get(('ref_' if ref else '')+k)) for k in ('x','y')]
        require(manual_xy[0]==manual_xy[1],'手动指定坐标时，请同时指定 X、Y 两列。')
        if use_xy and 'obsm' in h and not any(manual_xy):
            xykey=name_of(h['obsm'].keys(),['spatial','X_spatial','coordinates','xy'],xy,'obsm',not automatic(xy))
            if xykey:
                obsm=h['obsm'][xykey][:] if legacy else ad.io.read_elem(h['obsm'][xykey])
                if isinstance(obsm,pd.DataFrame):
                    require(obsm.index.astype(str).equals(ids),'obsm 坐标行名与矩阵不一致。')
                    obsm=obsm.values
                require(np.shape(obsm)==(len(ids),2),'obsm 坐标应为两列。')
    return m,ids,genes,pd.DataFrame(meta,index=ids),obsm,dict(layer=layer,coordinates=xykey,legacy=legacy,alt_columns=alt_columns)

def read_one(p,plan,role,cfg,warnings):
    opts=plan['options'];ref=role=='reference';tag='ref' if ref else 'query'
    row=plan['matrices'][role];kind=row['kind'];meta=pd.DataFrame();extra=pd.DataFrame()
    path=p/'raw'; files=[path/x for x in row['files']];f=files[0]
    log=dict(kind=kind,files=row['files'].copy());ext=opts.get('labels' if ref else 'coords')
    if row.get('saved'):
        log['saved_reference']=True
        if row.get('prior_species'):log['history_species']=row['prior_species']
        require(ref and not ext,'已处理的参考不接受外部标签。')
    if ext:
        log['files'].append(ext)
        extra,log['id_field']=table(path/ext,plan['sources'][ext]['name'],opts.get(tag+'_id'))
    features=None;obsm=None
    integer=ref or cfg['mode']!='percell'
    if kind=='h5ad':
        m,ids,genes,meta,obsm,details=read_anndata(f,role,opts,cfg['mode'],integer,warnings);log.update(details)
    elif kind in ('CSV','TSV'):
        m,ids,genes,log['orientation']=matrix_text(f,canonical(row['name']).lower(),opts.get(tag+'_orientation'),extra,integer)
    elif kind=='RDS':
        m,ids,genes,meta,details=r_counts(f,role,opts,cfg['mode']=='transfer');log.update(details)
    else:
        require(integer,'10x 或 MTX 为计数数据，请选择总计数或整基因预测模式。')
        if kind=='MTX':
            names=[plan['sources'][k]['name'] for k in row['files']]
            m,ids,features=mex_parts(*files,*names[1:])
        else:
            require(kind=='10x H5','不支持的矩阵。')
            with h5py.File(f,'r') as h:
                prep.check_hdf(h)
                g=h['matrix'];ft=g['features']
                ids=identifiers(g['barcodes'].asstr()[:],'10x 条码')
                features=pd.DataFrame({i:ft[k].asstr()[:] for i,k in enumerate(['id','name','feature_type']) if k in ft})
                if 0 not in features:features[0]=features[1]
                dims=tuple(map(int,g['shape'][:]))
                require(dims==(len(features),len(ids)),'H5 矩阵维度与条码不符。')
                m=sparse.csr_matrix((g['data'][:],g['indices'][:],g['indptr'][:]),shape=dims[::-1])
        if 2 in features:
            m.check_format(full_check=True)
            keep=features[2].to_numpy()=='Gene Expression'
            require(keep.any(),'矩阵没有 Gene Expression 通道。')
            log['excluded_non_gene_features']=int((~keep).sum())
            if not keep.all():m=m[:,keep];features=features.loc[keep].reset_index(drop=True)
        genes=identifiers(features[1 if 1 in features else 0],'10x 基因名',unique=False)
    require(m.shape==(len(ids),len(genes)),'基因与条码数量无法对应矩阵。')
    m=sparse.csr_matrix(m);m.check_format(full_check=True)
    check_values(m.data,role,integer)
    m=m.astype('int64' if integer else 'float64',copy=False)
    m.sum_duplicates();m.eliminate_zeros()
    check_values(m.data,role,integer)
    log['input_rows']=m.shape[0]; log['genes']=m.shape[1]
    if meta.empty:meta=pd.DataFrame(index=ids)
    if ext:
        if not ref and 'in_tissue' in extra.columns:
            flag=pd.to_numeric(extra['in_tissue'],errors='coerce')
            require(flag.isin([0,1]).all(),'in_tissue 必须为 0/1。')
            inside=extra.index[flag==1]
            require(not len(inside.difference(ids)) and not len(ids.difference(extra.index)),'空间矩阵缺少组织内条码，或位置表存在不匹配的样本。')
            mask=ids.isin(inside)
            require(mask.any(),'没有组织内点位。')
            log['outside_tissue']=int((~mask).sum())
            if not mask.all():
                m=m[mask];ids=ids[mask];meta=meta.loc[ids]
                if obsm is not None:obsm=obsm[mask]
            extra=extra.loc[ids]
        if ref and opts.get('allow_missing') is True:
            require(not len(extra.index.difference(ids)),'标签表存在不属于参考矩阵的 ID。')
            extra=extra.reindex(ids)
        require(ids.difference(extra.index).empty and extra.index.difference(ids).empty,
                f'{role} 附表条码未完全匹配，缺 {len(ids.difference(extra.index))}、多 {len(extra.index.difference(ids))}。请检查样本、条码及后缀。')
        extra=extra.loc[ids]
        pair=xy_pair(extra.columns)
        if obsm is not None and pair:
            side_xy=extra[list(pair)].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
            require(np.allclose(obsm,side_xy,rtol=1e-7,atol=1e-7),'矩阵与外部表的坐标不一致。请取消该表，或明确指定要使用的 X、Y 列。')
        for key in extra:
            if key in meta:
                a,b=meta[key].astype(str).to_numpy(),extra[key].astype(str).to_numpy()
                if not np.array_equal(a,b):
                    try:same=np.array_equal(a.astype(float),b.astype(float))
                    except ValueError:same=False
                    require(same,f'附表与矩阵中 {key} 内容不一致。')
            else:meta[key]=extra[key]
    if not ref and 'in_tissue' in meta and 'outside_tissue' not in log:
        flag=pd.to_numeric(meta['in_tissue'],errors='coerce')
        require(flag.isin([0,1]).all(),'in_tissue 必须为 0/1。')
        keep=np.asarray(flag==1)
        log['outside_tissue']=int((~keep).sum())
        if not keep.all():
            m=m[keep];ids=ids[keep];meta=meta.loc[ids]
            if obsm is not None:obsm=obsm[keep]
    if not ref and row.get('unfiltered'):
        require('outside_tissue' in log,'原始 10x 条码矩阵需提供含 in_tissue 的同片位置表，或改选 filtered_feature_bc_matrix。')
    if features is not None:
        alt=identifiers(features[0],'10x 基因 ID',unique=False)
    else:alt=None
    alt_columns=log.pop('alt_columns',{})
    if kind=='h5ad':log['gene_axis']=opts.get(tag+'_axis') if not automatic(opts.get(tag+'_axis')) else 'index'
    return dict(m=m,ids=ids,features=features,genes=genes,alt=alt,alt_columns=alt_columns,meta=meta,xy=obsm,log=log)
