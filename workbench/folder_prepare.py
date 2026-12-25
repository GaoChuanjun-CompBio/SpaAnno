"""Explicit, auditable preprocessing for file sets. Separates input QC from model selection."""
from pathlib import Path
import os, json, math, re, csv, sys, shutil
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scipy import sparse
import anndata as ad
import bundle_reader as br
import prepare
from prepare import require,InputError,identifiers
from matrix_import import read_one,name_of,automatic

def number(opts,key,default=0,hi=1e12,positive=False,integer=True):
    v=opts.get(key)
    if v is None or v=='':v=default
    try:v=float(v)
    except (ValueError,TypeError):raise InputError('参数需要数字 '+key)
    require(math.isfinite(v) and (v>0 if positive else v>=0) and v<=hi and (not integer or v.is_integer()),'请检查数值范围 '+key)
    return int(v) if integer else v


def detect_species(genes):
    if genes is None:return ''
    k=genes[:3000].str.upper()
    for name,pat in [('mouse',r'^ENSMUSG\d+'),('human',r'^ENSG\d+'),('rat',r'^ENSRNOG\d+')]:
        if k.str.match(pat).sum()>=max(2,min(10,len(k)*.3)):return name
    return ''

def check_species(ref,query,opts,mode,warn):
    kinds=[]
    for tag,obj in [('ref',ref),('query',query)]:
        hints={detect_species(col) for col in [obj['alt'],obj['genes'],*obj.get('alt_columns',{}).values()]}-{''}
        require(len(hints)<2,'同一输入的基因名称和基因 ID 提示不同物种，请核实来源。')
        native=next(iter(hints),'') or obj['log'].get('species_hint','')
        history=obj['log'].get('history_species')
        manual=opts.get(tag+'_species') or ''
        require(not(history and manual and history!=manual),'历史参考与手选物种不符。请更换参考。')
        manual=manual or history or ''
        require(manual in ('','human','mouse','rat','other'),'未知物种选项。')
        require(not (manual and native and manual!=native),f'{tag} 的 Ensembl ID 提示 {native}，与所选物种不符。请更换输入或复核物种。')
        obj['log']['species']=native or manual or 'unknown'
        obj['log']['species_evidence']='IDs' if native else 'history' if history else 'user' if manual else 'none'
        kinds.append(native or manual)
    require(not all(kinds) or kinds[0]==kinds[1],'两份数据的物种不同，不能用大小写或同名基因替代同物种参考。')
    a,b=ref['genes'],query['genes']
    exact=len(a.intersection(b));folded=len(a.str.upper().intersection(b.str.upper()))
    query['log']['shared_case_sensitive']=exact
    query['log']['shared_case_folded']=folded
    rescue=folded>=20 and exact<.45*folded
    if rescue and (not all(kinds) or kinds[0]=='other') and not opts.get('same_species'):
        raise InputError(f'按大小写精确匹配仅 {exact} 个基因，忽略大小写有 {folded} 个。请先核实物种，在高级设置中分别注明物种或确认同物种，不能仅凭基因名判断。')
    if mode!='reference' and opts.get('align_case') is True:
        require((all(kinds) and kinds[0]==kinds[1] and kinds[0]!='other') or opts.get('same_species') is True,'统一大小写前，请先核实两个数据集为同一物种。')
        unique=a[~a.str.upper().duplicated(False)]
        mapping=dict(zip(unique.str.upper(),unique))
        ids=b.str.upper()
        multi=ids.duplicated(False)
        new=pd.Index([g if multi[i] else mapping.get(h,g) for i,(g,h) in enumerate(zip(b,ids))])
        require(new.is_unique,'大小写调整造成了重复，已停止。')
        n=int((b!=new).sum())
        if n:
            warn.append(f'按已确认的同物种设置，调整了 {n} 个唯一空间基因的大小写以匹配参考，请使用参考中的名称填写目标。')
            query['log']['case_changes']=n
            query['genes']=new
    elif rescue and mode!='reference':
        raise InputError('基因大小写差异明显。请核实物种并在高级设置允许匹配唯一基因的大小写。')
    elif rescue:
        warn.append(f'检测到命名大小写差异。参考注释将按已有规则匹配 {folded} 个名称，请确认物种。')


def gene_axes(ref,query,mode,o,warn):
    def axis(x):return x.str.upper() if mode=='reference' else x
    def options(obj,k):
        if obj['alt'] is None:return [('index',obj['genes']),*obj.get('alt_columns',{}).items()]
        key=o.get(k+'_axis')
        choices=[]
        for n,x in [('name',obj['genes']),('id',obj['alt'])]:
            if not automatic(key) and n!=key:continue
            d=axis(x).duplicated(False)
            if d.any() and n=='name':x=pd.Index(np.where(d,obj['alt'],x))
            if not axis(x).is_unique:continue
            choices.append((n,x))
        require(choices,'10x 特征有重名，且没有可用的唯一基因 ID。')
        return choices
    left=options(ref,'ref');right=options(query,'query')
    vals=[(len(axis(a).intersection(axis(b))),ak,bk,a,b) for ak,a in left for bk,b in right]
    original=max((v for v in vals if v[1] not in ref.get('alt_columns',{}) and v[2] not in query.get('alt_columns',{})),key=lambda row:row[0])
    chosen=max(vals,key=lambda row:row[0])
    if chosen[0]<max(2,2*original[0]):chosen=original
    count,ak,bk,genes,targets=chosen
    require(count or o.get('align_case') is True,'基因没有交集。请检查物种、符号、Ensembl ID 及矩阵方向。')
    for key,g,x in [(ak,genes,ref),(bk,targets,query)]:
        if x['alt'] is not None:
            x['log']['gene_axis']=key
            if key=='name' and not x['genes'].equals(g):
                x['log']['ambiguous_names_to_id']=int((x['genes']!=g).sum())
        if key in x.get('alt_columns',{}):
            x['log']['species_hint']=detect_species(x['genes'])
            x['log']['gene_axis']=key
            warn.append(f'使用 H5AD 的唯一基因列 {key}，匹配数由 {original[0]} 提高到 {count}，请核实基因标识。')
        x['genes']=g
    check_species(ref,query,o,mode,warn)
    count=len(axis(ref['genes']).intersection(axis(query['genes'])))
    if count<min(20,len(genes),len(targets)) or count<.03*min(len(genes),len(targets)):
        warn.append(f'仅匹配到 {count} 个基因，请确认参考与空间数据的物种和基因标识。')

def get_metadata(x,role,c,o,warn):
    df=x['meta'];record=x['log']
    ref=role=='reference';transfer=c['mode']=='transfer'
    fields=record['fields']={}
    frame=pd.DataFrame(index=x['ids'])
    def get(name,manual,aliases,required=False,strict=False):
        key=name_of(df,aliases,manual,name,required,strict)
        if key:
            fields[name]=key;frame[name]=df[key].to_numpy()
    if ref:get('cell_type',o.get('label'),br.LABEL_KEYS,True,True)
    if not ref or transfer:
        get('section',o.get('section'),br.SECTION,transfer or not automatic(o.get('section')))
        if 'section' not in frame:frame['section']='1'
        if transfer:get('donor',o.get('donor'),br.DONOR,ref)
        if not ref and not o.get('grid'):
            get('n_cells',o.get('cells'),br.NCELLS,False)
            if c['mode']=='counts':
                require('n_cells' in frame,'局部恢复需要每个点的实测细胞数 n_cells。可补充带细胞数的坐标表，或将分割后的单细胞聚成网格。没有细胞数可选择整基因预测。')
            elif 'n_cells' in frame:
                a=pd.to_numeric(frame['n_cells'],errors='coerce')
                if not (np.isfinite(a)&(a>0)&(a==np.floor(a))).all():
                    frame.drop(columns=['n_cells'],inplace=True)
                    fields.pop('n_cells')
        if x['xy'] is None:
            prefix='ref_' if ref else ''
            k1,k2=o.get(prefix+'x'),o.get(prefix+'y')
            pair=br.xy_pair(df.columns) if automatic(k1) and automatic(k2) else (k1,k2)
            if pair:
                require(pair[0]!=pair[1] and all(k in df for k in pair),'x、y 请指定两列不同的有效坐标。')
                fields['coordinates']=list(pair)
                x['xy']=df[list(pair)].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
                if br.norm(pair[0])=='array_col':warn.append('采用阵列列号和行号，距离与原始物理坐标不一定一致，请复核。')
        if x['xy'] is not None:
            x['xy']=np.asarray(x['xy'],dtype=float)
            require(x['xy'].shape==(len(frame),2) and np.isfinite(x['xy']).all(),'坐标需为有限的 x、y 两列。')
        elif c['mode']!='reference' or o.get('grid'):raise InputError('该模式需要空间坐标，请补充坐标表，或在高级设置指定 x、y。')
        if o.get('grid') and not ref:
            aliases=br.match_all(df.columns,br.NCELLS)
            if not automatic(o.get('cells')) and o['cells'] in df:aliases.append(o['cells'])
            for k in aliases:
                existing=pd.to_numeric(df[k],errors='coerce')
                require((existing==1).all(),'目标已有每点细胞数，不应再次按单个细胞分箱。')
        if transfer and not ref and not o.get('grid'):
            require('in_tissue' not in df and not any('pxl_' in str(k) for k in fields.get('coordinates',[])),'切片训练要求整数网格索引，请勿使用 Visium 像素坐标。')
    return frame

def qc(x,role,opts,c,warnings):
    rec=x['log'];tag='ref' if role=='reference' else 'query'
    frame=get_metadata(x,role,c,opts,warnings)
    m=x['m'];tot=np.asarray(m.sum(1)).ravel()
    require(len(tot)>0,'空间表内没有可分析点位。')
    detect=np.diff(m.indptr)
    low=number(opts,tag+'_umi');ng=number(opts,tag+'_genes')
    mt=number(opts,tag+'_mito',100,100,integer=False)
    if tag=='query' and c['mode']=='percell':
        require(low==0 and mt==100,'每细胞均值不适用原始总计数及线粒体比例筛选。')
    is_mt=x['genes'].str.upper().str.startswith('MT-')
    pct=None
    if is_mt.any():
        mito=np.asarray(m[:,is_mt].sum(1)).ravel()
        pct=np.divide(100.*mito,tot,out=np.zeros(len(tot)),where=tot>0)
    require(mt>=100 or pct is not None,'未识别到 MT- 或 mt- 基因，不能使用线粒体阈值。请改用基因符号或关闭该项。')
    ok=np.ones(m.shape[0],bool)
    counts={}
    def discard(k,test):
        counts[k]=int((ok&test).sum())
        ok[test]=False
    if tag=='ref':
        lab=frame.cell_type
        invalid=lab.isna().to_numpy() | lab.astype(str).str.strip().str.casefold().isin(['','na','n/a','nan','none','null','<na>']).to_numpy()
        require(not invalid.any() or opts.get('allow_missing') is True,'参考中有缺失标签。请补全或明确勾选排除未标注细胞。')
        discard('unlabelled',invalid)
    if opts.get('drop_empty') is True:discard('zero',tot<=0)
    discard('low_counts',tot<low)
    discard('low_genes',detect<ng)
    if mt<100:discard('mitochondrial',pct>mt)
    require(ok.any(),f'{role} 质控后为空，请调整阈值。')
    rec.update(before_qc=len(tot),after_qc=int(ok.sum()),removed=counts,
               median_counts=float(np.median(tot)),median_genes=float(np.median(detect)),
               median_mt_percent=float(np.median(pct)) if pct is not None else None,
               mt_features=int(is_mt.sum()),thresholds=dict(min_counts=low,min_genes=ng,max_mito_percent=mt))
    if not ok.all():
        warnings.append(('参考细胞' if tag=='ref' else '空间行')+f'质控移除 {int((~ok).sum())} 行，请核对阈值和保留量。')
        m=m[ok];frame=frame.iloc[ok].copy()
        if x['xy'] is not None:x['xy']=x['xy'][ok]
    if tag=='ref':
        min_cells=number(opts,'min_ref_cells')
        if min_cells:
            keep=np.asarray((m>0).sum(0)).ravel()>=min_cells
            require(keep.any(),'基因过滤后没有参考特征。')
            rec['removed_genes']=int((~keep).sum());m=m[:,keep];x['genes']=x['genes'][keep]
            if not keep.all():warnings.append(f'按参考检出细胞数剔除 {int((~keep).sum())} 个参考基因，空间实测零值保留。')
    if 'section' in frame:identifiers(frame['section'],'切片编号',False)
    if 'donor' in frame:identifiers(frame['donor'],'供体编号',False)
    obj=ad.AnnData(m,obs=frame,var=pd.DataFrame(index=x['genes']))
    if x['xy'] is not None:obj.obsm['spatial']=x['xy']
    return obj

def bin_cells(q,o,c,warnings,dest,log):
    require('spatial' in q.obsm and c['mode']!='percell','仅支持带坐标的单细胞总计数聚合。')
    width=number(o,'grid_width',100,positive=True,integer=False)
    lower=number(o,'min_grid',1,positive=True)
    if c['mode']=='transfer':
        require(width==c['grid_width'],'训练和目标网格大小必须相同，单位须一致。')
    xy=q.obsm['spatial']/width
    require((np.abs(xy)<2**52).all(),'请核对坐标和网格边长。')
    grid=np.floor(xy).astype('int64')
    codes,nodes=pd.factorize(pd.MultiIndex.from_arrays([q.obs.section.astype(str),grid[:,0],grid[:,1]]),sort=True)
    n=np.bincount(codes);chosen=n>=lower
    require(chosen.sum()>1,'保留网格少于两个，请减小边长或每格最少细胞数。')
    ids=np.array([f'grid_{k+1}' for k in range(len(n))])
    a=sparse.csr_matrix((np.ones(len(codes),dtype=np.int64),(codes,np.arange(len(codes)))),shape=(len(n),q.n_obs))
    props=pd.DataFrame(dict(section=nodes.get_level_values(0),n_cells=n),index=ids)
    if 'donor' in q.obs:
        groups=q.obs.donor.groupby(codes,sort=True)
        require((groups.nunique()==1).all(),'同一网格混合多个供体，请指定不同的切片编号。')
        props['donor']=groups.first().to_numpy()
    values=(a[chosen]@q.X).tocsr()
    result=ad.AnnData(values,obs=props.loc[chosen].copy(),var=q.var.copy())
    result.obsm['spatial']=np.column_stack([nodes.get_level_values(i) for i in (1,2)])[chosen].astype(float)
    with (dest/'grid_membership.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['cell_id','grid_id','included'])
        writer.writerows((safe_cell(v),ids[k],int(chosen[k])) for v,k in zip(q.obs_names,codes))
    log['grid']=dict(width=width,min_cells=lower,origin=[0,0],total_grids=len(n),kept_grids=int(chosen.sum()),kept_cells=int(n[chosen].sum()),median_cells=float(np.median(n[chosen])))
    warnings.append(f'已按切片聚合单细胞，边长 {width:g}，保留 {n[chosen].sum()} 个细胞和 {int(chosen.sum())} 个网格。请确认坐标单位。')
    return result

def safe_cell(s):
    return "'"+s if s.startswith(('=','+','-','@')) else s

def canon(obj,src,c,warnings):
    meta={k:obj.obs[k].to_numpy() for k in obj.obs}
    if 'spatial' in obj.obsm:meta['xy']=obj.obsm['spatial']
    required=['cell_type'] if src=='reference' else ['section']
    if c['mode']=='transfer':required+=['donor','section'] if src=='reference' else ['donor']
    if 'n_cells' in meta or (src=='query' and c['mode']=='counts'):required.append('n_cells')
    obj.obs=pd.DataFrame(index=obj.obs_names)
    return prepare.normalize(None,None,src,c,prepare.settings(c),None,warnings,prepared=(obj,meta,required))

def folder(job,c,warnings):
    plan=br.load(job/'input_plan.json');o=plan['options'];src=plan['sources']
    for k,info in src.items():info['sha256']=br.sha(job/'raw'/k)
    require(src[plan['matrices']['reference']['id']]['sha256']!=src[plan['matrices']['query']['id']]['sha256'],'两个矩阵文件内容相同，请提供独立的参考。')
    left=read_one(job,plan,'reference',c,warnings)
    right=read_one(job,plan,'query',c,warnings)
    gene_axes(left,right,c['mode'],o,warnings)
    ref=qc(left,'reference',o,c,warnings);query=qc(right,'query',o,c,warnings)
    lr=left['log'];lq=right['log']
    del left,right
    if o.get('grid'):
        require(not ('outside_tissue' in lq) and 'feature_bc_matrix' not in plan['matrices']['query']['name'].casefold(),'请只将已分割单细胞按网格聚合，不能把 Visium 点位当作细胞。')
        query=bin_cells(query,o,c,warnings,job,lq)
    if c['task']=='annotate' and o.get('drop_empty') is True:
        axis=lambda a:a if c['mode']=='transfer' else a.str.upper()
        a,b=axis(ref.var_names),axis(query.var_names)
        good=(np.asarray(ref.X.sum(axis=0)).ravel()>0)&~a.duplicated(keep=False)
        if c['mode']=='reference':good &= ~a.str.lower().str.startswith(('blank','negcontrol','negativecontrol','empty','unused'))
        shared=b.isin(a[good])
        ok=np.asarray(query.X[:,shared].sum(axis=1)).ravel()>0
        require(ok.sum()>=2,'参考与空间数据的有效共有基因不足，请检查物种和基因标识。')
        if not ok.all():
            lq['empty_shared']=int((~ok).sum())
            if 'grid' in lq:
                retained=set(query.obs_names[ok])
                with (job/'grid_membership.csv').open('r',encoding='utf-8',newline='') as a1, (job/'grid_final.csv').open('w',encoding='utf-8',newline='') as b1:
                    rd=csv.reader(a1);wr=csv.writer(b1);wr.writerow(next(rd))
                    wr.writerows((cell,g,int(g in retained)) for cell,g,flag in rd)
                os.replace(job/'grid_final.csv',job/'grid_membership.csv')
                lq['grid']['kept_grids']=int(ok.sum())
                lq['grid']['kept_cells']=int(query.obs.n_cells.iloc[ok].sum())
                lq['grid']['median_cells']=float(query.obs.n_cells.iloc[ok].median())
            warnings.append(f'另有 {int((~ok).sum())} 个点在有效共有基因上无计数，已按设置移除。')
            query=query[ok].copy()
    if o.get('auto_genes') and c['task']=='enhance':
        common=ref.var_names.intersection(query.var_names,sort=False)
        gene_mask=~common.str.lower().str.startswith(('mt-','blank','negcontrol','negativecontrol','unused','empty'))
        common=common[gene_mask];require(len(common)>=3,'共有基因太少，请手工选择目标基因。')
        ids=ref.var_names.get_indexer(common)
        rows=ref.X[:,ids].tocsr()
        groups,categories=pd.factorize(ref.obs.cell_type,sort=True)
        tot=np.asarray(rows.sum(1)).ravel()
        factors=1e4/np.maximum(tot,1)/np.bincount(groups)[groups]
        prof=(sparse.csr_matrix((factors,(groups,np.arange(len(groups)))))@rows).toarray()
        stat=np.log1p(prof).var(0)
        best=[common[i] for i in np.argsort(-stat,kind='stable') if stat[i]>0 and not common[i].startswith('-')][:min(4,len(common)-2)]
        require(best,'请手动填写目标基因，参考表达之间缺少可区分信号。')
        c['genes']=best
        warnings.append('自动建议的目标基因来自参考细胞类型间的差异，仅用于试用。请确认后再计算。')
    for k,v in [('label_key','cell_type'),('xy_key','spatial'),('section_key','section'),('donor_key','donor'),('cells_key','n_cells'),('reference_layer','auto'),('query_layer','auto')]:c[k]=v
    ref=canon(ref,'reference',c,warnings); query=canon(query,'query',c,warnings)
    lr.update(retained=ref.n_obs,output_genes=ref.n_vars);lq.update(retained=query.n_obs,output_genes=query.n_vars)
    details={'version':1,'reference':lr,'query':lq,'options':o,'sources':src,'targets':c['genes']}
    br.save(job/'preprocessing.json',details)
    br.save(job/'config.json',c)
    return ref,query,dict(reference=lr,query=lq)
