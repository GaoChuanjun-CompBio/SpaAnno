"""Public, offline import tests. No research matrices or fitted labels required."""
from pathlib import Path
import csv, gzip, io, os, sys, json, unittest, tempfile, tarfile, zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import h5py
from scipy import sparse
import anndata as ad
import bundle_reader as br
import import_session
import server
import prepare
from folder_prepare import check_species,bin_cells
from matrix_import import table,read_one,matrix_text,mex_parts,read_anndata

def compressed(files,tar=False):
    out=io.BytesIO()
    if tar:
        with tarfile.open(mode='w:gz',fileobj=out) as t:
            for name,data in files.items():
                e=tarfile.TarInfo(name);e.size=len(data);t.addfile(e,io.BytesIO(data))
    else:
        with zipfile.ZipFile(out,'w') as z:
            for name,data in files.items():z.writestr(name,data)
    return out.getvalue()

def as_rows(rows,sep=','):
    stream=io.StringIO()
    csv.writer(stream,delimiter=sep,lineterminator='\n').writerows(rows)
    return stream.getvalue().encode()

def example():
    genes=['MT-a']+['Gene'+str(i) for i in range(1,32)]
    r=[str(i).zfill(3) for i in range(20)]
    q=['point3','point2','point1']
    return {
        'ref.csv':as_rows([['id',*genes]]+[[v,*([1+i//10]*len(genes))] for i,v in enumerate(r)]),
        'labels.csv':as_rows([['cell_id','cell_type']]+[[v,'A' if int(v)<10 else 'B'] for v in r[::-1]]),
        'query.tsv':as_rows([['gene',*q]]+[[g,2,1,3] for g in genes],'\t'),
        'coords.csv':as_rows([['barcode','x','y','n_cells'],[q[2],1,3,3],[q[0],2,0,5],[q[1],3,0,7]])
    }

def mex(tag=''):
    return {tag+'matrix.mtx.gz':gzip.compress(b'%%MatrixMarket matrix coordinate integer general\n% notes\n3 2 4\n1 1 3\n2 2 4\n3 1 1\n3 2 2\n'),
      tag+'features.tsv.gz':gzip.compress(b'id1\tA\tGene Expression\nid2\tB\tGene Expression\nid3\tProtein\tAntibody Capture\n'),
      tag+'barcodes.tsv.gz':gzip.compress(b'B1\nB2\n')}

class Import(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.pool=import_session.Pool(self.root)
        self.addCleanup(self.pool.expire,True)

    def scan(self,entries):
        batch=self.pool.new([dict(name=n,size=len(d)) for n,d in entries.items()])
        key=batch['key'];b=self.pool.get(key)
        for i,f in enumerate(batch['files']):
            self.pool.upload(key,i,io.BytesIO(entries[f]),len(entries[f]))
        answer=br.Reader(b['p']).scan()
        br.save(b['p']/'scan.json',answer)
        b['state']='scanned';self.k=key
        return answer

    def job(self,files=None,**opts):
        data=self.scan(files or example())
        mats={m['id']:m for m in data['matrices']}
        ref=mats[data['reference']];q=mats[data['query']]
        o=dict(key=self.k,reference=ref['id'],query=q['id'],labels=ref['labels'],coords=q['coords'],drop_empty=True)
        o.update(opts)
        p=self.root/'job';p.mkdir()
        self.pool.stage(p,o)
        br.save(p/'config.json',dict(server.CONFIG))
        return p

    def test_archive_no_extraction_by_name(self):
        entries=example();entries['test_labels.csv']=b'id,test\n0,9'
        p=self.job({'data.zip':compressed({'study.tar.gz':compressed(entries,tar=True)})})
        self.assertEqual(len(br.load(p/'input_plan.json')['sources']),4)
        result=prepare.prepare(p)
        self.assertEqual((result['cells'],result['spots'],result['shared']),(20,3,32))
        self.assertFalse((self.root/'ref.csv').exists())
        q,r=(ad.read_h5ad(p/s) for s in ['query.h5ad','reference.h5ad'])
        self.assertEqual(r.obs_names[0],'000')
        self.assertEqual(str(r.obs.cell_type.iloc[0]),'A')
        self.assertEqual(q.obs_names[0],'point3')
        np.testing.assert_array_equal(q.obsm['spatial'],[[2,0],[3,0],[1,3]])
        np.testing.assert_array_equal(q.X.toarray()[:,1],[2,1,3])
        self.assertEqual(result['preprocessing']['query']['orientation'],'genes')

    def test_traversal(self):
        for name in ('../outside.csv','/absolute','D:/tmp','x/../../m'):
            with self.subTest(name=name),self.assertRaises(ValueError):br.virtual(name)
        with self.assertRaises(ValueError):self.scan({'batch.zip':compressed({'../x.h5ad':b'x'})})

    def test_expanded_limit(self):
        folder=self.root/'files';folder.mkdir()
        reader=br.Reader(folder);reader.left=16
        with self.assertRaises(ValueError):reader.copy(io.BytesIO(b'0'*17))

    def test_10x(self):
        f=mex('GSM100_')
        f['GSM100_tissue_positions_list.csv.gz']=gzip.compress(b'B1,1,1,2,3,4\nB2,0,5,6,7,8\n')
        p=self.job({'ref.csv':example()['ref.csv'],'labels.csv':example()['labels.csv'],**f})
        x=read_one(p,br.load(p/'input_plan.json'),'query',dict(server.CONFIG),[])
        self.assertEqual(x['ids'].tolist(),['B1'])
        self.assertEqual(x['log']['excluded_non_gene_features'],1)
        self.assertEqual(x['log']['outside_tissue'],1)
        np.testing.assert_array_equal(x['m'].toarray(),[[3,0]])
        self.assertEqual(x['meta'].pxl_col_in_fullres.iloc[0],'4')

    def test_no_cross_sample(self):
        v=self.scan({**mex('GSM100_'),'GSM101_tissue_positions.csv':b'barcode,x,y\nB1,1,2\nB2,2,3\n'})
        self.assertEqual(v['matrices'][0]['coords'],'')
        v=self.scan({'sample_A/query.csv':example()['query.tsv'],'sample_B/coords.csv':example()['coords.csv']})
        self.assertFalse(v['matrices'][0]['coords'])
        v=self.scan({'a/query.csv':example()['query.tsv'],'b/query.csv':example()['query.tsv']})
        self.assertFalse(v['query'])

    def test_raw_requires_tissue(self):
        inputs={'raw_feature_bc_matrix/'+k:v for k,v in mex().items()}
        p=self.job({'ref.csv':example()['ref.csv'],'labels.csv':example()['labels.csv'],**inputs})
        with self.assertRaisesRegex(prepare.InputError,'in_tissue'):
            read_one(p,br.load(p/'input_plan.json'),'query',dict(server.CONFIG),[])

    def test_mtx_missing_sidecar(self):
        group=mex();del group['features.tsv.gz']
        out=self.scan(group)
        self.assertFalse(out['matrices']);self.assertTrue(out['notes'])

    def test_invalid_threshold(self):
        p=self.job(query_genes='999')
        with self.assertRaisesRegex(prepare.InputError,'质控'):prepare.prepare(p)

    def test_row_filter_and_audit(self):
        p=self.job(query_umi='42')
        r=prepare.prepare(p)
        self.assertEqual(r['spots'],2)
        self.assertEqual(r['preprocessing']['query']['removed']['low_counts'],1)
        self.assertTrue(r['warnings'])

    def test_ref_drop_explicit(self):
        f=example();f['labels.csv']=f['labels.csv'].replace(b'010,B\n',b'')
        p=self.job(f)
        with self.assertRaises(prepare.InputError):prepare.prepare(p)
        plan=br.load(p/'input_plan.json');plan['options']['allow_missing']=True;br.save(p/'input_plan.json',plan)
        self.assertEqual(prepare.prepare(p)['cells'],19)

    def test_ambiguous_labels(self):
        f=example();f['labels.csv']=b'cell_id,cell_type,subclass\n'+b''.join(v+b',abc\n' for v in f['labels.csv'].splitlines()[1:])
        p=self.job(f)
        with self.assertRaisesRegex(prepare.InputError,'多列'):prepare.prepare(p)
        plan=br.load(p/'input_plan.json');plan['options']['label']='cell_type';br.save(p/'input_plan.json',plan)
        self.assertEqual(prepare.prepare(p)['cells'],20)

    def test_barcode_mismatch(self):
        f=example();f['coords.csv']=f['coords.csv'].replace(b'point1',b'point0')
        p=self.job(f)
        with self.assertRaisesRegex(prepare.InputError,'条码'):prepare.prepare(p)

    def test_duplicate_ids(self):
        f=example();f['coords.csv']=f['coords.csv'].replace(b'point1',b'point2')
        p=self.job(f)
        with self.assertRaisesRegex(prepare.InputError,'重复'):prepare.prepare(p)

    def test_non_integer(self):
        f=example();f['query.tsv']=f['query.tsv'].replace(b'\t1\t3',b'\t1.2\t3')
        p=self.job(f)
        with self.assertRaises(prepare.InputError):prepare.prepare(p)

    def test_species(self):
        def obj(genes):return dict(genes=pd.Index(genes),alt=None,log={})
        a=['Abc'+str(i) for i in range(30)];b=[k.upper() for k in a]
        with self.assertRaisesRegex(prepare.InputError,'物种'):
            check_species(obj(a),obj(b),{},'reference',[])
        with self.assertRaisesRegex(prepare.InputError,'物种'):
            check_species(obj(['ENSMUSG0001','ENSMUSG0002']),obj(['ENSG123','ENSG456']),{'same_species':True},'reference',[])
        q=obj(b)
        check_species(obj(a),q,{'same_species':True,'align_case':True},'projection',[])
        self.assertEqual(q['genes'].tolist(),a)

    def test_hdf_link_safety(self):
        p=self.root/'data.h5'
        with h5py.File(p,'w') as h:
            h['X']=np.arange(5);h['counts']=h['X']
            g=h.create_group('layers');g['counts']=h['X']
            prepare.check_hdf(h)
            g['loop']=g
            with self.assertRaises(prepare.InputError):prepare.check_hdf(h)
            del g['loop'];g['external']=h5py.ExternalLink('absent.h5','/matrix')
            with self.assertRaises(prepare.InputError):prepare.check_hdf(h)

    def test_select_counts_and_conflicting_coords(self):
        loc=self.root/'x.h5ad'
        a=ad.AnnData(sparse.csr_matrix(np.full((3,32),0.4)),
            obs=pd.DataFrame(index=['point1','point2','point3']),var=pd.DataFrame(index=['MT-a']+['Gene'+str(i) for i in range(1,32)]))
        a.layers['counts']=sparse.csr_matrix(np.ones(a.shape,dtype='int64'))
        a.obsm['spatial']=np.arange(6).reshape(3,2);a.write_h5ad(loc)
        f=example();del f['query.tsv'];f['query.h5ad']=loc.read_bytes()
        p=self.job(f)
        plan=br.load(p/'input_plan.json')
        self.assertEqual(prepare.prepare(p)['preprocessing']['query']['layer'],'counts')
        idx=next(z['id'] for z in self.pool.report(self.k)['tables'] if z['name']=='coords.csv')
        new=self.root/'new';new.mkdir()
        view=self.pool.report(self.k)
        self.pool.stage(new,dict(key=self.k,reference=view['reference'],query=view['query'],coords=idx))
        with self.assertRaisesRegex(prepare.InputError,'坐标不一致'):
            read_one(new,br.load(new/'input_plan.json'),'query',dict(server.CONFIG),[])

    def test_grid_membership(self):
        q=ad.AnnData(sparse.csr_matrix([[1,1],[1,2],[3,1],[1,1]]),
           obs=pd.DataFrame({'section':['A','A','B','B']},index=['c1','c2','c3','c4']))
        q.obsm['spatial']=np.array([[0.,0.],[10.,0.],[0.,0.],[20.,0.]])
        new=bin_cells(q,{'grid_width':100},server.CONFIG,[],self.root,{})
        np.testing.assert_array_equal(new.X.toarray(),[[2,3],[4,2]])
        self.assertEqual(pd.read_csv(self.root/'grid_membership.csv').included.sum(),4)

    def test_rds_requires_confirmation(self):
        with self.assertRaisesRegex(ValueError,'RDS'):self.job({'ref.rds':b'no','query.rds':b'no'})

    def test_history_identifier(self):
        view=self.scan(example())
        with self.assertRaises(ValueError):self.pool.stage(self.root,dict(key=self.k,reference='saved_../../ref',query=view['query']))
        self.assertEqual(self.pool.references(),[])

if __name__=='__main__':unittest.main()
