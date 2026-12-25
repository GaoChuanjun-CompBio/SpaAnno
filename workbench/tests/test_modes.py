"""Exercise every folder mode with the generated examples and small artificial data."""
import io, sys, unittest, tempfile
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import importlib.util
import test_folder_import as support
import bundle_reader as br
import server,prepare
from matrix_import import read_anndata,table
from folder_prepare import gene_axes

class Modes(unittest.TestCase):
    setUp=support.Import.setUp
    scan=support.Import.scan
    job=support.Import.job
    def material(self,part):
        parent=Path(__file__).resolve().parents[1]/'demo'
        if part:parent=parent/part
        return {f:(parent/f).read_bytes() for f in ['ref_in.h5ad','query_in.h5ad']}

    def test_transfer(self):
        p=self.job(self.material('sections'))
        br.save(p/'config.json',dict(server.CONFIG,mode='transfer',grid_width=4))
        r=prepare.prepare(p)
        self.assertEqual((r['spots'],r['cells']),(320,3888))
        self.assertTrue(r['spatial'])

    def test_counts(self):
        p=self.job(self.material(''),auto_genes=True)
        br.save(p/'config.json',dict(server.CONFIG,task='enhance',mode='counts',genes=['AUTO_REFERENCE_PANEL']))
        r=prepare.prepare(p)
        self.assertEqual(len(r['genes']),4)
        self.assertEqual(len(br.load(p/'config.json')['genes']),4)
        self.assertTrue(r['warnings'])

    def test_projection(self):
        p=self.job(self.material(''))
        br.save(p/'config.json',dict(server.CONFIG,task='enhance',mode='projection',genes=['MBP','CUX2']))
        r=prepare.prepare(p)
        self.assertEqual([v['measured'] for v in r['genes']],[False,True])

    def test_percell(self):
        f=support.example()
        f['query.tsv']=f['query.tsv'].replace(b'\t1\t3',b'\t1.25\t3')
        p=self.job(f)
        br.save(p/'config.json',dict(server.CONFIG,task='enhance',mode='percell',genes=['Gene1']))
        r=prepare.prepare(p)
        self.assertEqual(r['spots'],3)
        self.assertEqual(ad.read_h5ad(p/'query.h5ad').X[1,1],1.25)

    def test_no_cell_counts(self):
        f=support.example()
        f['coords.csv']=b'barcode,x,y\npoint1,3,8\npoint2,1,3\npoint3,2,4\n'
        p=self.job(f)
        br.save(p/'config.json',dict(server.CONFIG,task='enhance',mode='counts',genes=['Gene1']))
        with self.assertRaisesRegex(prepare.InputError,'n_cells'):prepare.prepare(p)

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'),'optional Parquet support')
    def test_parquet(self):
        d=pd.DataFrame(dict(barcode=['a','b'],in_tissue=[1,0],pxl_col_in_fullres=[32,11],pxl_row_in_fullres=[1,2]))
        p=self.root/'pos'
        d.to_parquet(p,engine='pyarrow',index=False)
        meta,key=table(p,'tissue_positions.parquet')
        self.assertEqual(key,'barcode')
        self.assertEqual(meta.at['a','pxl_col_in_fullres'],32)

    def test_new_axis_needs_confirmation(self):
        f=support.example()
        f.pop('query.tsv')
        data=ad.AnnData(sparse.csr_matrix(np.ones((3,32),dtype='int32')),
            obs=pd.DataFrame(index=['point1','point2','point3']),
            var=pd.DataFrame({'gene_symbols':['MT-a']+['Gene'+str(i) for i in range(1,32)]},index=['ENSG'+str(i) for i in range(32)]))
        p=self.root/'data.h5ad';data.write_h5ad(p)
        f['query.h5ad']=p.read_bytes()
        folder=self.job(f)
        r=prepare.prepare(folder)
        self.assertEqual(r['shared'],32)
        self.assertTrue(r['warnings'])
        self.assertEqual(r['preprocessing']['query']['gene_axis'],'gene_symbols')

    def test_raw_x(self):
        p=self.root/'x.h5ad'
        a=ad.AnnData(sparse.csr_matrix([[8,4],[7,0]]))
        a.raw=a.copy()
        a.X=a.X.astype('float64')/10
        a.write_h5ad(p)
        notes=[]
        m,_,_,_,_,details=read_anndata(p,'query',{},'reference',True,notes)
        self.assertEqual(details['layer'],'raw.X')
        np.testing.assert_array_equal(m.toarray(),[[8,4],[7,0]])
        self.assertTrue(notes)

    def test_distinct_labels_reference(self):
        f=support.example()
        f['query.tsv']=f['ref.csv']
        p=self.job(f)
        with self.assertRaisesRegex(prepare.InputError,'相同'):prepare.prepare(p)

if __name__=='__main__':unittest.main()
