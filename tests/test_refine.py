import contextlib
import io
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from spaanno_refine import refine_projection, refine_tables
from spaanno_refine.cli import entry
from spaanno_refine.tables import make_example, compute


class TestRefine(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.folder = Path(self.root.name) / 'example'
        self.out = Path(self.root.name) / 'output'
        make_example(self.folder)
        self.x = np.ones((7, 2))
        self.xy = np.c_[np.arange(7), np.ones(7)]
        self.p = np.ones((7, 2))
        self.i = np.arange(4)
        self.j = np.array([6, 4])
        self.y = np.full((4, 2), 2.)

    def call(self, **kw):
        args = dict(fit_counts=self.x, xy=self.xy, projection=self.p,
                    visible=self.i, observed=self.y, held=self.j)
        args.update(kw)
        return refine_projection(**args)

    def tab(self, value):
        return pd.read_csv(self.folder/(value+'.csv'), index_col=0, float_precision='round_trip')

    def write(self, value, table):
        table.to_csv(self.folder/(value+'.csv'))

    def test_zero_residual(self):
        np.testing.assert_array_equal(self.call(observed=self.p[self.i]), self.p[self.j])

    def test_held_order_and_buffers(self):
        result = self.call()
        np.testing.assert_array_equal(result, self.call(held=self.j[::-1])[::-1])
        self.p[5] = 10000
        np.testing.assert_array_equal(result, self.call())
        self.assertTrue((result > 1.).all())

    def test_negative_residual_clipping(self):
        self.p[self.i] = 50
        np.testing.assert_array_equal(self.call(observed=np.zeros_like(self.y)), 0.)

    def test_bad_indices(self):
        for bad in [[-1], [2], [4,4], [7], [], [4.0], [False,5], np.array([2**64-1],dtype="uint64")]:
            with self.subTest(value=bad), self.assertRaises(ValueError):
                self.call(held=bad)
        with self.assertRaises(ValueError):
            self.call(visible=[1,2],observed=self.y[:2])

    def test_bad_inputs(self):
        for data in [dict(fit_counts=-self.x),dict(fit_counts=self.x+np.nan),dict(xy=np.ones_like(self.xy)),
                     dict(projection=-self.p),dict(projection=self.p[:,0]),dict(observed=self.p),
                     dict(xy=self.xy[:, :1]),dict(observed=self.y[:,:1]),dict(observed=self.y*1j)]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.call(**data)

    def test_measured_zero(self):
        t = self.tab("observed")
        t.iloc[1,0] = 0.0
        self.write("observed",t)
        report = refine_tables(self.folder,self.out)
        self.assertGreaterEqual(report["measured_zeros"],1)
        final = pd.read_csv(self.out/"completed.csv",index_col=0)
        self.assertEqual(final.iloc[1,0],0.)
        np.testing.assert_array_equal(final[t.notna()].fillna(0), t.fillna(0))
        self.assertEqual(len(ET.parse(self.out/"comparison.svg").getroot())>0,True)

    def test_mask_blocks_held_truth(self):
        expected=compute(self.folder)[4]
        observed=self.tab("observed")
        self.write("counts",pd.concat([self.tab("counts"),observed.fillna(999999.)],axis=1))
        self.write("mask",observed.notna().astype(int))
        with self.assertRaises(ValueError):
            compute(self.folder)
        (self.folder/"observed.csv").unlink()
        np.testing.assert_array_equal(expected,compute(self.folder)[4])

    def test_broken_file_identifiers(self):
        for name in ["coords","counts","projection","observed"]:
            f=self.folder/(name+".csv")
            tmp=f.read_bytes()
            try:
                f.write_bytes(tmp.replace(b's0000',b's0001'))
                with self.assertRaises(ValueError):
                    refine_tables(self.folder,self.out)
                self.assertFalse(self.out.exists())
            finally:
                f.write_bytes(tmp)
        self.write("counts",self.tab("counts").rename(columns={"FitA":"genea"}))
        with self.assertRaises(ValueError):
            compute(self.folder)

    def test_different_masks_and_id_alignment(self):
        z,g,p,_,y,info=compute(self.folder)
        x=self.tab("counts").loc[z.index].to_numpy()
        xy=z[["x","y"]].to_numpy()
        self.assertEqual(len(info['groups']),2)
        for key in ("observed","counts"):
            self.write(key,self.tab(key).iloc[::-1,::-1])
        np.testing.assert_allclose(y,compute(self.folder)[4],atol=2.e-14,rtol=0,equal_nan=True)
        for j in range(2):
            observed=self.tab("observed").loc[z.index,g].to_numpy()[:,j]
            i=np.flatnonzero(np.isfinite(observed))
            h=np.flatnonzero(~np.isfinite(observed))
            np.testing.assert_allclose(y[h,j], refine_projection(x,xy,p[:,[j]],i,observed[i,None],h)[:,0])

    def test_section_isolation(self):
        a=compute(self.folder)[4]
        for key in ("observed","coords","projection","counts"):
            t=self.tab(key)
            second=t.copy()
            second.index="b"+second.index
            if key=="coords":
                t["section"]="a"
                second["section"]="b"
            elif key=="observed":
                second *= 10
            self.write(key,pd.concat([t,second]))
        b=compute(self.folder)[4]
        np.testing.assert_array_equal(a,b[:len(a)])
        self.assertGreater(np.nanmax(abs(b[len(a):]-a)),0)

    def test_no_predictions(self):
        t=self.tab('observed')
        self.write('observed',t.fillna(0))
        with self.assertRaises(ValueError):
            refine_tables(self.folder,self.out)
        self.write('observed',t*float('nan'))
        with self.assertRaises(ValueError):
            refine_tables(self.folder,self.out)

    def test_buffer(self):
        t=self.tab('coords')
        t['role']='use'
        t.iloc[0,2]='buffer'
        self.write('coords',t)
        m=self.tab("observed")
        m.iloc[0]=0.
        self.write("observed",m)
        with self.assertRaises(ValueError):
            compute(self.folder)
        m.iloc[0]=np.nan
        self.write("observed",m)
        refine_tables(self.folder,self.out)
        self.assertTrue(pd.read_csv(self.out/'completed.csv',index_col=0).iloc[0].isna().all())

    def test_cli(self):
        with contextlib.redirect_stdout(io.StringIO()):
            entry(["refine","--input",str(self.folder),"--out-dir",str(self.out)])
        with self.assertRaises(FileExistsError):
            refine_tables(self.folder,self.out)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            entry(["refine","--input",str(self.folder)])

if __name__ == "__main__":
    unittest.main()

