"""Analytic foreground / background controls for the Linux 518 layer experiment."""
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"bench"))
from da2_layers import Renderer, X, inspect, sbs


class Layers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.pipe=Renderer(Path(cls.tmp.name))
        cls.row=dict(shift=.03,conv=.08)

    @classmethod
    def tearDownClass(cls):
        cls.pipe.gl.stopReplay()
        cls.tmp.cleanup()

    def test_flat_and_textured(self):
        d=np.full((1080,1920),.58,"f")
        ref=np.full((1080,3840),32768,"uint16")
        out,info=self.pipe.plan(d,ref,self.row,[(500,500,1)],"assisted")
        self.assertEqual(info["edges"],0)
        np.testing.assert_allclose(out,96/65535,atol=1e-6)
        rgb=np.zeros((1080,1920,3),"u1")
        rgb[:540,::16]=160
        rgb[540:,500:900]=220
        frame,a,code=self.pipe.draw(rgb,out,.03)
        np.testing.assert_array_equal(code,ref)
        # RCAS changes non-flat texels even with a zero displacement. Only
        # compare literal RGB where every tap in its footprint is constant.
        panel=frame[640:960,:,:3]
        for view in np.hsplit(panel,2):
            self.assertLessEqual(int(view[:,:490].max()),1)
            self.assertLessEqual(int(np.abs(view[:,510:890].astype(int)-220).max()),1)
            self.assertLessEqual(int(view[:,910:].max()),1)
        self.assertEqual(inspect(rgb,frame,a)[0],0)

    def test_near_strip(self):
        # A 360px foreground slab on a uniform background. All depths are
        # inside the linear part of the player's comfort compression.
        rgb=np.full((1080,1920,3),(15,100,185),"u1")
        rgb[:,780:1140]=(218,80,10)
        d=np.full((1080,1920),.54,"f")
        d[:,780:1140]=.78
        left,right=779.5,1139.5
        near=1920*.03*.20
        far=1920*.03*(-.04)
        t=np.clip((np.minimum(X-left,right-X)+32)/64,0,1)
        disp=far+(near-far)*t
        off=np.hstack([np.interp(X,X+s*disp,X)-X for s in (1,-1)])
        ref=np.tile(np.rint((off/192+.5)*65535).astype("uint16"),(1080,1))
        coords,stats=self.pipe.plan(d,ref,self.row,[],"split")
        self.assertEqual(stats["edges"],2160)
        self.assertGreater(stats["hard_extreme"],0)
        plain,_=self.pipe.plan(d,ref,self.row,[(791,540,1)],"split")
        np.testing.assert_array_equal(coords,plain)
        frame,a,code=self.pipe.draw(rgb,coords,.03)
        metrics=sbs.measure(a,frame[...,:3],rgb,None)
        self.assertEqual(metrics["fold_pairs"]+metrics["extreme_pairs"],0)
        self.assertEqual(inspect(rgb,frame,a)[0],0)
        for j,s in enumerate((1,-1)):
            sl=slice(1920*j,1920*(j+1))
            src=X+coords[540,sl]
            self.assertGreater(float(np.diff(src).min()),.69)
            self.assertLess(float(np.diff(src).max()),1.74)
            # Foreground keeps its projected width. Neither eye duplicates it.
            near_pixels=np.flatnonzero(frame[540,sl,0]>116)
            self.assertLess(abs(near_pixels[0]-(780+s*near)),1.1)
            self.assertLess(abs(near_pixels[-1]-(1139+s*near)),1.1)
            self.assertTrue(np.all(np.diff(near_pixels)==1))
            outside=(X<left+s*near-2)|(X>right+s*near+2)
            self.assertLessEqual(int(frame[540,sl,0][outside].max()),17)

    def test_reject_invalid(self):
        d=np.full((1080,1920),.7,"f")
        d[0,0]=np.nan
        with self.assertRaises(ValueError):
            self.pipe.plan(d,np.zeros((1080,3840),"uint16"),self.row,[],"split")


if __name__=="__main__":
    unittest.main()
