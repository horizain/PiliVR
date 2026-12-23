"""Offline tests for causal layers, cut/reset behavior and binocular orientation."""
from pathlib import Path
import sys
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"bench"))
from da2_history import AGES, H, W, History, Source, feather
from da2_history_control import HALF, known_background, occlude
from da2_history_eval import audit
from da2_history_lookahead import extra


class HistoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)
        y,x = np.ogrid[:H,:W]
        texture = (120+55*np.sin(.43*x)+29*np.cos(.37*y)).astype('u1')
        cls.bg = np.stack([texture,255-texture,texture],axis=2)

    def assert_fallback(self, result, base):
        ctrl,image,t,e = result
        self.assertFalse(len(t["id"]))
        self.assertFalse(e["age"].any())
        np.testing.assert_array_equal(ctrl,base)
        np.testing.assert_array_equal(image,base)

    def test_motion_both_ways(self):
        for direction in (1,-1):
            pipe = History()
            first,original,ref = occlude(self.bg,960+direction*26)
            pipe.process(first,original,ref,-1)
            self.assert_fallback(pipe.process(first,original,ref,0),original)
            scene,base,code = occlude(self.bg,960)
            ctrl,img,t,e = pipe.process(scene,base,code,1)
            self.assertGreater((e["age"]==1).sum(),970)
            self.assertTrue((e["eye"][t['id']]==int(direction<0)).all())
            views = (base,ctrl,img)
            mask = audit(views,t,e,[first,first])
            self.assertLessEqual(np.max(np.abs(e['x'][e['age']>0]-(960-direction*HALF))),3)
            score = known_background(self.bg,None,960,direction,views,mask)
            self.assertGreater(score.count['used_mae'],4500)
            rows = score.rows()
            self.assertLess(rows['history']['used_mae'],rows['518']['used_mae'])
            self.assertLess(rows['history']['used_mae'],rows['extend']['used_mae'])
            # Pixels at or inside the fixed foreground projection must not change.
            edge = 960-direction*HALF+direction*7
            col = edge if direction==1 else edge+W-1
            self.assertFalse(mask[:,col].any())

    def test_discontinuities_and_static(self):
        first = occlude(self.bg,990)
        next_frame = occlude(self.bg,960)
        for frame,cut in ((1,True),(2,False),(0,False)):
            pipe = History(confirm=False)
            pipe.process(*first,0)
            self.assert_fallback(pipe.process(*next_frame,frame,cut),next_frame[1])
            self.assert_fallback(pipe.process(*next_frame,frame+1),next_frame[1])
            self.assertEqual(len(pipe.past),2)

    def test_no_matching_background(self):
        pipe = History()
        older = occlude(np.full_like(self.bg,8),992)
        pipe.process(*older,-1)
        pipe.process(*older,0)
        now = occlude(self.bg,960)
        self.assert_fallback(pipe.process(*now,1),now[1])

    def test_second_observation_and_cut(self):
        old = occlude(self.bg,999)
        now = occlude(self.bg,960)
        pipe = History()
        pipe.process(*old,0)
        self.assert_fallback(pipe.process(*now,1),now[1])
        # Same visible collar, different colours in the previously hidden
        # region. A motion check on the collar alone cannot reject this.
        changed = self.bg.copy()
        changed[:,810:822] = [255,255,255]
        pipe.process(*occlude(changed,999),2,cut=True)
        pipe.process(*old,3)
        self.assert_fallback(pipe.process(*now,4),now[1])
        pipe.process(*old,5,cut=True)
        pipe.process(*old,6)
        self.assert_fallback(pipe.process(*now,7,cut=True),now[1])

    def test_future_is_separate_and_never_overwrites(self):
        other = occlude(self.bg,1000)
        now = occlude(self.bg,960)
        pipe = History()
        _,image,_,e = pipe.process(*now,0)
        one,_,_ = extra(now[0],[other[0]],image,now[2],e)
        np.testing.assert_array_equal(one,now[1])
        later = [other[0],other[0]]
        two,trace,f = extra(now[0],later,image,now[2],e)
        self.assertGreater(len(trace['id']),0)
        combined,_,_ = extra(now[0],later,two,now[2],f)
        np.testing.assert_array_equal(combined,two)
        np.testing.assert_array_equal(image,now[1])

    def test_age_and_horizon(self):
        pipe = History(confirm=False)
        old = occlude(self.bg,1000)
        now = occlude(self.bg,960)
        pipe.process(*old,0)
        for i in range(1,AGES+1):
            _,_,t,e = pipe.process(*now,i)
            self.assertGreater(len(t['id']),0)
            self.assertTrue((e['age'][t['id']]==i).all())
        self.assert_fallback(pipe.process(*now,AGES+1),now[1])

    def test_invalid_source_and_empty_scene(self):
        raw = np.full((294,518),.5,'f')
        code = np.full((H,W*2),32768,'uint16')
        base = np.hstack([self.bg,self.bg])
        scene = Source.make(self.bg,raw)
        pipe = History()
        for i in (0,1):
            self.assert_fallback(pipe.process(scene,base,code,i),base)
        raw[15,15] = np.nan
        with self.assertRaises(ValueError):
            Source.make(self.bg,raw)

    def test_feather_does_not_bridge_holes(self):
        x = np.full(24,590)
        y = np.r_[100:112,113:125]
        a = feather(np.ones(len(y)),y,x)
        self.assertAlmostEqual(a[11],1/6,places=5)
        self.assertAlmostEqual(a[12],1/6,places=5)
        self.assertEqual(a[6],1)


if __name__=="__main__":
    unittest.main()
