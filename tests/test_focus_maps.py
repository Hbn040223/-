"""Image-only invariants for four local refinements."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import cv2

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
import focus_maps as fm
import surface_maps as sm


class Focus(unittest.TestCase):
    def test_wafer_polarities(self):
        normal=np.full((140,120,3),125,np.uint8)
        img=normal.copy()
        img[25:34,25:34]=25
        img[77:86,83:92]=225
        m=sm.wafer(img,[normal]*6)
        self.assertGreater(m["black"][30,30],m["black"][80,87])
        self.assertGreater(m["polarity"][80,87],m["polarity"][65,35])

    def test_surface_routes(self):
        image=np.full((128,160,3),50,np.uint8)
        base=np.full((128,160),.2,np.float32)
        for g,k in [("capacitor1","pit_soft"),("wafer2","relative_joint"),("led","keep")]:
            parts=(.3,g,None,image,None,None,[image]*6)
            m=sm.updated(parts,base,k)
            self.assertEqual(m.shape,base.shape)
            self.assertTrue(np.isfinite(m).all() and 0<=m.min() and m.max()<=1)
            if k=="keep":
                self.assertIs(m,base)

    def test_ring(self):
        y,x=np.mgrid[:340,:340]
        r=np.hypot(y-170,x-170)
        angle=np.arctan2(y-170,x-170)
        displacement=np.where(np.abs(angle)<.18,5,0)
        rim=np.abs(r-149-displacement)<1.8
        outer=np.abs(r-158)<2
        g=np.uint8(((r<117)|rim|outer)*251)
        maps=fm.ring(np.repeat(g[...,None],3,axis=2))
        m=maps["bend"]
        self.assertGreater(m[(np.abs(angle)<.15)&(np.abs(r-151)<4)].mean(),
                           m[(np.abs(angle)>1)&(np.abs(r-151)<4)].mean()+.02)
        self.assertEqual(m[170,170],0)

    def test_particle_and_speck(self):
        rgb=np.full((130,160,3),100,np.uint8)
        rgb[40:50,60:70]=20
        rgb[74:84,60:70]=220
        dark=fm.particle(rgb)
        light=fm.speck(rgb)
        self.assertGreater(dark["valley"][45,65],dark["valley"][79,65])
        self.assertGreater(light["spot"][79,65],light["spot"][45,65])
        for m in [*dark.values(),*light.values()]:
            self.assertEqual(m.shape,(130,160))
            self.assertTrue(np.isfinite(m).all() and 0<=m.min() and m.max()<=1)

    def test_lost_stroke(self):
        y=np.full((180,240),250,np.uint8)
        cv2.rectangle(y,(35,25),(200,145),30,4)
        x=y.copy()
        x[55:120,190:215]=250
        gap=fm.missing(np.repeat(x[...,None],3,axis=2),[y]*6)
        self.assertGreater(gap["line"][85,200],gap["line"][85,35]+.3)

    def test_preserve_unknown_route(self):
        field=np.full((10,10),.41,np.float32)
        stub=SimpleNamespace(raw_predictions=lambda model,x:(.7,None,None,None),
                             generate=lambda model,parts,wanted:iter([("baseline",field)]))
        with patch.dict(sys.modules,{"stable_maps":stub}):
            score,m=fm.predict(None,None,{},[])
        self.assertEqual(score,.7)
        self.assertIs(field,m)

    def test_bounded_outputs(self):
        field=np.random.default_rng(43).random((12,18),dtype="f")
        out=dict(fm.combine(field,{"a":field[::-1]}))
        self.assertIs(field,out["keep"])
        self.assertEqual(len(out),6)
        for m in out.values():
            self.assertTrue(np.isfinite(m).all() and 0<=m.min() and m.max()<=1)


if __name__=="__main__":
    unittest.main()
