from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src/wht_tiles"))
import shortcrack
import shortcrack_filter


class ShapeFilter(unittest.TestCase):
    def test_compare_and_single_output(self):
        rgb = np.full((300,300,3),100,np.uint8)
        cv2.polylines(rgb,[np.array([[50,70],[62,70],[67,64]],np.int32)],False,(84,84,84),2)
        scores = np.zeros((100,100),np.float32)
        scores[18:27,14:24] = .08
        axial, short, filtered = shortcrack_filter.protect_grid(scores,rgb,compare=True)
        np.testing.assert_array_equal(short,shortcrack.protect_grid(scores,rgb))
        np.testing.assert_array_equal(filtered,shortcrack_filter.protect_grid(scores,rgb))
        self.assertTrue((filtered<=short).all())
        self.assertGreater(short.max(),axial.max())
        scores[16:80,53:55] = .4
        axial, short, filtered = shortcrack_filter.protect_grid(scores,rgb,compare=True)
        np.testing.assert_array_equal(axial,filtered)
        np.testing.assert_array_equal(axial,short)

    def test_component_shape_weights(self):
        signal = np.zeros((90,90),np.float32)
        cv2.line(signal,(5,12),(32,12),8.,1)
        cv2.polylines(signal,[np.array([[39,50],[50,50],[59,39]],np.int32)],False,8.,3)
        weights = shortcrack_filter.shape_weights(signal)
        self.assertLess(weights[12,15],.8)
        self.assertEqual(weights[50,48],1.)
        self.assertEqual(weights[0,0],1.)
