from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "src/wht_tiles"))
import crack_bridge as bridge


class FragmentTests(unittest.TestCase):
    def test_gap_and_joint_area(self):
        mask = np.zeros((12,30),bool)
        mask[1:3,2:9] = True
        mask[1:3,11:16] = True
        self.assertTrue(bridge.has_fragment_pair(mask))
        mask[1,11] = False
        self.assertFalse(bridge.has_fragment_pair(mask))
        mask[1:3,11:16] = False
        mask[1:3,12:17] = True
        self.assertFalse(bridge.has_fragment_pair(mask))

    def test_weak_path_must_exist(self):
        gray = np.full((80,80),100,np.uint8)
        dark = np.zeros_like(gray)
        dark[20:22,13:23] = 7
        dark[20:22,24:31] = 6
        with patch.object(bridge.cv2,"morphologyEx",return_value=dark):
            self.assertFalse(bridge.connected_traces(gray).any())
            dark[20,23] = 5
            self.assertEqual(bridge.connected_traces(gray)[20,23],5)

    def test_no_new_scores_outside_trace_or_without_model_support(self):
        field = np.full((8,8),.07,np.float32)
        field[1,1] = 0.
        old = np.full_like(field,.012)
        traces = np.zeros((24,24),np.float32)
        traces[3:6,3:9] = 7.
        new = bridge.merge_support(field,old,traces)
        self.assertEqual(int((new!=old).sum()),1)
        self.assertGreater(new[1,2],.09)
        self.assertTrue((new>=old).all())

    def test_preserve_previous_routes_and_strong_long_maps(self):
        image = Image.new("RGB",(512,440))
        field = np.zeros((440,512),np.float32)
        field[25:106,16:18] = .45
        with patch.object(bridge,"connected_traces",side_effect=AssertionError("long bypass")):
            np.testing.assert_array_equal(bridge.bridge_grid(field,None),bridge.structure.crack(field))
        with patch.object(bridge.shortcrack,"predict",return_value=(.1,"other",{"protected":field})):
            self.assertIs(bridge.predict(None,image,None,None)[1],field)

    def test_only_curved_bridges_pass_single_image_entry(self):
        image = Image.new("RGB",(512,440))
        field = np.zeros((440,512),np.float32)
        field[2:25,2:25] = .065
        traces = np.zeros((1320,1536),np.float32)
        traces[10:12,10:35] = 7.
        traces[38:40,10:26] = 7.
        traces[25:40,25:27] = 7.
        with patch.object(bridge,"connected_traces",return_value=traces), patch.object(
            bridge.shortcrack,"predict",return_value=(.1,bridge.structure.CERAMIC,{"raw":field})
        ):
            old,paired,guarded = bridge.bridge_grid(field,np.asarray(image),compare=True)
            score,result = bridge.predict(None,image,None,None)
        self.assertEqual(score,.1)
        np.testing.assert_array_equal(result,guarded)
        self.assertGreater(paired[3,5],guarded[3,5])
        self.assertGreater(guarded[12,5],old[12,5])
