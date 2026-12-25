import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from multi_pov import (Box, Observation, View, angular_distance, benchmark_folder,
                       direction, evaluate, fuse, project, run_image, views, visible_in_view)
from multi_pov_demo import TRUTH, color_detector, synthetic_panorama


class GeometryTests(unittest.TestCase):
    def test_layout(self):
        self.assertEqual([len(views(s)) for s in ("raw","4pov","12pov")],[1,4,12])
        self.assertEqual({v.pitch for v in views("12pov")},{-30,0,30})
        self.assertEqual(len({v.name for v in views("12pov")}),12)

    def test_center_orientation(self):
        for view in views("12pov"):
            yaw,pitch=direction(view,160,160,320,320)
            self.assertLess(angular_distance((yaw,pitch),(view.yaw,view.pitch)),1e-7)
        self.assertGreater(direction(View("front"),160,20,320,320)[1],0)
        self.assertLess(direction(View("front"),160,300,320,320)[1],0)

    def test_visible_truth_centers(self):
        self.assertTrue(visible_in_view(View("front"),0,0))
        self.assertFalse(visible_in_view(View("front"),180,0))
        self.assertTrue(visible_in_view(View("up",0,30),0,65))
        self.assertFalse(visible_in_view(View("front"),0,65))
        self.assertTrue(visible_in_view(View("back",180),-179,0))

    def test_raw_seam_and_poles(self):
        self.assertAlmostEqual(angular_distance((179,0),(-179,0)),2)
        self.assertAlmostEqual(angular_distance((0,90),(179,90)),0,places=5)
        self.assertEqual(direction(View("raw"),0,0,720,360),(-180,90))

    def test_projection_constant_and_positive_pitch(self):
        pano=np.full((180,360,3),89,dtype=np.uint8)
        np.testing.assert_array_equal(project(pano,View("back",180,30),31),89)
        pano[:,:,0]=np.arange(180)[:,None]
        up=project(pano,View("up",0,30),31)[15,15,0]
        down=project(pano,View("down",0,-30),31)[15,15,0]
        self.assertLess(up,down)

    def test_horizontal_seam_interpolation(self):
        pano=np.zeros((20,40,3),dtype=np.uint8)
        pano[:,0]=20
        pano[:,-1]=220
        self.assertAlmostEqual(int(project(pano,View("back",180),31)[15,15,0]),120,delta=2)


def obs(yaw,view,cls="plant",score=0.9):
    return Observation(cls,score,yaw,0,view,(0,0,1,1))


class FusionTests(unittest.TestCase):
    def test_seam_and_class_awareness(self):
        out=fuse([obs(179,"a"),obs(-179,"b"),obs(179,"c","weed")],3)
        self.assertEqual(len(out),2)
        self.assertEqual(len(out[0]["members"]),2)

    def test_same_view_is_not_merged(self):
        self.assertEqual(len(fuse([obs(0,"a"),obs(1,"a")],3)),2)

    def test_no_transitive_chain(self):
        self.assertEqual(len(fuse([obs(0,"a"),obs(2,"b"),obs(4,"c")],3)),2)

    def test_matching_is_one_to_one(self):
        p=[{"cls":"plant","confidence":.9,"yaw":0,"pitch":0},
           {"cls":"plant","confidence":.8,"yaw":1,"pitch":0}]
        self.assertEqual(evaluate(p,[{"cls":"plant","yaw":0,"pitch":0}],3),
                         {"tp":1,"fp":1,"fn":0})


class IntegrationTests(unittest.TestCase):
    def test_synthetic_real_projection_and_color_detector(self):
        im=synthetic_panorama()
        results=[run_image(im,color_detector,s,size=320,merge_deg=4) for s in ("raw","4pov","12pov")]
        for r in results:
            self.assertEqual(evaluate(r["detections"],TRUTH,4),{"tp":2,"fp":0,"fn":0})
        self.assertGreater(results[-1]["raw_boxes"],results[-1]["unique_detections"])

    def test_benchmark_outputs_and_no_false_metric(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);source=base/"input";source.mkdir()
            cv2.imwrite(str(source/"test.png"),synthetic_panorama())
            out=base/"out"
            report=benchmark_folder(source,out,color_detector,size=160)
            self.assertTrue((out/"benchmark.csv").is_file())
            self.assertTrue((out/"detections.json").is_file())
            self.assertTrue((out/"view_metrics.csv").is_file())
            self.assertEqual(len(report["view_summary"]),17)
            self.assertTrue(all(r["precision"] is None for r in report["summary"]))
            with self.assertRaises(ValueError):
                benchmark_folder(source,source/"recursive",color_detector)

    def test_invalid_input_and_box(self):
        with self.assertRaises(ValueError):
            run_image(np.zeros((10,10,3)),color_detector,"raw")
        with self.assertRaises(ValueError):
            run_image(synthetic_panorama(),lambda _: [Box("plant",math.nan,(1,2,3,4))],"raw")


if __name__=="__main__":
    unittest.main()
