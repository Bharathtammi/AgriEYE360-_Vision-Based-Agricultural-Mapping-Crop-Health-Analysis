"""Projection-only tests on synthetic panoramas; no model or field data."""
import unittest
import numpy as np
from agrieye import equirect_to_perspective


class ProjectionTests(unittest.TestCase):
    def test_four_cardinal_yaws(self):
        panorama = np.zeros((64,128,3), dtype=np.uint8)
        panorama[:,:,0] = np.arange(128)
        panorama[:,:,1] = np.arange(64)[:,None]
        for yaw, expected_lon in [(0,64),(90,95),(180,127),(270,32)]:
            with self.subTest(yaw=yaw):
                view = equirect_to_perspective(panorama,90,yaw,0,31)
                self.assertEqual(view.shape,(31,31,3))
                self.assertAlmostEqual(int(view[15,15,0]),expected_lon,delta=1)
                self.assertAlmostEqual(int(view[15,15,1]),32,delta=1)

    def test_constant_panorama_stays_constant(self):
        panorama = np.full((64,128,3), 123, dtype=np.uint8)
        for yaw in (0,90,180,270):
            np.testing.assert_array_equal(equirect_to_perspective(panorama,90,yaw,0,31),123)

    def test_horizon_orientation(self):
        panorama = np.zeros((64,128,3),dtype=np.uint8)
        panorama[:,:,0] = np.arange(64)[:,None]
        view = equirect_to_perspective(panorama,90,0,0,31)
        self.assertLess(view[0,15,0],view[-1,15,0])


if __name__ == "__main__":
    unittest.main()
