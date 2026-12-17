import unittest

import cv2
import numpy as np

from tracker.gmc import GMC


class GMCTestCase(unittest.TestCase):
    def test_single_neighbor_returns_identity(self):
        gmc = GMC(method='orb', downscale=1)
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        frame[64:66, 64:66] = np.array([[95, 130], [194, 217]])[:, :, None]
        gmc.apply(frame)
        self.assertEqual(len(gmc.prevDescriptors), 1)

        shifted = np.roll(frame, 3, axis=1)
        np.testing.assert_array_equal(gmc.apply(shifted), np.eye(2, 3))
        np.testing.assert_array_equal(gmc.prevFrame, cv2.cvtColor(shifted, cv2.COLOR_BGR2GRAY))

    def test_matching_resumes_after_a_frame_without_descriptors(self):
        rng = np.random.default_rng(0)
        texture = rng.integers(0, 256, (128, 128), dtype=np.uint8)
        frame = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
        blank = np.zeros_like(frame)
        transform = np.array([[1, 0, 3], [0, 1, 5]], dtype=np.float32)
        shifted = cv2.warpAffine(frame, transform, (128, 128))

        for method in ('orb', 'sift'):
            with self.subTest(method=method):
                gmc = GMC(method=method, downscale=1)
                gmc.apply(frame)
                self.assertIsNotNone(gmc.prevDescriptors)
                np.testing.assert_array_equal(gmc.apply(blank), np.eye(2, 3))
                self.assertTrue(gmc.prevDescriptors is None or gmc.prevDescriptors.size == 0)
                np.testing.assert_array_equal(gmc.apply(frame), np.eye(2, 3))
                np.testing.assert_allclose(gmc.apply(shifted), transform, atol=0.5)
