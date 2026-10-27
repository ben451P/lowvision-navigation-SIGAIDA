import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from onnx_reference import decode, preprocess


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tensor, _, self.geometry = preprocess(np.zeros((100, 200, 3), np.uint8))
        self.raw = np.zeros((1, 300, 38), np.float32)
        self.raw[0, :3, :6] = [[160, 240, 480, 400, .9, 0],
                               [160, 240, 480, 400, .8, 0],
                               [160, 240, 480, 400, .7, 4]]
        self.raw[0, :3, 6:] = np.nan

    def test_xyxy_and_no_extra_nms(self):
        found = decode(self.raw, self.geometry, .25)
        self.assertEqual(len(found), 3)
        self.assertEqual(found[2]['label'], 'towel')
        np.testing.assert_allclose(found[0]['box_xyxy'], [50, 25, 150, 75])
        self.assertEqual(decode(self.raw, self.geometry, .95), [])

    def test_malformed_rows(self):
        self.raw[0, 0, 5] = 6
        self.raw[0, 1, 5] = 1.5
        self.raw[0, 2, 4] = np.inf
        self.assertEqual(decode(self.raw, self.geometry, .25), [])

    def test_clipping_and_padding(self):
        self.raw[:] = 0
        self.raw[0, 0, :6] = [-10, -10, 700, 700, .9, 1]
        self.assertEqual(decode(self.raw, self.geometry, .25)[0]['box_xyxy'], [0, 0, 200, 100])
        np.testing.assert_allclose(self.tensor[0, :, 0, 0], 114 / 255)

    def test_invalid_inputs(self):
        for value in (0, -1, 1.01, np.nan, np.inf):
            with self.assertRaises(ValueError):
                decode(self.raw, self.geometry, value)
        with self.assertRaises(ValueError):
            decode(self.raw.transpose(0, 2, 1), self.geometry, .25)
        with self.assertRaises(ValueError):
            preprocess(None)


if __name__ == '__main__':
    unittest.main()
