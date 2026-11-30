import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from color_correction import correct_color_exposure


class FilmToneTests(unittest.TestCase):
    def test_outer_scan_border_does_not_set_photo_color(self):
        image = np.random.default_rng(566).uniform(.1, .7, (100, 160, 3))
        framed = image.copy()
        framed[:5] = framed[-5:] = (1., .9, .3)
        framed[:, :8] = framed[:, -8:] = (1., .9, .3)
        first = correct_color_exposure(image, tone='film')
        second = correct_color_exposure(framed, tone='film')
        np.testing.assert_array_equal(first[5:-5, 8:-8], second[5:-5, 8:-8])

    def test_dark_scene_keeps_dark_shadows_and_bright_lights(self):
        image = np.empty((80, 200, 3))
        image[:, :140] = np.linspace(.01, .07, 140)[None, :, None]
        image[:, 140:] = np.linspace(.07, 1, 60)[None, :, None]
        standard = correct_color_exposure(image)
        film = correct_color_exposure(image, tone='film')
        self.assertLess(film[:, :100].mean(), standard[:, :100].mean() / 2)
        self.assertGreater(film[:, -1].mean(), 250)

    def test_film_ramp_is_neutral_monotonic_and_finite(self):
        image = np.repeat(np.linspace(0, 1, 256)[None, :, None], 3, axis=2)
        result = correct_color_exposure(image, tone='film')
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, image.shape)
        self.assertLessEqual(np.ptp(result.astype(int), axis=2).max(), 2)
        self.assertGreaterEqual(np.diff(result.astype(int), axis=1).min(), -1)
        self.assertLessEqual(result[:, 0].max(), 2)
        self.assertGreaterEqual(result[:, -1].min(), 250)

    def test_positive_preview_path_is_unchanged(self):
        image = np.random.default_rng(566).random((40, 60, 3))
        np.testing.assert_array_equal(correct_color_exposure(image),
                                      correct_color_exposure(image, tone='standard'))

    def test_unknown_tone_is_rejected(self):
        with self.assertRaises(ValueError):
            correct_color_exposure(np.ones((10, 10, 3)), tone='unknown')


if __name__ == '__main__':
    unittest.main()
