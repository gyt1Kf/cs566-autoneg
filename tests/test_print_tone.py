import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from color_correction import _print_tone, correct_color_exposure, gray_world, stretch_channels


class PrintToneTests(unittest.TestCase):
    def test_editor_uses_print_rendering(self):
        from ui.editor import Editor
        image = np.random.default_rng(566).uniform(.1, .8, (80, 120, 3))
        observed = []
        editor = SimpleNamespace(pixels=image, process=lambda pixels: pixels,
                                 work=lambda label, task, done: done(task()),
                                 show=lambda pixels, stage: observed.append(pixels))
        Editor.correct(editor)
        np.testing.assert_array_equal(observed[0], correct_color_exposure(image, tone="print"))
        self.assertFalse(np.array_equal(observed[0], correct_color_exposure(image, tone="film")))

    def test_range_survives_stretch_and_white_balance(self):
        image = np.random.default_rng(566).uniform(.2,.8,(100,100,3))
        image[50,50] = [1., .9, .1]
        stretched = stretch_channels(image,interior=True,clip_output=False)
        self.assertGreater(stretched.max(),1.)
        self.assertLess(stretched.min(),0.)
        balanced = gray_world(stretched,interior=True,clip_output=False)
        self.assertGreater(balanced.max(),1.)
        self.assertLess(balanced.min(),0.)

    def test_shoulder_preserves_highlight_order(self):
        image = np.repeat(np.array([.8,.9,1.,1.1,1.2])[None,:,None],3,axis=2)
        result = _print_tone(image,exposure=1.)
        self.assertTrue(np.all(np.diff(result,axis=1)>0))
        self.assertTrue(np.all(result<1))
        self.assertTrue(np.all(result>=0))

    def test_shoulder_has_no_brightness_jump(self):
        threshold = .8**(1/3)-.04
        values = np.array([threshold-1e-5,threshold,threshold+1e-5])
        output = _print_tone(values,exposure=1.)
        self.assertLess(np.max(np.diff(output)),.0001)
        self.assertAlmostEqual(output[1],.8)

    def test_black_and_exposure_are_separate_controls(self):
        image = np.full((20,20,3),.15)
        self.assertGreater(_print_tone(image,black=.04,exposure=1.).mean(),
                           _print_tone(image,black=0.,exposure=1.).mean())
        self.assertGreater(_print_tone(image,exposure=1.1).mean(),
                           _print_tone(image,exposure=.9).mean())

    def test_print_is_finite_for_uniform_and_tiny_images(self):
        for shape in [(1,1,3),(40,60,3)]:
            for value in [0.,.2,1.]:
                result = correct_color_exposure(np.full(shape,value),tone='print')
                self.assertEqual(result.shape,shape)
                self.assertEqual(result.dtype,np.uint8)

    def test_print_neutral_ramp_is_monotonic(self):
        ramp = np.repeat(np.linspace(0,1,256)[None,:,None],3,axis=2)
        result = correct_color_exposure(ramp,tone='print').astype(int)
        self.assertGreaterEqual(np.diff(result,axis=1).min(),-1)
        self.assertLessEqual(np.ptp(result,axis=2).max(),2)


if __name__=='__main__':
    unittest.main()
