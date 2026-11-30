import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from main import run_pipeline
from negative_inversion import estimate_parameters
from scan_analysis import estimate_film_base
from scan_preparation import prepare_scan


def framed_scan(outer=False):
    base = np.array([.9, .52, .29])
    y, x = np.mgrid[:160, :240]
    density = .08 + .8 * (x / 239) + .3 * (y / 159)
    photo = base * 10 ** -density[..., None]
    scan = np.broadcast_to(base, (184, 264, 3)).copy()
    scan[12:-12, 12:-12] = photo
    if outer:
        padded = np.full((204, 284, 3), .995)
        padded[10:-10, 10:-10] = scan
        scan = padded
    return scan, base


class FilmBaseTests(unittest.TestCase):
    def test_bare_film_border_is_measured(self):
        scan, expected = framed_scan()
        base, source = estimate_film_base(scan)
        self.assertEqual(source, 'auto_film_border')
        np.testing.assert_allclose(base, expected)
        np.testing.assert_allclose(estimate_parameters(scan).dmin, expected)

    def test_light_table_outside_film_is_not_sampled(self):
        scan, expected = framed_scan(outer=True)
        base, source = estimate_film_base(scan)
        self.assertEqual(source, 'auto_film_border')
        np.testing.assert_allclose(base, expected)
        self.assertGreater(np.percentile(scan, 99.9), expected.max())

    def test_small_scan_noise_is_tolerated(self):
        scan, expected = framed_scan()
        scan += np.random.default_rng(566).normal(0, .0005, scan.shape)
        base, source = estimate_film_base(scan)
        self.assertEqual(source, 'auto_film_border')
        np.testing.assert_allclose(base, expected, atol=.0001)

    def test_white_border_and_clipped_film_fall_back(self):
        scan, _ = framed_scan()
        for value in [(1., 1., 1.), (.995, .6, .3)]:
            image = scan.copy()
            image[:12] = image[-12:] = value
            image[:, :12] = image[:, -12:] = value
            base, source = estimate_film_base(image)
            self.assertEqual(source, 'input_percentiles')
            np.testing.assert_array_equal(base, np.percentile(image, 99.9, axis=(0, 1)))

    def test_cropped_uniform_and_tiny_images_fall_back(self):
        scan, _ = framed_scan()
        for image in [scan[12:-12, 12:-12], np.full((100, 100, 3), .3), np.ones((1, 1, 3))]:
            base, source = estimate_film_base(image)
            self.assertEqual(source, 'input_percentiles')
            np.testing.assert_array_equal(base, np.percentile(image, 99.9, axis=(0, 1)))

    def test_dark_or_inconsistent_border_is_rejected(self):
        scan, _ = framed_scan()
        dark = scan.copy()
        dark[:12] = dark[-12:] = (.2, .1, .05)
        dark[:, :12] = dark[:, -12:] = (.2, .1, .05)
        irregular = scan.copy()
        irregular[:12, :, 0] = .65
        for image in [dark, irregular]:
            self.assertEqual(estimate_film_base(image)[1], 'input_percentiles')

    def test_dark_photo_can_still_have_a_valid_film_border(self):
        scan, expected = framed_scan()
        scan[12:-12, 12:-12] = expected * .9
        base, source = estimate_film_base(scan)
        self.assertEqual(source, 'auto_film_border')
        np.testing.assert_allclose(base, expected)

    def test_nearly_uniform_orange_frame_is_ambiguous(self):
        scan, base = framed_scan()
        scan[12:-12, 12:-12] = base * .99
        self.assertEqual(estimate_film_base(scan)[1], 'input_percentiles')

    def test_manual_base_and_roi_override_detection(self):
        scan, _ = framed_scan()
        explicit = (.8, .45, .25)
        np.testing.assert_array_equal(estimate_parameters(scan, dmin=explicit).dmin, explicit)
        roi = (50, 50, 20, 20)
        expected = scan[50:70, 50:70].mean(axis=(0, 1))
        np.testing.assert_allclose(estimate_parameters(scan, base_roi=roi).dmin, expected)

    def test_pipeline_samples_original_before_crop(self):
        scan, expected = framed_scan(outer=True)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            np.save(folder/'scan.npy', scan)
            with contextlib.redirect_stdout(io.StringIO()):
                record = run_pipeline(folder/'scan.npy', folder/'output.png',
                                      crop=(22, 22, 240, 160), rotation=90, restoration=False)
            self.assertEqual(record['film_base_source'], 'auto_film_border')
            self.assertEqual(record['tone'], 'print')
            np.testing.assert_allclose(record['inversion']['dmin'], expected)
            self.assertEqual(np.load(folder/'output_inverted.npy').shape, (240, 160, 3))

    def test_editor_caches_film_base_before_trim(self):
        from ui.editor import Editor
        scan, expected = framed_scan(outer=True)
        editor = SimpleNamespace(root=None, busy=False, encoding=SimpleNamespace(get=lambda: "linear"),
                                 name=SimpleNamespace(config=lambda **kwargs: None),
                                 process=lambda pixels: (pixels, None),
                                 work=lambda label, task, done: done(task()))
        editor.show = lambda result, stage: setattr(editor, 'pixels', result[0])
        with patch('ui.editor.filedialog.askopenfilename', return_value='scan.npy'), \
             patch('ui.editor.load_image', return_value=scan):
            Editor.open(editor)
        self.assertEqual(editor.film_base_source, 'auto_film_border')
        np.testing.assert_allclose(editor.film_base, expected)
        editor.pixels = scan[22:-22, 22:-22]
        with patch('ui.editor.estimate_parameters', wraps=estimate_parameters) as estimate:
            Editor.invert(editor)
        np.testing.assert_allclose(estimate.call_args.kwargs['dmin'], expected)

    def test_existing_frame_detection_is_preserved(self):
        scan, _ = framed_scan()
        prepared = prepare_scan(scan)
        self.assertEqual(prepared.crop, (12, 12, 240, 160))
        np.testing.assert_array_equal(prepared.image, scan[12:-12, 12:-12])


if __name__ == '__main__':
    unittest.main()
