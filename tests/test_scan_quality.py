import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from color_correction import (
    boost_saturation,
    correct_color_exposure,
    gray_world,
    stretch_channels,
)
from evaluate import align, alignment_mask, find_homography, scores
from main import run_pipeline
from restoration import restore_image
from scan_preparation import prepare_scan


def framed_scan():
    y, x = np.mgrid[:160, :240]
    photo = np.stack((0.2 + x / 1200, 0.12 + y / 1600, 0.08 + x / 2400), axis=2)
    scan = np.full((200, 280, 3), (0.9, 0.5, 0.3))
    scan[20:180, 20:260] = photo
    return scan, photo


class PreparationTests(unittest.TestCase):
    def test_uniform_border_removed_without_resampling(self):
        scan, photo = framed_scan()
        prepared = prepare_scan(scan)
        self.assertEqual(prepared.crop, (20, 20, 240, 160))
        np.testing.assert_array_equal(prepared.image, photo)

    def test_noisy_border(self):
        scan, _ = framed_scan()
        scan += np.random.default_rng(566).normal(0, 0.001, scan.shape)
        self.assertEqual(prepare_scan(scan).crop, (20, 20, 240, 160))

    def test_ambiguous_scans_are_preserved(self):
        _, photo = framed_scan()
        for image in (photo, np.full((100, 150, 3), 0.4),
                      np.random.default_rng(566).random((100, 150, 3))):
            np.testing.assert_array_equal(prepare_scan(image).image, image)
        sky = photo.copy()
        sky[:30] = 0.7
        np.testing.assert_array_equal(prepare_scan(sky).image, sky)

    def test_crop_rotation_and_mask_agree(self):
        scan, _ = framed_scan()
        mask = np.zeros(scan.shape[:2], np.uint8)
        mask[50:55, 70:80] = 255
        for angle in (0, 90, 180, 270):
            prepared = prepare_scan(scan, crop=(30, 40, 120, 100), rotation=angle)
            np.testing.assert_array_equal(prepared.image, np.rot90(scan[40:140, 30:150], -angle // 90))
            np.testing.assert_array_equal(prepared.transform_mask(mask),
                                          np.rot90(mask[40:140, 30:150], -angle // 90))

    def test_invalid_crop_and_rotation(self):
        scan, _ = framed_scan()
        for crop in ((-1, 0, 30, 40), (0, 0, 0, 5), (200, 0, 100, 100), (0.5, 0, 10, 10)):
            with self.assertRaises(ValueError):
                prepare_scan(scan, crop=crop)
        with self.assertRaises(ValueError):
            prepare_scan(scan, rotation=45)

    def test_pipeline_preserves_original_base_and_transforms_mask(self):
        scan, _ = framed_scan()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            np.save(folder / "scan.npy", scan)
            mask = np.zeros(scan.shape[:2], np.uint8)
            mask[60:65, 80:85] = 255
            cv2.imwrite(str(folder / "mask.png"), mask)
            with contextlib.redirect_stdout(io.StringIO()):
                metadata = run_pipeline(folder / "scan.npy", folder / "out.png",
                                        base_roi=(2, 2, 10, 10), rotation=90,
                                        damage_mask=folder / "mask.png")
            np.testing.assert_allclose(metadata["inversion"]["dmin"], (0.9, 0.5, 0.3))
            self.assertEqual(metadata["preparation"]["output_shape"], [240, 160])
            saved = cv2.imread(str(folder / "out_damage_mask.png"), cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(saved, np.rot90(mask[20:180, 20:260], -1))


class QualityTests(unittest.TestCase):
    def test_moderate_scratches_repaired(self):
        reference = np.full((200, 300, 3), 120, np.uint8)
        for value in (5, 60, 200, 250):
            damaged = reference.copy()
            cv2.line(damaged, (100, 30), (100, 150), (value,) * 3, 2)
            actual = np.any(damaged != reference, axis=2)
            result = restore_image(damaged)
            before = np.abs(damaged.astype(float) - reference)[actual].mean()
            after = np.abs(result.image.astype(float) - reference)[actual].mean()
            self.assertLess(after, before * 0.2)
            np.testing.assert_array_equal(result.image[result.mask == 0], damaged[result.mask == 0])

    def test_colored_detail_and_broad_edges_preserved(self):
        image = np.full((200, 300, 3), 120, np.uint8)
        image[:, 160:] = 210
        cv2.line(image, (60, 30), (60, 150), (50, 85, 110), 2)
        cv2.circle(image, (100, 100), 3, (190, 190, 190), -1)
        cv2.line(image, (180, 40), (270, 40), (80, 80, 80), 2)
        np.testing.assert_array_equal(restore_image(image).image, image)

    def test_constant_channels_are_not_erased(self):
        image = np.full((40, 50, 3), 0.4)
        np.testing.assert_allclose(stretch_channels(image), image)
        corrected = correct_color_exposure(image)
        self.assertGreater(corrected.min(), 100)
        self.assertLess(int(corrected.max()) - int(corrected.min()), 3)

    def test_explicit_legacy_settings_match_previous_rendering(self):
        palette = np.array([
            [.1, .2, .8], [.2, .3, .7], [.3, .1, .2], [.9, .9, .9],
            [.4, .3, .1], [.1, .5, .3], [.6, .6, .6], [.02, .03, .04],
        ])
        expected = np.array([
            [69, 125, 244], [128, 155, 220], [174, 75, 110], [254, 255, 234],
            [190, 155, 47], [58, 201, 130], [228, 216, 191], [0, 0, 0],
        ], dtype=np.uint8)
        result = correct_color_exposure(np.tile(palette, (16, 1, 1)),
                                        saturation=1.2, balance_strength=1)
        np.testing.assert_allclose(result, np.tile(expected, (16, 1, 1)), atol=1)

    def test_dominant_scene_color_has_less_effect_on_neutral_patch(self):
        image = np.full((100, 100, 3), (.1, .2, .8))
        image[40:60, 40:60] = .6
        previous = gray_world(image, strength=1)[50, 50]
        updated = gray_world(image)[50, 50]
        self.assertLess(np.linalg.norm(updated - .6), np.linalg.norm(previous - .6))

    def test_balance_can_be_disabled_and_rejects_invalid_strength(self):
        image = np.random.default_rng(566).random((30, 40, 3))
        np.testing.assert_array_equal(gray_world(image, strength=0), image)
        for strength in (-.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                correct_color_exposure(image, balance_strength=strength)

    def test_neutral_ramp_stays_neutral(self):
        image = np.repeat(np.linspace(0, 1, 100)[None, :, None], 3, axis=2)
        result = correct_color_exposure(image)
        self.assertLessEqual(np.ptp(result.astype(int), axis=2).max(), 2)

    def test_invalid_color_input_rejected(self):
        for image in (np.zeros((0, 4, 3)), np.full((4, 4, 3), np.nan),
                      np.full((4, 4, 3), -0.1)):
            with self.assertRaises(ValueError):
                correct_color_exposure(image)

    def test_unit_saturation_is_identity(self):
        image = np.random.default_rng(566).integers(0, 256, (80, 90, 3), dtype=np.uint8)
        np.testing.assert_array_equal(boost_saturation(image, 1), image)
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                boost_saturation(image, invalid)


class EvaluationTests(unittest.TestCase):
    def test_failed_registration_is_not_resized(self):
        image = np.full((60, 80, 3), 120, np.uint8)
        self.assertIsNone(find_homography(image, image))
        with self.assertRaises(ValueError):
            align(image, image, None)

    def test_warp_borders_excluded_from_scores(self):
        image = np.full((60, 80, 3), 120, np.uint8)
        transform = np.array([[1., 0, 12], [0, 1, 0], [0, 0, 1]])
        aligned = align(image, image, transform)
        valid = alignment_mask(image, image, transform)
        self.assertFalse(valid[:, :15].any())
        with np.errstate(divide="ignore"):
            psnr, ssim, delta_e, chroma = scores(aligned, image, valid)
        self.assertTrue(np.isinf(psnr))
        self.assertAlmostEqual(ssim, 1)
        self.assertAlmostEqual(delta_e, 0)
        self.assertAlmostEqual(chroma, 0)


if __name__ == "__main__":
    unittest.main()
