import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate_restoration import synthetic_damage
from main import run_pipeline
from negative_inversion import load_image
from restoration import restore_image


def gradient(height=180, width=260):
    y, x = np.mgrid[:height, :width]
    return np.stack([0.2 + 0.3 * x / width, 0.3 + 0.2 * y / height, 0.15 + 0.2 * x / width], axis=2)


class RestorationTests(unittest.TestCase):
    def test_automatic_repair_reduces_known_damage(self):
        reference = np.uint8(gradient(300, 420) * 255)
        damaged, mask = synthetic_damage(reference)
        result = restore_image(damaged)
        before = np.abs(damaged.astype(float) - reference)[mask > 0].mean()
        after = np.abs(result.image.astype(float) - reference)[mask > 0].mean()
        self.assertLess(after, before * 0.5)
        np.testing.assert_array_equal(result.image[result.mask == 0], damaged[result.mask == 0])
        np.testing.assert_array_equal(damaged[mask == 0], reference[mask == 0])

    def test_clean_gradient_and_broad_edge_are_preserved(self):
        reference = np.uint8(gradient(200, 300) * 255)
        reference[:, 150:] = 230
        result = restore_image(reference)
        np.testing.assert_array_equal(result.image, reference)

    def test_manual_mask_and_empty_mask(self):
        image = np.full((70, 90, 3), 120, np.uint8)
        image[30:34, 30:34] = 250
        mask = np.zeros((70, 90), np.uint8)
        mask[30:34, 30:34] = 255
        restored = restore_image(image, mask=mask)
        self.assertLess(np.abs(restored.image[mask > 0].astype(float) - 120).mean(), 5)
        np.testing.assert_array_equal(restored.image[mask == 0], image[mask == 0])
        np.testing.assert_array_equal(restore_image(image, mask=np.zeros_like(mask)).image, image)
        for invalid in (np.ones_like(mask), np.zeros((3, 3))):
            with self.assertRaises(ValueError):
                restore_image(image, mask=invalid)

    def test_excessive_mask_falls_back(self):
        image = np.full((200, 300, 3), 120, np.uint8)
        for y in range(8, 192, 12):
            for x in range(8, 292, 12):
                image[y : y + 3, x : x + 3] = 255
        result = restore_image(image)
        self.assertEqual(result.metadata["status"], "skipped_excessive_mask")
        np.testing.assert_array_equal(result.image, image)


class IntegrationTests(unittest.TestCase):
    def test_tiff_preserves_16bit_precision(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scan.tif"
            image = np.uint16(gradient(40, 60) * 65535)
            cv2.imwrite(str(path), image[..., ::-1])
            np.testing.assert_allclose(load_image(path, "linear"), image / 65535, atol=1e-12)

    def test_manual_pipeline_mask_keeps_input_coordinates(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            scan = gradient(80, 120)
            np.save(folder / "scan.npy", scan)
            mask = np.zeros((80, 120), np.uint8)
            mask[20:25, 30:35] = 255
            cv2.imwrite(str(folder / "mask.png"), (mask > 0).astype(np.uint16))
            with contextlib.redirect_stdout(io.StringIO()):
                run_pipeline(
                    folder / "scan.npy",
                    folder / "out.png",
                    base_roi=(80, 60, 10, 10),
                    damage_mask=folder / "mask.png",
                )
            saved = cv2.imread(str(folder / "out_damage_mask.png"), cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(saved, mask)
            self.assertEqual(cv2.imread(str(folder / "out.png")).shape, scan.shape)

    def test_pipeline_preserves_dimensions_and_film_base(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            scan = np.full((220, 300, 3), (0.9, 0.5, 0.3))
            scan[20:200, 20:280] = gradient() * np.array([1, 0.7, 0.5])
            path = folder / "scan.png"
            cv2.imwrite(str(path), np.uint16(scan[..., ::-1] * 65535))
            output = folder / "out.png"
            with contextlib.redirect_stdout(io.StringIO()):
                metadata = run_pipeline(path, output, base_roi=(2, 2, 10, 10), diagnostics=True,
                                        preparation=False)
            self.assertEqual(metadata["tone"], "print")
            self.assertNotIn("scan", metadata)
            np.testing.assert_allclose(
                metadata["inversion"]["dmin"], [0.9, 0.5, 0.3], atol=1 / 65535
            )
            self.assertEqual(cv2.imread(str(output)).shape, scan.shape)
            self.assertEqual(np.load(folder / "out_inverted.npy").dtype, np.float32)
            self.assertTrue((folder / "out_damage_mask.png").is_file())
            self.assertEqual(
                json.loads((folder / "out_metadata.json").read_text()),
                json.loads(json.dumps(metadata)),
            )
            with self.assertRaises(ValueError):
                run_pipeline(path, output)
            with self.assertRaises(ValueError):
                run_pipeline(path, path, overwrite=True)


if __name__ == "__main__":
    unittest.main()
