import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evaluate_color import aggregate, process_image


class ColorResultsTests(unittest.TestCase):
    def test_unpaired_and_failed_images_do_not_count_as_improvements(self):
        records = [
            {'outcome': 'improved', 'before': {'delta_e': 10}, 'after': {'delta_e': 8}},
            {'outcome': 'worse', 'before': {'delta_e': 5}, 'after': {'delta_e': 6}},
            {'outcome': 'unpaired'}, {'outcome': 'alignment_failed'}, {'outcome': 'error'},
        ]
        for row in records[:2]:
            for stage in ('before', 'after'):
                row[stage].update(psnr=20, ssim=.8, chroma_error=10)
        summary = aggregate(records)
        self.assertEqual(summary['images'], 5)
        self.assertEqual(summary['paired'], 2)
        self.assertEqual(summary['improved'], 1)
        self.assertEqual(summary['worse'], 1)
        self.assertEqual(summary['before_delta_e'], 7.5)
        self.assertEqual(summary['after_delta_e'], 7)

    def test_failed_alignment_still_exports_without_fabricated_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'scan.preview.png'
            reference = folder / 'scan.pseudogt.png'
            cv2.imwrite(str(source), np.full((80, 100, 3), 100, np.uint8))
            cv2.imwrite(str(reference), np.full((60, 90, 3), 150, np.uint8))
            result = process_image(source, reference, 'paired', folder / 'results', 480)
            self.assertEqual(result['outcome'], 'alignment_failed')
            self.assertNotIn('before', result)
            output = cv2.imread(str(folder / 'results' / result['corrected']))
            self.assertEqual(output.shape, (80, 100, 3))
            self.assertTrue((folder / 'results' / result['comparison']).is_file())


if __name__ == '__main__':
    unittest.main()
