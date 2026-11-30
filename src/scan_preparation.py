from dataclasses import dataclass

import numpy as np

from negative_inversion import _region, _validate_image
from scan_analysis import detect_frame


@dataclass(frozen=True)
class ScanPreparation:
    image: np.ndarray
    crop: tuple[int, int, int, int]
    rotation: int
    status: str
    original_shape: tuple[int, int]

    def transform_mask(self, mask):
        if mask.shape != self.original_shape:
            raise ValueError("Damage mask must match the original scan dimensions.")
        x, y, w, h = self.crop
        return np.ascontiguousarray(np.rot90(mask[y:y + h, x:x + w], -self.rotation // 90))

    def metadata(self):
        return {
            "status": self.status,
            "crop": list(self.crop),
            "rotation_clockwise": self.rotation,
            "original_shape": list(self.original_shape),
            "output_shape": list(self.image.shape[:2]),
        }


def prepare_scan(image, *, automatic=True, crop=None, rotation=0):
    image = _validate_image(image)
    if rotation not in (0, 90, 180, 270):
        raise ValueError("Rotation must be 0, 90, 180, or 270 degrees clockwise.")
    h, w = image.shape[:2]
    full = (0, 0, w, h)
    if crop is not None:
        _region(image, crop)
        bounds = tuple(map(int, crop))
        status = "manual_crop"
    else:
        bounds = detect_frame(image) if automatic else full
        status = "auto_cropped" if bounds != full else "unchanged"
    if rotation and status == "unchanged":
        status = "rotated"
    x, y, cw, ch = bounds
    prepared = np.ascontiguousarray(np.rot90(image[y:y + ch, x:x + cw], -rotation // 90))
    return ScanPreparation(prepared, bounds, rotation, status, (h, w))
