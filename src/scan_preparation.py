from dataclasses import dataclass

import numpy as np

from negative_inversion import _region, _validate_image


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


def detect_frame(image):
    h, w = image.shape[:2]
    full = (0, 0, w, h)
    if min(h, w) < 32:
        return full
    border = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    background = np.median(border, axis=0)
    deviation = np.max(np.abs(border - background), axis=1)
    tolerance = max(0.008, float(np.percentile(deviation, 95)) * 3)
    if tolerance > 0.04:
        return full
    foreground = np.max(np.abs(image - background), axis=2) > tolerance
    rows = np.flatnonzero(foreground.mean(axis=1) > 0.10)
    cols = np.flatnonzero(foreground.mean(axis=0) > 0.10)
    if not len(rows) or not len(cols):
        return full
    x, right = int(cols[0]), int(cols[-1]) + 1
    y, bottom = int(rows[0]), int(rows[-1]) + 1
    cw, ch = right - x, bottom - y
    if min(x, y, w - right, h - bottom) < 2 or cw < 0.6 * w or ch < 0.6 * h:
        return full
    outside = foreground.copy()
    outside[y:bottom, x:right] = False
    border_area = h * w - cw * ch
    if outside.sum() / border_area > 0.01:
        return full
    edges = (foreground[y, x:right], foreground[bottom - 1, x:right],
             foreground[y:bottom, x], foreground[y:bottom, right - 1])
    if min(edge.mean() for edge in edges) < 0.80:
        return full
    return x, y, cw, ch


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
