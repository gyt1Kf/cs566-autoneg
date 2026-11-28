import cv2
import numpy as np
from negative_inversion import linear_to_srgb, srgb_to_linear
from region_detection import RegionGraph

PREVIEW_WIDTH = 760
PREVIEW_HEIGHT = 440


def suggest_regions(rgb):
    h, w = rgb.shape[:2]
    scale = min(PREVIEW_WIDTH / w, PREVIEW_HEIGHT / h, 1)
    small = cv2.resize(rgb, (max(1, round(w*scale)), max(1, round(h*scale))),
                       interpolation=cv2.INTER_AREA)
    return small, RegionGraph(small).labels()


def neutral_adjustment(sample, mask):
    colors = sample[mask > 0]
    selected_count = len(colors)
    colors = colors[(colors.min(axis=1) > 8) & (colors.max(axis=1) < 248)]
    if len(colors) < max(12, selected_count / 4):
        raise ValueError("Select a larger, evenly lit neutral area.")
    median = srgb_to_linear(np.median(colors, axis=0) / 255)
    target = median @ [0.2126, 0.7152, 0.0722]
    gain = target / median
    ramp = srgb_to_linear(np.arange(256) / 255)[:, None]
    lut = np.rint(255 * linear_to_srgb(ramp * gain)).astype(np.uint8)
    return lambda rgb: lut[rgb, np.arange(3)]
