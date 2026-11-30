import numpy as np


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


def estimate_film_base(image, high_percentile=99.9):
    original = image
    for _ in range(2):
        h, w = image.shape[:2]
        x, y, cw, ch = detect_frame(image)
        if (x, y, cw, ch) == (0, 0, w, h):
            break
        outside = np.ones((h, w), dtype=bool)
        outside[y:y + ch, x:x + cw] = False
        base = np.median(image[outside], axis=0)
        photo = image[y:y + ch, x:x + cw]
        orange = base[0] > 1.15 * base[1] and base[1] > 1.05 * base[2]
        if orange and np.all(base > 0.01) and np.max(base) < 0.98:
            transmission = photo / base
            if np.percentile(transmission, 99.5) <= 1.03 and np.median(transmission) < 0.95:
                return tuple(float(v) for v in base), "auto_film_border"
        image = photo
    base = np.percentile(original, high_percentile, axis=(0, 1))
    return tuple(float(v) for v in base), "input_percentiles"
