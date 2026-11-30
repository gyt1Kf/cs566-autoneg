import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from color_correction import save_rgb


@dataclass
class RestorationResult:
    image: np.ndarray
    mask: np.ndarray
    metadata: dict


def _rgb8(image):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("Restoration expects a nonempty uint8 RGB image after color correction.")
    return image


def detect_damage(image, *, sensitivity=1.0, max_coverage=0.02):
    image = _rgb8(image)
    if not np.isfinite(sensitivity) or not 0.5 <= sensitivity <= 2.0:
        raise ValueError("Sensitivity must be between 0.5 and 2.0.")
    if not np.isfinite(max_coverage) or not 0 < max_coverage <= 0.2:
        raise ValueError("Maximum automatic mask coverage must be in (0, 0.2].")
    h, w = image.shape[:2]
    blank = np.zeros((h, w), np.uint8)
    if min(h, w) < 16:
        return blank, {"status": "skipped_small_image", "mask_fraction": 0.0}
    radius = int(np.clip(round(min(h, w) / 200), 4, 10))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    median_rgb = cv2.medianBlur(image, 2 * radius + 1)
    median = cv2.cvtColor(median_rgb, cv2.COLOR_RGB2GRAY)
    channel_residual = image.astype(np.int16) - median_rgb.astype(np.int16)
    residual = cv2.absdiff(gray, median).astype(np.float32)
    noise = cv2.boxFilter(residual, -1, (8 * radius + 1, 8 * radius + 1), normalize=True)
    threshold = np.maximum(35.0, 5.5 * noise) / sensitivity
    accepted = blank.copy()
    component_count = 0
    for operation in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        contrast = cv2.morphologyEx(gray, operation, kernel).astype(np.float32)
        signed = channel_residual if operation == cv2.MORPH_TOPHAT else -channel_residual
        extreme = (
            image.min(axis=2) >= 255 - 20 * sensitivity
            if operation == cv2.MORPH_TOPHAT
            else image.max(axis=2) <= 20 * sensitivity
        )
        candidates = (
            (contrast > threshold) & (signed.min(axis=2) > threshold * 0.65)
        ).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, 8)
        for label in range(1, n):
            x, y, cw, ch, area = stats[label]
            if area < 3 or x <= 1 or y <= 1 or x + cw >= w - 1 or y + ch >= h - 1:
                continue
            compact = (
                max(cw, ch) <= 4 * radius + 1
                and area <= (2 * radius + 1) ** 2 * 2
                and area / (cw * ch) >= 0.35
                and max(cw, ch) / min(cw, ch) <= 3
            )
            region = labels[y : y + ch, x : x + cw] == label
            extreme_fraction = extreme[y:y + ch, x:x + cw][region].mean()
            compact = compact and extreme_fraction >= 0.8
            scratch = False
            if area >= 12 and max(cw, ch) >= 6 * radius:
                yy, xx = np.nonzero(region)
                eigenvalues = np.linalg.eigvalsh(np.cov(np.stack([xx, yy])))
                straight = (
                    eigenvalues[1] > 30 * max(eigenvalues[0], 0.1)
                    and np.sqrt(max(eigenvalues[0], 0)) * 3.5 <= 2 * radius + 1
                )
                thin = (
                    cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3).max() <= radius
                )
                curved = thin and area / (cw * ch) < 0.20 and area / max(cw, ch) <= 2 * radius + 1
                scratch = (straight or curved) and area <= max(h, w) * (2 * radius + 1)
                if extreme_fraction < 0.8:
                    differences = signed[y:y + ch, x:x + cw][region].astype(float)
                    neutral = differences.min(axis=1) >= 0.7 * differences.max(axis=1)
                    scratch = (scratch and straight and neutral.mean() >= 0.9
                               and ch >= max(4 * cw, 0.15 * h))
            if compact or scratch:
                accepted[y : y + ch, x : x + cw][region] = 255
                component_count += 1
    accepted = cv2.dilate(accepted, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    fraction = float(np.count_nonzero(accepted) / accepted.size)
    metadata = {
        "status": "detected" if fraction else "no_damage_detected",
        "candidate_components": component_count,
        "candidate_mask_fraction": fraction,
        "mask_fraction": fraction,
        "feature_radius": radius,
        "sensitivity": sensitivity,
    }
    if fraction > max_coverage:
        metadata.update(status="skipped_excessive_mask", mask_fraction=0.0)
        return blank, metadata
    return accepted, metadata


def restore_image(image, *, mask=None, sensitivity=1.0, inpaint_radius=3.0):
    image = _rgb8(image)
    if not np.isfinite(inpaint_radius) or not 0 < inpaint_radius <= 20:
        raise ValueError("Inpainting radius must be in (0, 20].")
    if mask is None:
        mask, metadata = detect_damage(image, sensitivity=sensitivity)
    else:
        mask = np.asarray(mask)
        if mask.shape != image.shape[:2] or not np.isfinite(mask).all():
            raise ValueError("Mask must be finite and match the image's height and width.")
        mask = (mask != 0).astype(np.uint8) * 255
        if np.all(mask):
            raise ValueError("Cannot inpaint a mask covering the entire image.")
        metadata = {
            "status": "manual_mask",
            "mask_fraction": float(np.count_nonzero(mask) / mask.size),
        }
    if np.any(mask):
        restored = cv2.inpaint(image, mask, inpaint_radius, cv2.INPAINT_TELEA)
        restored[mask == 0] = image[mask == 0]
    else:
        restored = image.copy()
    metadata["inpaint_radius"] = inpaint_radius
    return RestorationResult(restored, mask, metadata)


def read_mask(path, shape):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is not None and mask.ndim == 3:
        mask = np.any(mask[:, :, :3] != 0, axis=2)
    if mask is None or mask.shape != tuple(shape[:2]):
        raise ValueError("Damage mask must be a readable image matching the input dimensions.")
    return (mask != 0).astype(np.uint8) * 255


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--sensitivity", type=float, default=1.0)
    parser.add_argument("--inpaint-radius", type=float, default=3.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        mask_path = args.output.with_name(args.output.stem + "_damage_mask.png")
        if args.output.suffix.lower() != ".png":
            raise ValueError("Restoration output must be a PNG.")
        for path in (args.output, mask_path):
            if path.resolve() in {args.input.resolve(), args.mask.resolve() if args.mask else None}:
                raise ValueError("Outputs must not overwrite input images or masks.")
            if path.exists() and not args.overwrite:
                raise ValueError(f"Output exists: {path}. Use --overwrite to replace it.")
        raw = cv2.imread(str(args.input), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3:
            raise ValueError("Input must be an 8-bit, three-channel positive image.")
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        mask = read_mask(args.mask, rgb.shape) if args.mask else None
        result = restore_image(
            rgb, mask=mask, sensitivity=args.sensitivity, inpaint_radius=args.inpaint_radius
        )
        save_rgb(args.output, result.image)
        if not cv2.imwrite(str(mask_path), result.mask):
            raise OSError(f"Cannot save {mask_path}")
        print(result.metadata)
        print("Saved:", args.output, "Mask:", mask_path)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
