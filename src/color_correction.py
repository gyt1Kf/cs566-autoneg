import argparse
from pathlib import Path

import cv2
import numpy as np

from negative_inversion import _validate_image, linear_to_srgb, load_image

DEFAULT_SATURATION = 0.8
DEFAULT_BALANCE_STRENGTH = 0.5


def _interior(image):
    h, w = image.shape[:2]
    y, x = h // 20, w // 20
    return image[y:h-y, x:w-x]


def stretch_channels(image, low=0.5, high=99.5, *, interior=False, clip_output=True):
    sample = _interior(image) if interior else image
    black = np.percentile(sample, low, axis=(0, 1))
    white = np.percentile(sample, high, axis=(0, 1))
    spread = white - black
    stretched = (image - black) / np.maximum(spread, 1e-6)
    result = np.where(spread > 1e-6, stretched, image)
    return np.clip(result, 0, 1) if clip_output else result


def gray_world(image, strength=DEFAULT_BALANCE_STRENGTH, *, interior=False, clip_output=True):
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("White balance strength must be between 0 and 1.")
    sample = _interior(image) if interior else image
    if not clip_output:
        sample = np.clip(sample, 0, 1)
    means = np.maximum(sample.reshape(-1, 3).mean(axis=0), 1e-6)
    gains = (means.mean() / means) ** strength
    balanced = image * gains
    return np.clip(balanced, 0, 1) if clip_output else balanced


def auto_exposure(image, low=0.18, high=0.5, black=0.01, max_gamma=2.0):
    luminance = image @ np.array([0.2126, 0.7152, 0.0722])
    lit = luminance[luminance > black]
    median = np.clip(np.median(lit if lit.size else luminance), 1e-4, 0.9999)
    gamma = np.log(np.clip(median, low, high)) / np.log(median)
    return image ** np.clip(gamma, 1 / max_gamma, max_gamma)


def _print_tone(image, black=0.04, exposure=None, grade=3.0):
    if exposure is None:
        luminance = _interior(image) @ np.array([0.2126, 0.7152, 0.0722])
        white = float(np.percentile(luminance, 99.5))
        exposure = np.clip(1 / max(white + black, 1e-6), 0.85, 1.15)
    printed = np.maximum((image + black) * exposure, 0) ** grade
    excess = np.maximum(printed - 0.8, 0)
    return np.minimum(printed, 0.8) - 0.2 * np.expm1(-excess / 0.2)


def boost_saturation(srgb, saturation=DEFAULT_SATURATION):
    if not np.isfinite(saturation) or not 0 <= saturation <= 3:
        raise ValueError("Saturation must be between 0 and 3.")
    if saturation == 1:
        return srgb.copy()
    lab = cv2.cvtColor(srgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 1:] = np.clip((lab[..., 1:] - 128) * saturation + 128, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def correct_color_exposure(positive_linear, saturation=DEFAULT_SATURATION,
                           *, balance_strength=DEFAULT_BALANCE_STRENGTH, tone="standard"):
    if tone not in {"standard", "film", "print"}:
        raise ValueError("Tone must be 'standard', 'film', or 'print'.")
    interior = tone != "standard"
    clip_output = tone != "print"
    image = stretch_channels(_validate_image(positive_linear),
                             interior=interior, clip_output=clip_output)
    image = gray_world(image, balance_strength, interior=interior, clip_output=clip_output)
    if tone == "print":
        image = _print_tone(image)
    elif tone == "standard":
        image = auto_exposure(image)
    else:
        image = image ** 2.5
    srgb = np.round(linear_to_srgb(image) * 255).astype(np.uint8)
    return boost_saturation(srgb, saturation)


def save_rgb(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not save {path}")


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument("--saturation", type=float, default=DEFAULT_SATURATION)
    parser.add_argument("--balance-strength", type=float, default=DEFAULT_BALANCE_STRENGTH)
    parser.add_argument("--tone", choices=["standard", "film", "print"])
    args = parser.parse_args()

    encoding = "linear" if args.input.suffix.lower() == ".npy" else "srgb"
    positive = load_image(args.input, encoding)
    save_rgb(args.output, correct_color_exposure(positive, args.saturation,
                                                balance_strength=args.balance_strength,
                                                tone=args.tone or ("print" if encoding == "linear" else "standard")))
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
