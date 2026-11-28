import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from color_correction import save_rgb
from restoration import restore_image


def synthetic_damage(image, seed=566):
    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    if min(h, w) < 64:
        raise ValueError("Synthetic damage requires an image at least 64 pixels wide and high.")
    damaged = image.copy()
    mask = np.zeros((h, w), np.uint8)
    scale = max(1, min(h, w) / 800)
    for _ in range(35):
        center = (int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10)))
        radius = int(rng.integers(1, 4) * scale)
        value = int(rng.choice([5, 250]))
        cv2.circle(damaged, center, radius, (value,) * 3, -1)
        cv2.circle(mask, center, radius, 255, -1)
    for _ in range(3):
        x = int(rng.integers(w // 5, 4 * w // 5))
        y = int(rng.integers(10, h // 2))
        end = (int(np.clip(x + rng.integers(-w // 10, w // 10), 5, w - 6)), min(h - 6, y + h // 3))
        value = int(rng.choice([5, 250]))
        width = int(rng.integers(1, 3) * scale)
        cv2.line(damaged, (x, y), end, (value,) * 3, width)
        cv2.line(mask, (x, y), end, 255, width)
    return damaged, mask


def measure(reference, image):
    return {
        "psnr": float(peak_signal_noise_ratio(reference, image, data_range=255)),
        "ssim": float(structural_similarity(reference, image, channel_axis=2, data_range=255)),
    }


def evaluate_image(reference, seed=566):
    damaged, truth = synthetic_damage(reference, seed)
    result = restore_image(damaged)
    oracle = restore_image(damaged, mask=truth)
    control = restore_image(reference)
    predicted, actual = result.mask > 0, truth > 0
    overlap = np.count_nonzero(predicted & actual)
    error_before = np.abs(damaged.astype(float) - reference)
    error_after = np.abs(result.image.astype(float) - reference)
    metrics = {
        "seed": seed,
        "damaged": measure(reference, damaged),
        "automatic": measure(reference, result.image),
        "known_mask": measure(reference, oracle.image),
        "mask_precision": overlap / max(1, np.count_nonzero(predicted)),
        "mask_recall": overlap / max(1, np.count_nonzero(actual)),
        "damage_mae_before": float(error_before[actual].mean()),
        "damage_mae_after": float(error_after[actual].mean()),
        "outside_damage_mae": float(error_after[~actual].mean()),
        "unchanged_source_edited_fraction": float(
            np.any(control.image != reference, axis=2).mean()
        ),
        "restoration_status": result.metadata["status"],
    }
    return metrics, (
        reference,
        damaged,
        result.image,
        cv2.cvtColor(result.mask, cv2.COLOR_GRAY2RGB),
    )


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("input", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/restoration_eval"))
    parser.add_argument("--seed", type=int, default=566)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for path in args.input:
        raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if raw is None:
            parser.error(f"Cannot read {path}")
        reference = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        for trial in range(args.trials):
            metrics, images = evaluate_image(reference, args.seed + trial)
            records.append({"image": path.name, **metrics})
            if trial == 0:
                panels = []
                for label, image in zip(
                    ("Reference", "Injected damage", "Automatic repair", "Detected mask"), images
                ):
                    panel = cv2.resize(image, (360, round(image.shape[0] * 360 / image.shape[1])))
                    panel = cv2.copyMakeBorder(
                        panel, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)
                    )
                    cv2.putText(
                        panel,
                        label,
                        (8, 21),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        1,
                        cv2.LINE_AA,
                    )
                    panels.append(panel)
                save_rgb(args.output / (path.stem + "_comparison.png"), np.hstack(panels))
        print(
            path.name,
            "PSNR",
            round(metrics["damaged"]["psnr"], 2),
            "->",
            round(metrics["automatic"]["psnr"], 2),
        )
    summary = {
        "images": len(args.input),
        "trials_per_image": args.trials,
        "mean_psnr_damaged": float(np.mean([r["damaged"]["psnr"] for r in records])),
        "mean_psnr_automatic": float(np.mean([r["automatic"]["psnr"] for r in records])),
        "mean_psnr_known_mask": float(np.mean([r["known_mask"]["psnr"] for r in records])),
        "mean_mask_precision": float(np.mean([r["mask_precision"] for r in records])),
        "mean_mask_recall": float(np.mean([r["mask_recall"] for r in records])),
        "mean_unchanged_source_edited_fraction": float(
            np.mean([r["unchanged_source_edited_fraction"] for r in records])
        ),
    }
    (args.output / "metrics.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
