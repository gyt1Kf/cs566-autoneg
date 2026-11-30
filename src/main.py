import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from color_correction import (
    DEFAULT_BALANCE_STRENGTH,
    DEFAULT_SATURATION,
    correct_color_exposure,
    save_rgb,
)
from negative_inversion import estimate_parameters, invert_negative, load_image
from restoration import read_mask, restore_image
from scan_preparation import prepare_scan
from scan_analysis import estimate_film_base


def run_pipeline(
    input_path,
    output_path,
    encoding="linear",
    base_roi=None,
    range_roi=None,
    saturation=DEFAULT_SATURATION,
    *,
    balance_strength=DEFAULT_BALANCE_STRENGTH,
    tone="print",
    preparation=True,
    crop=None,
    rotation=0,
    restoration=True,
    damage_mask=None,
    sensitivity=1.0,
    diagnostics=False,
    overwrite=False,
):
    input_path, output_path = Path(input_path), Path(output_path)
    if output_path.suffix.lower() != ".png":
        raise ValueError("Pipeline output must be a PNG.")
    if not restoration and damage_mask is not None:
        raise ValueError("A damage mask cannot be used with restoration disabled.")
    paths = {
        "output": output_path,
        "inverted": output_path.with_name(output_path.stem + "_inverted.npy"),
        "metadata": output_path.with_name(output_path.stem + "_metadata.json"),
    }
    if restoration:
        paths["mask"] = output_path.with_name(output_path.stem + "_damage_mask.png")
    if diagnostics:
        paths["before"] = output_path.with_name(output_path.stem + "_before_restoration.png")
    inputs = {input_path.resolve()}
    if damage_mask is not None:
        inputs.add(Path(damage_mask).resolve())
    for path in paths.values():
        if path.resolve() in inputs:
            raise ValueError("Outputs must not overwrite input images or masks.")
        if path.exists() and not overwrite:
            raise ValueError(f"Output exists: {path}. Use --overwrite to replace it.")

    negative = load_image(input_path, encoding)
    base, base_source = estimate_film_base(negative) if base_roi is None else (None, "base_roi")
    params = estimate_parameters(negative, dmin=base, base_roi=base_roi, range_roi=range_roi)
    prepared = prepare_scan(negative, automatic=preparation, crop=crop, rotation=rotation)
    if range_roi is None and prepared.crop != (0, 0, negative.shape[1], negative.shape[0]):
        params = estimate_parameters(prepared.image, dmin=params.dmin)
    positive = invert_negative(prepared.image, params)
    corrected = correct_color_exposure(positive, saturation=saturation,
                                      balance_strength=balance_strength, tone=tone)
    metadata = {
        "inversion": asdict(params),
        "film_base_source": base_source,
        "base_roi": base_roi,
        "range_roi": range_roi,
        "encoding": encoding,
        "saturation": saturation,
        "balance_strength": balance_strength,
        "tone": tone,
        "preparation": prepared.metadata(),
        "restoration": {"status": "disabled"},
    }
    result = None
    if restoration:
        mask = read_mask(damage_mask, negative.shape) if damage_mask else None
        if mask is not None:
            mask = prepared.transform_mask(mask)
        result = restore_image(corrected, mask=mask, sensitivity=sensitivity)
        metadata["restoration"] = result.metadata
    save_rgb(output_path, result.image if result else corrected)
    np.save(paths["inverted"], positive, allow_pickle=False)
    if result and not cv2.imwrite(str(paths["mask"]), result.mask):
        raise OSError(f"Cannot save {paths['mask']}")
    if diagnostics:
        save_rgb(paths["before"], corrected)
    paths["metadata"].write_text(json.dumps(metadata, indent=2) + "\n")
    print("Restoration:", metadata["restoration"])
    print("Saved:", output_path)
    return metadata


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--encoding", choices=["srgb", "linear"], default="linear")
    parser.add_argument("--base-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--range-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--saturation", type=float, default=DEFAULT_SATURATION)
    parser.add_argument("--balance-strength", type=float, default=DEFAULT_BALANCE_STRENGTH)
    parser.add_argument("--tone", choices=["standard", "film", "print"], default="print")
    parser.add_argument("--no-preparation", action="store_true")
    parser.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0)
    parser.add_argument("--no-restoration", action="store_true")
    parser.add_argument("--damage-mask", type=Path)
    parser.add_argument("--sensitivity", type=float, default=1.0)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        run_pipeline(
            args.input,
            args.output,
            encoding=args.encoding,
            base_roi=tuple(args.base_roi) if args.base_roi else None,
            range_roi=tuple(args.range_roi) if args.range_roi else None,
            saturation=args.saturation,
            balance_strength=args.balance_strength,
            tone=args.tone,
            preparation=not args.no_preparation,
            crop=tuple(args.crop) if args.crop else None,
            rotation=args.rotate,
            restoration=not args.no_restoration,
            damage_mask=args.damage_mask,
            sensitivity=args.sensitivity,
            diagnostics=args.diagnostics,
            overwrite=args.overwrite,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
