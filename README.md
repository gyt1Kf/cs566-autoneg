# AutoNeg

CS 566 project: automatic conversion of scanned color negative film into normal photos.

[Project report](website/index.html)

Pipeline:
1. Conservative scan border trimming, with manual crop and rotation options
2. Negative inversion + film base (orange mask) compensation, adapted from darktable's negadoctor
3. Automatic color and exposure correction
4. Dust and scratch detection and removal

## Setup

```
python -m pip install -r requirements.txt
```

## Usage

Run the full pipeline on a scan (from `src/`):

```
python main.py ../data/samples/negative/19930125-05-hk.png ../results/hk.png
```

This saves the corrected image, a `_inverted.npy` file, a `_damage_mask.png`, and processing details in `_metadata.json`. Use `--diagnostics` to also save the image before restoration, and `--overwrite` to replace existing outputs.
Input is read as linear by default, which is what `dng_to_png.py` outputs. For a normal sRGB scan (e.g. a JPEG from a scanner) add `--encoding srgb`.
A consistent orange film border is sampled automatically before cropping; ambiguous or clipped borders fall back to bright percentiles. `--base-roi X Y W H` overrides automatic film-base estimation.

Color correction uses partial white balancing (`--balance-strength 0.5`) and restrained saturation (`--saturation 0.8`). The CLI and editor use print rendering by default: separate black level, exposure, contrast, and smooth highlight compression, with color statistics from the central 90% of the scan. It had the lowest mean color error and highest PSNR across 62 tested RAWs. Against fixed tone, 38 improved and 23 worsened in color error; one changed by less than 0.01. Use `--tone film` for fixed tone or `--tone standard` for the earlier rendering. Positive-preview correction keeps standard rendering.

Uniform borders are trimmed automatically when a clear rectangular frame is found. Use `--no-preparation` to keep the full scan, `--crop X Y W H` for an explicit crop, and `--rotate 90` (also 180 or 270) for clockwise rotation. Cropping happens before rotation; ROIs and supplied damage masks use original-scan coordinates.

Run `python src/gui.py` for the editor, including crop, rotation, and neutral-reference adjustment. Select the scan encoding before opening; Auto assumes JPEG is sRGB and PNG/TIFF/NPY is linear.

Inspect the damage mask: faint or colored defects may be missed. `--damage-mask path.png` supplies an original-scan-sized repair mask. Use `--no-restoration` to disable repair.

Individual steps:

- `dng_to_png.py` - converts DNG scans to 16-bit PNGs (longest side 2000 px by default, change with `--max-side`)
- `negative_inversion.py` - inversion only. Save as `.npy` to keep float precision, `.png` for a preview
- `color_correction.py` - color/exposure correction on an inverted image
- `restoration.py` - dust/scratch detection and inpainting
- `evaluate_restoration.py` - synthetic-damage evaluation
- `evaluate.py` - shared image alignment and scoring functions
- `evaluate_color.py` - compares previous/revised color settings and exports comparison images, corrected PNGs, CSV scores, and a reproducibility manifest; see `results/README.md`

Run tests from the repository root with `python -m unittest discover -s tests -v`.

## Data

Datasets are stored locally and not committed, except `data/samples/`.

- BlueNeg (negative conversion, color): put it in `data/blueneg/`. Sample images are copyright Tien-Tsin Wong, see `data/samples/LICENSE`
- Authentically Damaged & Manually Restored Film Scans (dust and scratches)
- FilmDamageSimulator (synthetic damage with masks)

Outputs go in `results/` (also not committed).

## License

`negative_inversion.py` is adapted from darktable's [negadoctor](https://github.com/darktable-org/darktable/blob/master/src/iop/negadoctor.c) and is GPL-3.0-or-later.
