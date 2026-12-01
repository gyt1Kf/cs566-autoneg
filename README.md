# AutoNeg

A CS 566 project that turns scanned color negatives into digital photos. AutoNeg handles inversion, color correction, and optional dust and scratch removal. The editor also supports cropping and rotation.

See the [project report](website/index.html) for results and image comparisons.

## Run the editor

Install Python 3.10 or newer with Tk support. From the project folder, run:

```sh
python -m pip install -r requirements.txt
python src/gui.py
```

Open a scan, apply the processing steps, and save the result as a PNG. You can adjust the colors or turn off dust and scratch removal if needed.

For a PNG or TIFF from a regular scanner, select sRGB before opening it. Use linear for scans decoded with the project's DNG converter.

## Command line

To convert the included sample:

```sh
python src/main.py data/samples/negative/19930125-05-hk.png results/hk.png
```

For a regular JPEG or sRGB scan, add `--encoding srgb`. Add `--no-restoration` to skip dust and scratch removal.

## Data and credits

RAW scans and generated results stay local and are excluded from Git. A few sample images are included in `data/samples/`.

BlueNeg photographs are copyrighted by Tien-Tsin Wong; see [sample image terms](data/samples/LICENSE). The inversion code is adapted from darktable's [negadoctor](https://github.com/darktable-org/darktable/blob/release-5.6.2/src/iop/negadoctor.c) under GPL-3.0-or-later.
