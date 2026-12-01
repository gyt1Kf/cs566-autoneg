# Evaluation results

The [project report](../website/index.html) shows the main results. Supporting measurements are in [evaluation-data.zip](../website/downloads/evaluation-data.zip).

`evaluate_color.py` compares previous and revised correction on positive previews. It saves corrected PNGs, comparison images, `metrics.csv`, `summary.json`, `manifest.json`, and `split.json`. Images without references are visual checks only.

To rerun preview correction into a new directory:

```
python src/evaluate_color.py --input data/blueneg/negative-preview-8bit --reference data/blueneg/pseudogt-8bit --split results/color-evaluation/split.json --output results/color-evaluation-new
```

`evaluate_restoration.py` tests added dust and scratches, saving comparison images and `metrics.json`.

Metrics use shared alignment and valid-overlap masks against approximate references. Generated results and datasets are ignored by Git. BlueNeg photographs are Copyrighted by Tien-Tsin Wong.
