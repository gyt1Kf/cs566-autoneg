# Evaluation results

The final report is in [website/final-results](../website/final-results/index.html). It includes all 62 RAW comparisons, the eight additional RAW checks, per-image metrics, and the 22 matched calibrated-negadoctor comparisons. The selected print renderer is the CLI and editor default. Fixed tone remains available with `--tone film`.

`color-evaluation/` contains the separate color-only benchmark: 491 already-inverted previews, including 247 paired references. Its main files are `index.html`, `metrics.csv`, `summary.json`, and `manifest.json`. The 244 unpaired images provide visual checks only.

To rerun preview correction into a new directory:

```
python src/evaluate_color.py --input data/blueneg/negative-preview-8bit --reference data/blueneg/pseudogt-8bit --split results/color-evaluation/split.json --output results/color-evaluation-new
```

The website also includes 12 synthetic restoration trials, film-base controls, and earlier conversion experiments. Historical adaptive and conservative tone results are retained for comparison; neither is a final application mode.

Metrics use shared registration and valid-overlap masks against approximate references. These experiments do not establish performance on unseen scanners or film stocks. Generated results and datasets are ignored by Git. BlueNeg photographs are Copyrighted by Tien-Tsin Wong.
