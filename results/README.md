Open `color-evaluation/index.html` for the color comparison gallery. It includes all 491 previews, per-image corrected PNGs, scores for the 247 pairs with pseudo-ground-truth references, and four negative-pipeline controls. The 244 unpaired previews are visual/processing checks only.

Files in `color-evaluation/`:

- `summary.json`: overall and per-group metrics
- `metrics.csv`: per-image scores, outcomes, and clipping measurements
- `manifest.json`: source hashes, settings, alignment transforms, and input hashes
- `split.json`: the existing development/evaluation split by film roll
- `comparisons/`, `corrected/`, `negative-controls/`: images and full-pipeline diagnostics

Re-run from the repository root into a new, empty output directory:

```
python src/evaluate_color.py --input data/blueneg/negative-preview-8bit --reference data/blueneg/pseudogt-8bit --split results/color-evaluation/split.json --negative-controls data/samples/negative --output results/color-evaluation-new
```

Previous settings are balance strength 1.0 / saturation 1.2; revised settings are 0.5 / 0.8. Scoring uses fixed registration shared by both outputs, valid overlap, and a maximum reference side of 480 pixels. Failed alignments are reported and excluded. These are already-inverted previews; the scored comparison evaluates color correction, not the entire negative pipeline.

The added 194 blue-intact previews are from [BlueNeg](https://huggingface.co/datasets/ttgroup/blueneg-release). Dataset provenance is recorded in `data/blueneg/source-manifest.json`. Images are Copyrighted by Tien-Tsin Wong. Generated results and downloaded images remain ignored by Git.
