import argparse
import contextlib
import csv
import hashlib
import html
import io
import json
import platform
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from color_correction import (
    DEFAULT_BALANCE_STRENGTH,
    DEFAULT_SATURATION,
    correct_color_exposure,
    save_rgb,
)
from color_report import save_comparison, write_report
from evaluate import align, alignment_mask, find_homography, read_rgb, scores
from main import run_pipeline
from negative_inversion import load_image

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('psnr', 'ssim', 'delta_e', 'chroma_error')


def name_of(path):
    return path.name.split('.')[0]


def aggregate(records):
    paired = [r for r in records if r.get('before')]
    result = {'images': len(records), 'paired': len(paired),
              'improved': sum(r['outcome'] == 'improved' for r in paired),
              'worse': sum(r['outcome'] == 'worse' for r in paired),
              'unchanged': sum(r['outcome'] == 'unchanged' for r in paired)}
    for stage in ('before', 'after'):
        for metric in METRICS:
            values = [r[stage][metric] for r in paired if r[stage][metric] is not None]
            result[f'{stage}_{metric}'] = float(np.mean(values)) if values else None
    for stage in ('before', 'after'):
        values = [r[f'{stage}_clipped_fraction'] for r in records if f'{stage}_clipped_fraction' in r]
        result[f'{stage}_clipped_fraction'] = float(np.mean(values)) if values else None
    return result


def process_image(path, reference, group, output, max_side):
    name = name_of(path)
    identifier = path.parent.name + '__' + name
    row = {'name': name, 'subset': path.parent.name, 'group': group, 'outcome': 'unpaired',
           'input': str(path.resolve()), 'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    linear = load_image(path, 'srgb')
    source = read_rgb(path)
    before = correct_color_exposure(linear, saturation=1.2, balance_strength=1)
    after = correct_color_exposure(linear)
    if after.shape != source.shape or after.dtype != np.uint8:
        raise ValueError('Correction changed image dimensions or output type')
    row['dimensions'] = list(after.shape[:2])
    for label, image in (('before', before), ('after', after)):
        row[f'{label}_clipped_fraction'] = float(np.any((image <= 1) | (image >= 254), axis=2).mean())
    row['corrected'] = f'corrected/{identifier}.png'
    save_rgb(output / row['corrected'], after)
    images, labels = [before, after], ['Previous', 'Revised']
    if reference is not None:
        ref = read_rgb(reference)
        row['reference'] = str(reference.resolve())
        row['reference_sha256'] = hashlib.sha256(reference.read_bytes()).hexdigest()
        cv2.setRNGSeed(566)
        transform = find_homography(source, ref)
        row['outcome'] = 'alignment_failed'
        row['reason'] = 'Alignment failed; no scores assigned'
        if transform is not None:
            h, w = ref.shape[:2]
            scale = min(1, max_side / max(h, w))
            ref = cv2.resize(ref, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            transform = np.diag([scale, scale, 1]) @ transform
            valid = alignment_mask(source, ref, transform)
            row['valid_fraction'] = float(valid.mean())
            row['transform_to_scoring_reference'] = transform.tolist()
            if valid.mean() >= .5:
                warped = [align(image, ref, transform) for image in (before, after)]
                for label, image in zip(('before', 'after'), warped):
                    values = scores(image, ref, valid)
                    row[label] = {key: float(value) if np.isfinite(value) else None for key, value in zip(METRICS, values)}
                row['delta_e_change'] = row['after']['delta_e'] - row['before']['delta_e']
                delta = row['delta_e_change']
                row['outcome'] = 'improved' if delta < -.01 else 'worse' if delta > .01 else 'unchanged'
                row.pop('reason')
                images = warped + [ref]
                labels = ['Previous (aligned)', 'Revised (aligned)', 'Reference']
            else:
                row['reason'] = 'Less than 50% valid aligned overlap; no scores assigned'
        if row['outcome'] == 'alignment_failed':
            images, labels = [before, after, read_rgb(reference)], ['Previous', 'Revised', 'Reference (unaligned)']
    row['comparison'] = f'comparisons/{identifier}.jpg'
    save_comparison(output / row['comparison'], images, labels)
    return row


def negative_controls(folder, output):
    destination = output / 'negative-controls'
    destination.mkdir()
    cards = []
    for path in sorted(folder.glob('*.png')):
        target = destination / path.name
        with contextlib.redirect_stdout(io.StringIO()):
            run_pipeline(path, target, diagnostics=True)
        positive = np.load(destination / (path.stem + '_inverted.npy'))
        before = correct_color_exposure(positive, saturation=1.2, balance_strength=1)
        after = read_rgb(destination / (path.stem + '_before_restoration.png'))
        comparison = path.stem + '_comparison.jpg'
        save_comparison(destination / comparison, [before, after, read_rgb(target)],
                        ['Previous color', 'Revised color', 'Revised + repair'])
        cards.append(f'<h2>{html.escape(path.name)}</h2><img style="max-width:100%" src="{comparison}">')
    document = ('<!doctype html><meta charset="utf-8"><title>Negative pipeline controls</title>'
                '<body style="font-family:system-ui;margin:32px"><a href="../index.html">Back to results</a>'
                '<h1>Negative-scan pipeline controls</h1><p>Full pipeline smoke checks; no reference accuracy scores.</p>'
                + ''.join(cards) + '<p>BlueNeg images: Copyrighted by Tien-Tsin Wong.</p></body>')
    (destination / 'index.html').write_text(document)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--input', type=Path, nargs='+', required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--split', type=Path)
    parser.add_argument('--negative-controls', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/color-evaluation')
    parser.add_argument('--max-side', type=int, default=480)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.max_side < 32 or args.workers < 1:
        parser.error('Require max-side >= 32 and workers >= 1')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use an empty output directory to avoid mixing evaluation runs')
    paths = sorted({p for root in args.input for p in root.rglob('*.preview.png')})
    if not paths:
        parser.error('No *.preview.png inputs found')
    identifiers = [p.parent.name + '__' + name_of(p) for p in paths]
    if len(set(identifiers)) != len(identifiers):
        parser.error('Input filenames must be unique within each subset')
    references = {name_of(p): p for p in args.reference.rglob('*.pseudogt.png')} if args.reference else {}
    split = json.loads(args.split.read_text()) if args.split else {}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
    cv2.setNumThreads(1)

    def process(path):
        reference = references.get(name_of(path))
        group = split.get(name_of(path) + '.pseudogt.png', 'paired') if reference else 'new_intact' if path.parent.name == 'blue-intact' else 'unpaired_corrupted'
        try:
            return process_image(path, reference, group, args.output, args.max_side)
        except (ValueError, OSError, cv2.error, RuntimeError) as error:
            return {'name': name_of(path), 'group': group, 'outcome': 'error', 'reason': str(error)}

    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(process, paths):
            records.append(row)
            if len(records) % 25 == 0:
                print(f'Processed {len(records)}/{len(paths)}', flush=True)
    groups = defaultdict(list)
    for row in records:
        groups[row['group']].append(row)
    summary = {'attempted': len(paths), 'processed': sum(r['outcome'] != 'error' for r in records),
               'errors': sum(r['outcome'] == 'error' for r in records), 'max_side': args.max_side,
               'alignment_failures': sum(r['outcome'] == 'alignment_failed' for r in records),
               'paired': aggregate([r for r in records if r.get('before')]),
               'groups': {key: aggregate(value) for key, value in sorted(groups.items())}}
    fields = ['name', 'subset', 'group', 'outcome', 'delta_e_change', 'valid_fraction', 'before_clipped_fraction', 'after_clipped_fraction', 'reason']
    fields += [f'{stage}_{metric}' for stage in ('before', 'after') for metric in METRICS]
    with (args.output / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            flat = {key: row.get(key) for key in fields}
            for stage in ('before', 'after'):
                flat.update({f'{stage}_{metric}': row.get(stage, {}).get(metric) for metric in METRICS})
            writer.writerow(flat)
    manifest = {'command': [sys.executable, *sys.argv], 'python': platform.python_version(),
                'opencv': cv2.__version__, 'numpy': np.__version__,
                'settings': {'saturation': DEFAULT_SATURATION, 'balance_strength': DEFAULT_BALANCE_STRENGTH},
                'baseline_settings': {'saturation': 1.2, 'balance_strength': 1},
                'source_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
                'images': records}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    if args.negative_controls:
        negative_controls(args.negative_controls, args.output)
    write_report(args.output, summary, records)
    print(json.dumps(summary, indent=2))
    if summary['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
