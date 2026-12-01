import argparse
import csv
import hashlib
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
from evaluate import align, alignment_mask, find_homography, read_rgb, scores
from negative_inversion import load_image

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('psnr', 'ssim', 'delta_e', 'chroma_error')


def comparison(images, labels, width=440, height=330):
    panels = []
    for image, label in zip(images, labels):
        h, w = image.shape[:2]
        scale = min(width / w, (height - 40) / h)
        small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        panel = np.full((height, width, 3), 245, np.uint8)
        sh, sw = small.shape[:2]
        panel[35:35 + sh, (width - sw) // 2:(width - sw) // 2 + sw] = small
        cv2.putText(panel, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (25, 25, 25), 1, cv2.LINE_AA)
        panels.append(panel)
    return np.hstack(panels)


def save_comparison(path, images, labels):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), comparison(images, labels)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"Cannot save {path}")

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


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--input', type=Path, nargs='+', required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--split', type=Path)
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
        if reference:
            group = split.get(name_of(path) + '.pseudogt.png', 'paired')
        elif path.parent.name == 'blue-intact':
            group = 'new_intact'
        else:
            group = 'unpaired_corrupted'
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
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2))
    if summary['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
