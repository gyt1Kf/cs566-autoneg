import html
import json
from pathlib import Path

import cv2
import numpy as np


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


def write_report(output, summary, records):
    paired = summary['paired']
    cards = []
    for row in records:
        name = html.escape(row['name'])
        group = html.escape(row['group'])
        outcome = html.escape(row['outcome'])
        if row.get('before'):
            detail = f"ΔE00 {row['before']['delta_e']:.2f} → {row['after']['delta_e']:.2f} · {outcome}"
        else:
            detail = html.escape(row.get('reason') or 'No reference: visual and processing checks only')
        preview = ''
        if row.get('comparison'):
            url = html.escape(row['comparison'], quote=True)
            preview = f'<a href="{url}"><img loading="lazy" src="{url}" alt="Previous and revised: {name}"></a>'
        export = ''
        if row.get('corrected'):
            export = f'<a href="{html.escape(row["corrected"], quote=True)}">Corrected PNG</a>'
        cards.append(f'<article data-name="{name.lower()}" data-group="{group}" data-outcome="{outcome}">'
                     f'<h3>{name}</h3><p>{group} · {detail}</p>{preview}<p>{export}</p></article>')
    groups = sorted({r['group'] for r in records})
    options = ''.join(f'<option>{html.escape(g)}</option>' for g in groups)
    table = []
    for group, values in summary['groups'].items():
        metric = f"{values['before_delta_e']:.2f} → {values['after_delta_e']:.2f}" if values['paired'] else 'Not scored'
        table.append(f'<tr><td>{html.escape(group)}</td><td>{values["images"]}</td><td>{values["paired"]}</td>'
                     f'<td>{values["improved"]} / {values["worse"]}</td><td>{metric}</td></tr>')
    controls = '<p><a href="negative-controls/index.html">Four negative-scan pipeline controls</a></p>' if (output / 'negative-controls/index.html').exists() else ''
    document = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoNeg · Color evaluation</title><style>
body{font:16px/1.5 system-ui,sans-serif;background:#f3f4f6;color:#18212b;margin:0}main{max-width:1280px;margin:auto;padding:32px}
h1{margin:0;font-size:32px}h2{font-size:22px}h3{font-size:16px;overflow-wrap:anywhere}p{color:#4b5563}
a{color:#1555a0}header,.summary,article{background:white;padding:24px;border:1px solid #dde2e7;border-radius:12px;margin-bottom:20px}
.metrics{display:flex;gap:32px;flex-wrap:wrap}.metrics strong{display:block;font-size:30px;color:#18212b}
.filters{position:sticky;top:0;display:flex;gap:12px;flex-wrap:wrap;padding:16px 0;background:#f3f4f6;z-index:1}
input,select{font:inherit;padding:9px;border:1px solid #cbd2d9;border-radius:6px}input{flex:1;min-width:180px}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,540px),1fr));gap:16px}article{margin:0;padding:16px}article img{width:100%;height:auto}article p{font-size:14px}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:9px;border-bottom:1px solid #e5e7eb}footer{font-size:13px;padding:24px 0}article[hidden]{display:none}
</style><main><header><h1>AutoNeg color evaluation</h1><p>Previous correction → revised correction → reference, when available.</p>
<div class="metrics"><div><strong>__TOTAL__</strong>processed previews</div><div><strong>__PAIRED__</strong>scored pairs</div><div><strong>__BETTER__ / __WORSE__</strong>improved / worse</div><div><strong>__ERROR__</strong>mean ΔE00, lower is better</div></div>
<p>Settings are frozen: previous balance 1.0 / saturation 1.2; revised balance 0.5 / saturation 0.8. No settings were tuned on the added images.</p>
<p>These inputs are already-inverted previews. Scores assess color correction only. Images without references are not included in improvement counts. Reference images are pseudo-ground truth.</p>
<p>Both corrections use the same alignment and valid overlap. Scores use reference images reduced to at most __SIDE__ pixels; corrected PNGs retain source dimensions. Alignment failures are listed and not scored.</p>
<p><a href="summary.json">Summary JSON</a> · <a href="metrics.csv">Per-image CSV</a> · <a href="manifest.json">Reproduction manifest</a> · <a href="split.json">Development/evaluation split</a></p>__CONTROLS__</header>
<section class="summary"><h2>Coverage</h2><div style="overflow:auto"><table><tr><th>Group</th><th>Images</th><th>Scored pairs</th><th>Better / worse</th><th>Mean ΔE00</th></tr>__TABLE__</table></div>
<p>Development and evaluation are grouped by film roll. This dataset was used in earlier iterations; these groups describe the most recent parameter-selection split. The added blue-intact subset is unpaired.</p></section>
<div class="filters"><input id="search" aria-label="Search filenames" placeholder="Search image or location"><select id="group" aria-label="Filter group"><option value="">All groups</option>__OPTIONS__</select><select id="outcome" aria-label="Filter outcome"><option value="">All outcomes</option><option>improved</option><option>worse</option><option>unchanged</option><option>unpaired</option><option>alignment_failed</option><option>error</option></select><span id="count"></span></div>
<section class="gallery">__CARDS__</section><footer>BlueNeg images: Copyrighted by Tien-Tsin Wong. <a href="https://huggingface.co/datasets/ttgroup/blueneg-release">Dataset and license</a>. Prepared for CS 566; local results only.</footer></main>
<script>
const cards=[...document.querySelectorAll('article')];
function filter(){const query=document.getElementById('search').value.toLowerCase(),group=document.getElementById('group').value,outcome=document.getElementById('outcome').value;let count=0;
for(const card of cards){card.hidden=!(card.dataset.name.includes(query)&&(!group||card.dataset.group===group)&&(!outcome||card.dataset.outcome===outcome));if(!card.hidden)count++;}document.getElementById('count').textContent=count+' images';}
for(const id of ['search','group','outcome'])document.getElementById(id).addEventListener('input',filter);filter();
</script></html>'''
    replacements = {'__TOTAL__': str(summary['processed']), '__PAIRED__': str(paired['paired']),
                    '__BETTER__': str(paired['improved']), '__WORSE__': str(paired['worse']),
                    '__ERROR__': f"{paired['before_delta_e']:.2f} → {paired['after_delta_e']:.2f}" if paired['paired'] else 'N/A',
                    '__SIDE__': str(summary['max_side']), '__TABLE__': ''.join(table),
                    '__OPTIONS__': options, '__CARDS__': ''.join(cards), '__CONTROLS__': controls}
    for token, value in replacements.items():
        document = document.replace(token, value)
    (output / 'index.html').write_text(document)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
