"""Static, self-contained heatmaps for h_metrics.py."""
from html import escape
from itertools import groupby


STYLE = """
*{box-sizing:border-box} body{margin:0;background:#f5f6f8;color:#162937;font:15px/1.5 system-ui,sans-serif}
main{max-width:1600px;margin:auto;padding:18px 3vw 70px}h1,h2,h3{line-height:1.2;letter-spacing:-.02em}
h1{margin-bottom:.2em}h2{margin-top:2em;border-top:1px solid #c3ced7;padding-top:.8em}h3{font-size:1.05em}
p{max-width:105ch}a{color:#075a87}nav{display:flex;gap:14px;flex-wrap:wrap;margin:1.2em 0}
.note{border-left:4px solid #c88119;background:#fff4d9;padding:10px 14px}.scroll{overflow:auto;max-height:72vh}
table{font-size:13px;white-space:nowrap;font-variant-numeric:tabular-nums;border-spacing:2px;width:100%}
th,td{background:white;padding:5px 8px;text-align:right}th{background:#e6ecf1}
thead th{background:#233d52;color:white;position:sticky;top:0;z-index:2}th:first-child{text-align:left;position:sticky;left:0}
thead th:first-child{z-index:3}.heat td,.heat thead th:not(:first-child){text-align:center;padding:5px;min-width:60px}
small{display:block;font-size:11px;font-weight:400;opacity:.84}.na{background:#eef1f4;color:#647581}
b{font-weight:650}
"""


def pct(x):
    if x is None:
        return '—'
    if 1e-12 < x < .001:
        return '&lt;0.1%'
    if .999 < x < 1 - 1e-12:
        return '&gt;99.9%'
    return f'{x:.1%}'


def table(headers, rows, style=''):
    head = ''.join(f'<th>{x}</th>' for x in headers)
    body = ''.join(f'<tr>{row}</tr>' for row in rows)
    return (f'<div class="scroll"><table class="{style}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def cell(value, label, detail, pages, total, color, tip=''):
    if value is None:
        return f'<td class="na">—<small>{pages}/{total}</small></td>'
    alpha = .07 + .53 * min(1, max(0, value))
    return (f'<td title="{tip}" style="background:rgba({color},{alpha:.3f})"><b>{label}</b>'
            f'<small>{detail}</small><small>{pages}/{total}</small></td>')


def heat(data, layers, mode, speed=False):
    arms, eligible = data['arms'], data['eligible']
    rows = []
    cool, warm, blue = '38,174,145', '238,129,61', '93,152,226'
    max_time = max((r['seconds_per_page'] or 0 for r in data['metrics']), default=0) or 1
    for (layer, model), group in groupby(data['metrics'], lambda r: (r['layer'], r['model'])):
        if layer not in layers or (speed and layer == 'picture' and model != 'historic'):
            continue
        label = model if speed or len(layers) == 1 else f'{model} · {layer}'
        row = f'<th>{label}</th>'
        for r in group:
            target = r['target']
            if speed:
                avg = r['seconds_per_page']
                row += cell(avg/max_time if avg is not None else None, f'{avg or 0:.2f}',
                            f"Σ {r['seconds'] or 0:.1f}", r['pages'], r['expected_pages'], blue)
            elif mode == 'hits':
                row += cell(r['hit_pooled'], pct(r['hit_pooled']), f"{r['hits']}/{r['patches']}",
                            r[target + '_pages'], eligible[target], cool)
            elif mode == 'change':
                gain, loss = r['recovered_macro'], r['lost_macro']
                delta = gain-loss if gain is not None else None
                row += cell(abs(delta) if delta is not None else None, f'+{pct(gain)} −{pct(loss)}',
                            f"+{r['recovered_hits']} −{r['lost_hits']} hits", r['paired_pages'], eligible[target],
                            cool if (delta or 0) >= 0 else warm,
                            f"Default {pct(r['default_macro'])} · +{r['recovered_px']:,} −{r['lost_px']:,} / "
                            f"{r['paired_px']:,} text pixels · {r['paired_patches']} patches")
            else:
                key = {'target': target, 'opposite': 'picture' if target == 'text' else 'text'}.get(mode, mode)
                value = r[key + '_macro']
                row += cell(value, pct(value), pct(r[key + '_pooled']), r[key + '_pages'], eligible[key],
                            cool if mode == 'target' else warm,
                            f"{r[key + '_covered']:,} / {r[key + '_px']:,} {key} pixels")
        rows.append(row)
    headers = [f'{arm}<small>{n} windows</small>' if speed else arm for arm, n in arms.items()]
    return table(['Model / arm', *headers], rows, 'heat')


def pair_table(data, layer):
    eligible = data['eligible']
    opposite = 'picture' if layer == 'text' else 'text'
    headers = ['Models A + B', 'Arms A / B', 'Pages', 'A', 'B', 'A only', 'B only', 'Both', 'Union',
               'Gain', 'Union hits', 'On ' + opposite, 'Pattern', 'Paper', 'Blank', 's/page']
    def row(r):
        def field(k):
            return f"<td>{pct(r[k + '_macro'])}<small>{pct(r[k + '_pooled'])}</small></td>"
        line = (f"<th>{r['model_a']} + {r['model_b']}</th><td>{r['arm_a']} / {r['arm_b']}</td>"
                f"<td>{r[layer + '_pages']}/{eligible[layer]}</td>")
        line += ''.join(field(k) for k in ('a', 'b', 'a_only', 'b_only', 'both', layer, 'gain'))
        line += f"<td>{r['union_hits']}/{r['patches']}</td>" if r['patches'] else '<td>—</td>'
        for k in (opposite, 'pattern', 'paper', 'blank'):
            line += f"<td>{pct(r[k + '_macro'])}<small>{r[k + '_pages']}/{eligible[k]}</small></td>"
        seconds = r['seconds_per_page']
        line += f"<td>{seconds:.2f}<small>{r['pages']} pages</small></td>" if seconds is not None else '<td>—</td>'
        return line
    pairs = [r for r in data['complement'] if r['layer'] == layer]
    best = [row(r) for r in pairs if r['best_arms']]
    base = [row(r) for r in pairs if r['arm_a'] == r['arm_b'] == 'H1a']
    return (f'<h3>{layer.title()} · H1a full page</h3>' + table(headers, base)
            + f'<h3>{layer.title()} · best fixed arms per model</h3>'
            + (table(headers, best) if best else '<p>No pair yet with full target support.</p>'))


def report(data):
    pages, arms = data['inventory'], data['arms']
    n = len(pages)
    models = {r['model'] for r in data['metrics']}
    capacity = len(arms)*len(models)
    done = sum(p['complete'] for p in pages.values())
    defaults = sum(p['default_available'] for p in pages.values())
    refs = ', '.join(data['references'])
    counts = ' · '.join(f'{k}: {v}' for k, v in data['eligible'].items())
    aux = ('line', 'advertisement', 'headline')
    main = ('text', 'picture')
    parts = [f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Phase H · Development metrics</title>
<style>{STYLE}</style></head><body><main>
<h1>Phase H · Development metrics</h1>
<b>{n}/40 pages</b> · {done:,}/{n*capacity:,} complete model–page–arm cells · {defaults}/{n} Eynollah defaults
<nav><a href="#coverage">Coverage</a><a href="#leak">Leakage</a><a href="#default">Recovery</a>
<a href="#speed">Timing</a><a href="#pairs">Pairs</a><a href="#pages">Page inventory</a>
<a href="metrics.tsv">Metrics TSV</a><a href="pages.tsv">Pages TSV</a><a href="complement.tsv">Pairs TSV</a>
<a href="metrics.json">JSON</a></nav>''']
    if data['partial']:
        parts.append('<p class="note"><b>Partial snapshot. Best arms are provisional.</b> '
                     f"{len(data['unlabelled'])} nonblank pages without content patches. "
                     'Missing, malformed or unfinished cells are excluded, not scored as zero. '
                     'Different page sets are not head-to-head results. Rerun as files arrive.</p>')
    parts.append(f'''<p><b>Reference support</b> · {counts} pages. Sources: {refs}. Blank is the development manifest category,
not an inference from absent annotations. Only marked patches are scored; these are area proxies, not recall, precision or OCR accuracy.</p>
<p>Each page uses a {data['long_edge']} px long edge with preserved aspect ratio. Coordinates round to this grid;
boxes exclude right and bottom edges. Polygons with ≥3 points are filled within the window; otherwise the box is used.
Overlapping detections across all windows count once. Overlapping reference patches within a class count once for area,
individually for hits (identical patches deduplicated). No weighting by confidence.</p>
<p><b>Reading the heatmaps:</b> top = mean of page fractions (one vote per labelled page); middle =
pooled covered / reference raster pixels; bottom = complete eligible pages / all eligible pages in this selection.
Darker green means more coverage, darker orange more leakage. Gray — means no denominator; 0% is a measured zero.
Hover over an area cell for exact pixel counts. TSV and JSON rates are fractions. Page rows include excluded cells and their status.</p>
<h2 id="coverage">Coverage and ≥80% patch hits</h2>
<p>A hit requires at least 80% of a single patch covered by the union. Hit cells show pooled hit rate, hits / patches,
then pages. Page-mean hit rates are also in metrics.tsv. General text excludes historic; picture excludes Eynollah.
Table and other kinds are not folded into either class.</p>''')
    for layers, title in [(('text',), 'Text'), (('picture',), 'Picture'), (aux, 'Auxiliary layers on text patches')]:
        parts.append(f'<h3>{title} · area</h3>')
        if layers == aux:
            parts.append('<p>Eynollah line boxes and historic advertisements and headlines are separate proxies. '
                         'No ad- or headline-specific ground truth; these are not general text detectors.</p>')
        parts.extend([heat(data, layers, 'target'), f'<h3>{title} · hits</h3>', heat(data, layers, 'hits')])
    parts.append('''<h2 id="leak">Leakage and blank-page false positives</h2>
<p>Fraction of the indicated reference area covered, not a fraction of detections. Opposite = picture patches for text and
auxiliaries, text patches for pictures. Blank uses the full page. Pattern coverage can reflect artwork labels, not necessarily error.</p>''')
    for mode, label in [('opposite', 'Opposite class'), ('pattern', 'Pattern'), ('paper', 'Paper'), ('blank', 'Blank page')]:
        parts.append(f'<h3>{label}</h3>')
        if mode != 'opposite' and not data['eligible'][mode]:
            parts.append('<p>No eligible pages.</p>')
        else:
            parts.append(heat(data, main + aux, mode))
    parts.extend(['''<h2 id="default">Recovered vs lost · Eynollah default</h2>
<p>H3b only for bazar-1888-066 and bazar-1888-221; H1a elsewhere. Text and historic auxiliaries compare with default text regions;
lines compare with default lines. Eynollah has no picture output. Only common complete pages with text references contribute.
Top = mean +candidate-only / −default-only shares of the text reference area. Middle = patches crossing 80% in each direction.
Bottom = paired / eligible pages. Color shows net area change, green for gain and orange for loss.</p>''',
                  heat(data, ('text',) + aux, 'change'),
                  '''<h2 id="speed">Timing · seconds</h2>
<p>Top = mean seconds per complete page; middle = sum of recorded window seconds; bottom = timed / selected pages (including
unlabelled and blank). Blue intensity tracks mean time. Workers were measured concurrently under varying load. Not isolated latency
or total sweep wall time. Excludes loading, enhancement and cropping. Reused windows count once in each arm; never sum across arms
or output layers. Median times and window counts are in metrics.tsv.</p>''', heat(data, main, '', speed=True),
                  '''<h2 id="pairs">Pairwise complementarity</h2>
<p>All cross-model arm combinations are in complement.tsv. Here: H1a and each model’s single highest page-mean coverage arm
among arms complete on <b>all</b> eligible target pages (ties in plan order). No per-page winners. Selection and evaluation
use the same development patches, not an independent estimate. A best pair is omitted if either model has no qualifying arm.</p>
<p>All values use the intersection of complete pages, with denominators per class. Coverage shows page mean above pooled coverage;
gain is union minus the better aggregate single on those same pages. Union hits combine pixels before thresholding.
Leakage shows union page mean and page counts. Time adds both models’ window seconds per common complete page.</p>''',
                  pair_table(data, 'text'), pair_table(data, 'picture'),
                  '<h2 id="pages">Page inventory</h2><p>Counts are reference patches, not detections. See pages.tsv for each layer, arm and exclusion.</p>'])
    rows = []
    for page, p in pages.items():
        status = p['default_arm'] if p['default_available'] else p['default_arm'] + ' missing'
        counts = ''.join(f'<td>{len(v)}</td>' for v in p['boxes'].values())
        rows.append(f"<th>{escape(page)}</th><td>{escape(p['category'])}</td>{counts}<td>{p['complete']}/{capacity}</td><td>{status}</td>")
    parts.append(table(['Page', 'Category', 'Text', 'Picture', 'Pattern', 'Paper', 'Complete cells', 'Default'], rows))
    return '\n'.join(parts) + '</main></body></html>\n'
