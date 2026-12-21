"""Generate the README's December 21 comparison from the published bridge counters."""
import json
from report import HERE, stats, prefill

runs = {d['label']: d for d in map(json.loads, (HERE / 'runs.jsonl').read_text().splitlines())}
cases = [
    ('solo', 'Solo Python', 'tokens/s', 75),
    ('pair', 'Two reasoning clients', 'tokens/s each', 40),
    ('triple', 'Three reasoning clients', 'tokens/s each', 40),
    ('cold', 'Single prompt read', 'tokens/s', 1000),
]


def measure(key, arm):
    group = [runs[f'{arm}{rep}-{key}'] for rep in (1, 2)]
    if key == 'cold':
        return prefill(group)['read_tps']
    return stats(group)['tps_per_user']


def svg(dark):
    ink, subtle, old, new, line = (('#edf2f7', '#a8bbce', '#75879d', '#36ceb5', '#364555')
                                  if dark else ('#142b3e', '#495f70', '#9cabb8', '#007864', '#dee6ed'))
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="780" height="366" viewBox="0 0 780 366" role="img">',
           '<title>Production A/B on two V100s, 21 Dec 2026</title>',
           '<desc>Bars show speed as a fraction of each row’s lower target. Two repeats per setting.</desc>',
           '<g font-family="system-ui, sans-serif">']

    def label(x, y, value, size=14, color=ink, weight=450, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{value}</text>')

    def bar(x, y, width, color):
        out.append(f'<rect x="{x}" y="{y}" rx="3" width="{width:.2f}" height="11" fill="{color}"/>')

    label(10, 26, 'Decode and prefill on two V100s', 21, ink, 680)
    label(766, 25, '21 Dec 2026', 14, subtle, 500, 'end')
    bar(10, 44, 17, old)
    label(34, 55, 'Both off', 14, subtle)
    bar(123, 44, 17, new)
    label(147, 55, 'Both on', 14, subtle)
    label(766, 55, 'Lower target', 14, subtle, 500, 'end')
    scale = 323 / max(1, max(measure(k, a) / target for k, _, _, target in cases for a in ('a', 'b')))
    for i, (key, name, unit, target) in enumerate(cases):
        top = 72 + 63 * i
        out.append(f'<path d="M10 {top}H767" stroke="{line}"/>')
        label(10, top+28, name, 15, ink, 620)
        label(10, top+46, unit, 13, subtle)
        for t, (arm, color) in enumerate((('a', old), ('b', new))):
            value = measure(key, arm)
            bar(233, top+15+20*t, value * scale / target, color)
            label(647, top+26+20*t, f'{value:.1f}', 15, new if t else subtle, 640, 'end')
        label(766, top+37, f'{target:,}', 16, ink, 600, 'end')
        out.append(f'<path d="M{233+scale:.2f} {top+10}v42" stroke="{subtle}" stroke-dasharray="3 3"/>')
    label(10, 348, 'Two runs per setting. Each row is scaled to its own target. Per-user rates cover shared rounds.', 13, subtle)
    out.extend(['</g>', '</svg>'])
    return '\n'.join(out) + '\n'


for mode in ('light', 'dark'):
    (HERE / f'speed-{mode}.svg').write_text(svg(mode == 'dark'))
