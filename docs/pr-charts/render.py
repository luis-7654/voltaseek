"""Render paired before/after charts for GitHub PRs. Requires rsvg-convert."""
import json
import math
from pathlib import Path
import subprocess
import sys
from xml.sax.saxutils import escape


def render(spec, dark):
    ink, muted, border, surface, before, after, down, up = (
        ('#f0f6fc', '#b0bfd0', '#303b4b', '#0d1117', '#729eff', '#41d4bd', '#65dec2', '#ffbc74')
        if dark else
        ('#14213a', '#4b5c72', '#dce4ed', '#ffffff', '#3567d6', '#008773', '#006c5f', '#934306')
    )
    rows = spec['rows']
    height = 120 + 79 * len(rows)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="720" height="{height}">',
           '<g font-family="Liberation Sans, sans-serif">']

    def rect(x, y, w, h, color, radius=0):
        out.append(f'<rect x="{x}" y="{y}" width="{w:g}" height="{h}" rx="{radius}" fill="{color}"/>')

    def label(x, y, value, size, color, bold=False, right=False):
        anchor = 'end' if right else 'start'
        weight = 'bold' if bold else 'normal'
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" '
                   f'font-weight="{weight}">{escape(value)}</text>')

    rect(0, 0, 720, height, surface, 12)
    label(22, 33, spec['title'], 24, ink, True)
    label(698, 32, spec['kind'].upper(), 15, muted, True, True)
    label(22, 59, spec['subtitle'], 17, muted)
    for x, color, name, key in [(22, before, 'Before', 'before'), (365, after, 'After', 'after')]:
        rect(x, 80, 16, 10, color, 3)
        label(x + 24, 91, f"{name} · {spec[key]}", 17, ink, True)

    digits, unit = spec['decimals'], spec['unit']
    limit = max(max(a, b) for _, a, b in rows)
    for i, (name, a, b) in enumerate(rows):
        if not (math.isfinite(a) and math.isfinite(b) and a >= 0 and b >= 0):
            raise ValueError(f'Expected finite nonnegative values for {name}')
        top = 108 + i * 79
        change = (b / a - 1) * 100 if a else None
        delta = '—' if change is None else f'{change:+.1f}%'.replace('-', '−')
        color = muted if not change else (down if (change < 0) == spec['lower_is_better'] else up)
        rect(22, top, 676, 1, border)
        label(22, top + 26, name, 19, ink, True)
        label(571, top + 26, f'{a:,.{digits}f}{unit}  →  {b:,.{digits}f}{unit}', 18, ink, right=True)
        label(698, top + 26, delta, 19, color, True, True)
        for y, value, fill in [(top + 38, a, before), (top + 54, b, after)]:
            if value:
                rect(22, y, 676 * value / limit, 10, fill, 3)
    return ''.join(out + ['</g></svg>'])


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        path = Path(arg)
        data = json.loads(path.read_text(encoding='utf-8'))
        for theme in ('light', 'dark'):
            svg = render(data, theme == 'dark')
            image = subprocess.run(['rsvg-convert', '--zoom', '2'], input=svg.encode(), stdout=subprocess.PIPE,
                                   check=True).stdout
            path.with_name(f'{path.stem}-{theme}.png').write_bytes(image)
