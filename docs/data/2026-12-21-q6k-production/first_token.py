"""Regenerate the latency chart in both themes from the bridge measurements with Python 3."""
import json
from html import escape
from math import floor

from report import HERE, prefill


def latency_rows():
    runs = {run['label']: run for run in map(json.loads, (HERE / 'runs.jsonl').read_text().splitlines())}
    for key, name in [('cold', 'New prompt'), ('follow', 'Follow-up'), ('many', '3 users at once')]:
        measurements = []
        sizes = set()
        for arm in ('a', 'b'):
            group = [runs[f'{arm}{rep}-{key}'] for rep in (1, 2)]
            sizes.update((req['read'], req['reused']) for run in group for req in run['requests'])
            measurements.append(prefill(group)['ttft_ms'])
        (read, reused), = sizes
        context = f'{read:,} new'
        if reused:
            context += f' · {reused:,} reused'
        elif key == 'many':
            context += ' tokens each'
        else:
            context += ' tokens'
        yield name, context, *measurements


def svg(rows, dark):
    ink, muted, line, off, on = (
        ('#f0f3f6', '#a8b6c6', '#30363d', '#808e9e', '#79a0ff') if dark else
        ('#172033', '#53657b', '#dce3eb', '#98a9bd', '#2f65ec')
    )
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="215" viewBox="0 0 720 215" role="img">',
           '<title>Median time to first token, including queueing</title>',
           '<desc>Two runs per setting. Shorter bars indicate less waiting.</desc>',
           '<g font-family="system-ui, -apple-system, Segoe UI, sans-serif">']

    def label(x, y, value, color=ink, size=15, weight=400, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{escape(value)}</text>')

    def bar(x, y, width, color):
        out.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="10" rx="3" fill="{color}"/>')

    label(0, 20, 'Median time to first token (ms)', ink, 16, 600)
    label(524, 20, 'Lower is better', muted, 14, 400, 'end')
    for x, title, color in [(546, 'Both off', off), (639, 'Both on', on)]:
        bar(x, 10, 11, color)
        label(x+17, 20, title, ink, 14, 600)

    scale = 310 / max(max(a, b) for _, _, a, b in rows)
    for i, (name, context, a, b) in enumerate(rows):
        top = 33 + 61*i
        out.append(f'<path d="M0 {top}H718" stroke="{line}"/>')
        label(0, top+25, name, ink, 15, 600)
        label(0, top+45, context, muted, 14)
        bar(214, top+18, a*scale, off)
        bar(214, top+33, b*scale, on)
        label(621, top+36, f'{floor(a+0.5):,}', muted, 17, 500, 'end')
        label(710, top+36, f'{floor(b+0.5):,}', ink, 17, 650, 'end')
    out.extend(['</g>', '</svg>'])
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    rows = list(latency_rows())
    for theme in ('light', 'dark'):
        (HERE / f'first-token-{theme}.svg').write_text(svg(rows, theme == 'dark'))
