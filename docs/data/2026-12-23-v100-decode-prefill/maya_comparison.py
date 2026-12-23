"""Rebuild the Dec 23 README Maya vs. Voltaseek charts with python3 -B maya_comparison.py."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def comparison(dark, decode, cold):
    ink, muted, grid, maya, accent, blue = (
        ('#f0f4fa', '#adbacb', '#303b4b', '#8799b0', '#6b95ff', '#85aaff') if dark else
        ('#101828', '#526278', '#e1e7ef', '#96a6ba', '#2f6bff', '#2057d4')
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="680" height="304" viewBox="0 0 680 304" role="img">',
        '<title>Maya 1.2.17 and Voltaseek on two Tesla V100s, December 2026</title>',
        f'<desc>Single-user decode (code), 20.4–22.7 and {decode:.1f} tokens/s. '
        f'Cold prefill, 171 and {cold:,.0f} tokens/s. Each panel starts at zero.</desc>',
        '<g font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
    ]

    def text(x, y, label, size, color, weight=400, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
                   f'font-size="{size}" font-weight="{weight}">{label}</text>')

    def bar(y, value, scale, color):
        out.append(f'<rect x="116" y="{y}" width="{value * scale:.2f}" height="18" rx="4" fill="{color}"/>')

    # The Dec 15 window in docs/HISTORY.md reported a range for solo decode.
    for top, title, step, low, high, rate, label in [
        (0, 'Single-user decode (code)', 25, 20.4, 22.7, decode, f'{decode:.1f}'),
        (160, 'Cold prefill', 500, 171, 171, cold, f'{cold:,.0f}'),
    ]:
        if max(rate, high) > step * 4:
            raise ValueError(f'Increase the axis limit for {title}')
        scale = 106 / step
        text(0, top + 23, title, 21, ink, 650)
        text(678, top + 23, 'tokens/s', 16, muted, anchor='end')
        for i in range(5):
            x = 116 + 106 * i
            out.append(f'<path d="M{x} {top+40}v72" stroke="{grid}"/>')
            text(x, top + 133, f'{i*step:,}', 15, muted, anchor='middle')
        text(0, top + 64, 'Maya', 18, muted, 500)
        text(0, top + 100, 'Voltaseek', 18, ink, 600)
        bar(top + 49, high, scale, maya)
        if low != high:
            x = 116 + low * scale
            out.append(f'<path d="M{x:.2f} {top+48}v20" stroke="{ink}" stroke-width="2"/>')
        bar(top + 85, rate, scale, accent)
        text(678, top + 65, f'{low}–{high}' if low != high else str(low), 19, muted, 500, 'end')
        text(678, top + 102, label, 23, blue, 700, 'end')
    out.extend(['</g>', '</svg>'])
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    c = json.loads((HERE / 'counters.json').read_text())
    code_reqs = [
        q
        for f in ('best-s1', 'best-s2')
        for r in c['w115'][f]
        if r['case'] == 'kurz2'
        for q, cid in zip(r['requests'], r['ids'])
        if 'code' in str(cid)
    ]
    decode = sum(q['gen'] for q in code_reqs) / (sum(q['ms'] for q in code_reqs) / 1000.0)
    pp_reqs = [q for r in c['w115']['pp-f16-2'] for q in r['requests']]
    cold = sum(q['prompt'] - q['reused'] for q in pp_reqs) / (sum(q['read_ms'] for q in pp_reqs) / 1000.0)
    print(f'Computed from counters.json: decode={decode:.2f} tok/s, cold_prefill={cold:.1f} tok/s')
    for theme in ('light', 'dark'):
        (HERE / f'maya-{theme}.svg').write_text(comparison(theme == 'dark', decode, cold))
