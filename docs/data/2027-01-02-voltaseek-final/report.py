"""Rebuild Voltaseek Final comparison PNGs and Maya vs. Voltaseek SVGs.

Usage: python3 -B report.py
Requires rsvg-convert (used by docs/pr-charts/render.py).
"""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RENDER = HERE.parents[1] / 'pr-charts' / 'render.py'

# Verified warm measurements from the Jan 2, 2027 final window (summary.csv & B0-speed lang):
# - Solo code decode (L4b warm): 102.7 tok/s (Maya 1.2.17 Dec 15 baseline: 20.4–22.7 tok/s)
# - Cold 13.3K prefill (B0 lang, 2 × 13,278 tok / 13.049 s): 2,035 tok/s (Maya 1.2.17 Dec 15 3.7K: 171 tok/s)
DECODE_FINAL = 102.7
PREFILL_FINAL = 2035.1


def maya_chart(dark: bool, decode: float, cold: float) -> str:
    ink, muted, grid, maya, accent, blue = (
        ('#f0f4fa', '#adbacb', '#303b4b', '#8799b0', '#6b95ff', '#85aaff') if dark else
        ('#101828', '#526278', '#e1e7ef', '#96a6ba', '#2f6bff', '#2057d4')
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="680" height="304" viewBox="0 0 680 304" role="img">',
        '<title>Maya 1.2.17 and Voltaseek Final on two Tesla V100s (Jan 2, 2027)</title>',
        f'<desc>Single-user decode (code), 20.4–22.7 and {decode:.1f} tokens/s. '
        f'Cold prefill, 171 and {cold:,.0f} tokens/s. Each panel starts at zero.</desc>',
        '<g font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
    ]

    def text(x, y, label, size, color, weight=400, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
                   f'font-size="{size}" font-weight="{weight}">{label}</text>')

    def bar(y, value, scale, color):
        out.append(f'<rect x="116" y="{y}" width="{value * scale:.2f}" height="18" rx="4" fill="{color}"/>')

    for top, title, step, low, high, rate, label in [
        (0, 'Single-user decode (code)', 30, 20.4, 22.7, decode, f'{decode:.1f}'),
        (160, 'Cold prefill', 600, 171, 171, cold, f'{cold:,.0f}'),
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
    subprocess.run([sys.executable, '-B', str(RENDER), str(HERE / 'comparison.json')], check=True)
    for theme in ('light', 'dark'):
        (HERE / f'maya-{theme}.svg').write_text(
            maya_chart(theme == 'dark', DECODE_FINAL, PREFILL_FINAL), encoding='utf-8'
        )
