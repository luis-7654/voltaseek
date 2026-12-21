"""Before/after schematic of one half of a decode layer for decode flow. Requires rsvg-convert.

python3 docs/pr-charts/decode_flow.py writes decode-flow-light.png and decode-flow-dark.png beside this file.
Block widths show the order of work, not measured times.
"""
from pathlib import Path
import subprocess
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent

# (start, end, kind, label) on a time axis of 0..15 units
BEFORE = {
    'CPU lane': [(1, 5, 'before', 'expert A'), (5, 9, 'before', 'expert B'), (9, 13, 'before', 'expert C')],
    'GPU 0': [(0, 8, 'gpu', 'the other half: attention, experts'), (8, 13, 'wait', 'waits for the CPU lane'),
              (13, 14.4, 'sum', 'sum')],
    'GPU 1': [(0, 8, 'gpu', 'the other half: attention, experts'), (8, 13, 'wait', 'waits at the all-reduce'),
              (13, 14.4, 'sum', 'sum')],
}
AFTER = {
    'CPU lane': [(1, 5, 'after', 'expert A'), (5, 9, 'after', 'expert B')],
    'GPU 0': [(0, 8, 'gpu', 'the other half: attention, experts'), (8, 10, 'wait', ''), (10, 11.4, 'sum', 'sum')],
    'GPU 1': [(0, 8, 'gpu', 'the other half: attention, experts'), (8, 10, 'wait', ''), (10, 11.4, 'sum', 'sum')],
    'GPU 1, side stream': [(1, 9, 'after', 'expert C from RAM over PCIe'), (9, 10, 'after', '')],
}


def render(dark):
    ink, muted, grid, surface, before, after, gpu, wait = (
        ('#f0f6fc', '#b0bfd0', '#303b4b', '#0d1117', '#729eff', '#41d4bd', '#3d4b60', '#1c2430')
        if dark else
        ('#14213a', '#4b5c72', '#dce4ed', '#ffffff', '#3567d6', '#008773', '#c9d3e0', '#eef2f7')
    )
    left, right, unit = 170, 700, (700 - 170) / 15
    row_h, bar = 34, 22
    out = []

    def text(x, y, value, size, color, bold=False, anchor='start'):
        out.append(f'<text x="{x:g}" y="{y:g}" fill="{color}" font-size="{size}" text-anchor="{anchor}" '
                   f'font-weight="{"bold" if bold else "normal"}">{escape(value)}</text>')

    def panel(y, title, sub, rows):
        text(22, y, title, 18, ink, True)
        text(22, y + 21, sub, 14, muted)
        top = y + 34
        for i, (name, blocks) in enumerate(rows.items()):
            cy = top + i * row_h
            text(22, cy + 16, name, 13, muted)
            out.append(f'<line x1="{left}" x2="{right}" y1="{cy + bar + 5}" y2="{cy + bar + 5}" stroke="{grid}"/>')
            for a, b, kind, name2 in blocks:
                fill = {'before': before, 'after': after, 'gpu': gpu, 'wait': wait, 'sum': ink}[kind]
                x, w = left + a * unit, (b - a) * unit - 2
                out.append(f'<rect x="{x:g}" y="{cy}" width="{w:g}" height="{bar}" rx="3" fill="{fill}"/>')
                color = surface if kind in ('before', 'after', 'sum') else ink
                if name2 and len(name2) * 6.6 < w:
                    text(x + w / 2, cy + 15, name2, 12, color, anchor='middle')
        end = max(b for blocks in rows.values() for _, b, _, _ in blocks)
        x = left + end * unit
        out.append(f'<line x1="{x:g}" x2="{x:g}" y1="{top - 4}" y2="{top + len(rows) * row_h - 6}" stroke="{ink}" stroke-width="2"/>')
        return top + len(rows) * row_h

    text(22, 34, 'One half of a decode layer', 24, ink, True)
    text(698, 33, 'SCHEMATIC', 14, muted, True, 'end')
    text(22, 58, "From one half's routing to its sum. Block widths are not measured.", 15, muted)
    y = panel(92, 'Before', 'The CPU lane computes every expert outside VRAM. Both GPUs wait for its last one.', BEFORE)
    y = panel(y + 30, 'After · MAYA_DS4_DECODE_FLOW', 'GPU 1 reads one expert straight from RAM and adds it before the all-reduce.', AFTER)
    height = int(y + 18)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="720" height="{height}">'
           f'<rect width="720" height="{height}" rx="12" fill="{surface}"/>'
           f'<g font-family="Liberation Sans, sans-serif">{"".join(out)}</g></svg>')
    name = HERE / f'decode-flow-{"dark" if dark else "light"}'
    path = name.with_suffix('.svg')
    path.write_text(svg)
    subprocess.run(['rsvg-convert', '-z', '2', '-o', str(name.with_suffix('.png')), str(path)], check=True)
    path.unlink()


if __name__ == '__main__':
    render(False)
    render(True)
