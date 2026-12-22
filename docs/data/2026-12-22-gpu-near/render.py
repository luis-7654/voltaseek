"""Draws placement-{light,dark}.png: where each GPU's command memory lies. Requires rsvg-convert."""
import pathlib
import subprocess

HERE = pathlib.Path(__file__).parent


def svg(dark):
    ink, muted, box, surface, far, near = (("#f0f6fc", "#9198a1", "#3d444d", "#0d1117", "#f0883e", "#3fb950") if dark else
                                           ("#1f2328", "#59636e", "#d1d9e0", "#ffffff", "#bc4c00", "#1a7f37"))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="720" height="330" font-family="Liberation Sans">'
           f'<rect width="720" height="330" fill="{surface}"/>']

    def text(x, y, s, size=17, color=ink, bold=False, mid=False):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}"{" font-weight=" + chr(34) + "bold" + chr(34) if bold else ""}'
                   f'{" text-anchor=" + chr(34) + "middle" + chr(34) if mid else ""}>{s}</text>')

    def rect(x, y, w, h, stroke, width=1.5):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="none" stroke="{stroke}" stroke-width="{width}"/>')

    text(22, 33, "Where a GPU fetches its commands", 24, bold=True)
    for x0, title, spread in ((22, "Before · both on one node", False), (374, "After · each on its own node", True)):
        text(x0, 70, title, 18, bold=True)
        for n in (0, 1):
            x = x0 + n * 166
            rect(x, 86, 158, 216, box)
            text(x + 79, 110, f"CPU {n + 1} · node {n}", 15, muted, mid=True)
            rect(x + 14, 244, 130, 42, ink)
            text(x + 79, 270, f"GPU {n}", 17, bold=True, mid=True)
        for g in (0, 1):
            n = g if spread else 1
            y = 126 if spread or g == 0 else 176
            x = x0 + n * 166 + 14
            color = near if n == g else far
            rect(x, y, 130, 38, color, 2)
            text(x + 65, y + 25, f"commands {g}", 15, mid=True)
            gx = x0 + g * 166 + 79
            end = (x + 65, y + 38) if n == g else (x, y + 19)
            out.append(f'<path d="M{gx} 244 L{end[0]} {end[1]}" stroke="{color}" stroke-width="3" fill="none"/>')
    out.append("</svg>")
    return "\n".join(out)


for name, dark in (("light", False), ("dark", True)):
    subprocess.run(["rsvg-convert", "-z", "2", "-o", str(HERE / f"placement-{name}.png")], input=svg(dark).encode(), check=True)
