# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
"""Draw the skymamba logo: a snake as a radio ray between a curved Earth and ionosphere.

Run from the repository root: ``python scripts/make_logo.py``. Writes ``logo.svg`` and
``logo-wordmark.svg`` to ``docs/_static``. Needs matplotlib, to turn the name into outlines.
"""

import math

C = (128, 400)
RE = 190
RI = 322  # shared centre: Earth top y=200, ionosphere y~72


def P(a, r):
    t = math.radians(a)
    return C[0] + r * math.sin(t), C[1] - r * math.cos(t)


# spine: parabola-like hop, polar about the Earth's centre, with a snake wiggle normal to it
N = 240
A = 26
LO, HI = RE + 12, RI - 4


def spine(u):
    a = -A + (2 * A - 11) * u
    return P(a, (LO + HI) / 2 - (HI - LO) / 2 * math.cos(math.pi * 2.78 * u))


pts = [spine(i / N) for i in range(N + 1)]


def width(u):
    return 1.5 + 8.0 * min(1, u / 0.28) ** 0.8 * (1 - 0.2 * max(0, (u - 0.8) / 0.2))


L, R = [], []
for i, (x, y) in enumerate(pts):
    a = pts[max(i - 1, 0)]
    b = pts[min(i + 1, N)]
    tx, ty = b[0] - a[0], b[1] - a[1]
    n = math.hypot(tx, ty)
    w = width(i / N)
    L.append((x - ty / n * w, y + tx / n * w))
    R.append((x + ty / n * w, y - tx / n * w))
body = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in L + R[::-1]) + "Z"
bands = ""
for k in range(0, 15):
    i = int(N * (0.09 + k * 0.058))
    if i < N * 0.93:
        bands += f'<path d="M{L[i][0]:.1f} {L[i][1]:.1f} L{R[i][0]:.1f} {R[i][1]:.1f}"/>'
hx, hy = pts[-1]
q = pts[-6]
ang = math.degrees(math.atan2(hy - q[1], hx - q[0]))


def disc(r):
    return f'<circle cx="{C[0]}" cy="{C[1]}" r="{r}"'


svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256" role="img">
  <!-- SPDX-License-Identifier: LGPL-3.0-or-later -->
  <title>A snake as a radio ray, bending between the ionosphere and the Earth</title>
  <defs><clipPath id="card"><rect width="256" height="256" rx="30"/></clipPath></defs>
  <g clip-path="url(#card)">
    <rect width="256" height="256" fill="#0B1B2E"/>
    <g fill="none" stroke="#33BBEE">
      {disc(RI + 20)} stroke-width="16" opacity="0.16"/>
      {disc(RI + 4)} stroke-width="18" opacity="0.38"/>
      {disc(RI - 12)} stroke-width="14" opacity="0.18"/>
    </g>
    {disc(RE)} fill="#1672A8"/>
    {disc(RE - 2)} fill="none" stroke="#44BB99" stroke-width="5"/>
    <path d="{body}" fill="#FFD23F"/>
    <g stroke="#EE7733" stroke-width="5" stroke-linecap="butt">{bands}</g>
    <g transform="translate({hx:.1f} {hy:.1f}) rotate({ang:.0f}) scale(1.15)">
      <path d="M12 0 L23 0 M23 0 L29 -4 M23 0 L29 4" stroke="#EE3377" stroke-width="2.6" fill="none" stroke-linecap="round"/>
      <path d="M-10 -8 C-2 -15 10 -11 15 -4 Q17 0 15 4 C10 11 -2 15 -10 8 Z" fill="#FFD23F"/>
      <circle cx="4" cy="-6" r="3" fill="#0B1B2E"/><circle cx="4" cy="6" r="3" fill="#0B1B2E"/>
    </g>
  </g>
</svg>
'''
open("docs/_static/logo.svg", "w").write(svg)

# wordmark: the icon, then the name as outlines, so no font is needed to show it
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402


def outline(text, x, y, size):
    path = TextPath((0, 0), text, size=size, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    names = {1: "M", 2: "L", 3: "Q", 4: "C"}
    d = "".join(
        "Z" if code == 79 else names[code] + " ".join(f"{x + v[k]:.1f} {y - v[k + 1]:.1f}" for k in range(0, len(v), 2))
        for v, code in path.iter_segments()
    )
    return d, x + path.get_extents().x1


sky, x1 = outline("sky", 286, 158, 96)
mamba, x2 = outline("mamba", x1 + 5, 158, 96)
w = round(x2 + 30)
inner = svg[svg.index("  <defs>") : svg.rindex("</svg>")]
open("docs/_static/logo-wordmark.svg", "w").write(
    f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="256" viewBox="0 0 {w} 256" role="img">
  <!-- SPDX-License-Identifier: LGPL-3.0-or-later -->
  <title>skymamba</title>
  <rect width="{w}" height="256" rx="30" fill="#0B1B2E"/>
{inner}  <linearGradient id="fade"><stop offset="0" stop-color="#0B1B2E" stop-opacity="0"/><stop offset="1" stop-color="#0B1B2E"/></linearGradient>
  <rect x="212" y="0" width="45" height="256" fill="url(#fade)"/>
  <path d="{sky}" fill="#33BBEE"/>
  <path d="{mamba}" fill="#FFD23F"/>
</svg>
'''
)
