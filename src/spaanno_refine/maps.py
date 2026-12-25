"""A dependency-free, portable side-by-side view. Only predicted sites are coloured."""
from __future__ import annotations

from html import escape
import numpy as np


def _colour(v):
    stops = [(231,241,247), (83,181,193), (28,102,150), (45,33,93)]
    v = max(0., min(1., float(v))) * 3
    i = min(2, int(v))
    return "#%02x%02x%02x" % tuple(round(a + (v-i)*(b-a)) for a,b in zip(stops[i], stops[i+1]))


def compare_svg(coords, genes, prediction, updated):
    """Save the first section and gene with a held site; use a common scale."""
    first = int(np.flatnonzero(np.isfinite(updated).any(axis=1))[0])
    k = int(np.flatnonzero(np.isfinite(updated[first]))[0])
    sec = coords.section.iloc[first]
    sel = coords.section.values == sec
    x, y = coords.x.values[sel], coords.y.values[sel]
    p, a = prediction[sel, k], updated[sel, k]
    ix = np.isfinite(a)
    vmax = float(max(np.max(a[ix]), np.max(p[ix])))
    scale = 330 / max(np.ptp(x), np.ptp(y), 1.e-12)
    radius = float(np.clip(86 / np.sqrt(len(x)), 1, 5.8))
    X, Y = (x - (x.min()+x.max())*.5)*scale, (y - (y.min()+y.max())*.5)*scale
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 530" width="880" height="530">',
           '<rect width="880" height="530" fill="white"/><g font-family="Arial,sans-serif" fill="#1a2d47">',
           f'<text x="30" y="34" font-size="20">{escape(str(genes[k]))} · section {escape(str(sec))}</text>',
           '<text x="30" y="57" font-size="13">Colour shows prediction sites only. Grey dots show measured sites. Buffers are omitted.</text>']
    for x0, arr, name in ((222, p, "Original projection"), (658, a, "Corrected projection")):
        out.append(f'<text text-anchor="middle" x="{x0}" y="92" font-size="17">{name}</text>')
        for u, v, key, show, role in zip(X, Y, arr, ix, coords.role.values[sel]):
            if role == "buffer":
                continue
            fill = _colour(key / (vmax or 1.)) if show else "#d5dae1"
            out.append(f'<circle cx="{u+x0:.2f}" cy="{v+280:.2f}" r="{radius*(1 if show else .62):.2f}" fill="{fill}"/>')
    for i in range(128):
        out.append(f'<rect x="{248+i*3}" y="472" width="3.1" height="11" fill="{_colour(i/127 if vmax else 0)}"/>')
    out.extend(['<text x="248" y="501" font-size="13">0</text>',
                f'<text x="632" text-anchor="end" y="501" font-size="13">{vmax:.5g}</text>',
                '<text x="440" y="501" text-anchor="middle" font-size="13">Expression on the input scale</text></g></svg>'])
    return "\n".join(out)

