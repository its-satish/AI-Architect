"""Shape gallery figure: every shape in the library, flat and 3D."""
from __future__ import annotations

from .ir import Figure, Node
from .render import figure_svg, measure_node, place_node
from .shapes import CATEGORY_INDEX, SHAPES
from .styles import Settings


def gallery_figure(s: Settings, d3: bool, cols: int = 8, width: float = 7.16 * 72) -> Figure:
    nodes = []
    for sid, sd in SHAPES.items():
        n = Node(id=f"{sid}", shape=sid, title=sid if sd.label != "none" else "", kind="op" if sd.group == "op" else "component",
                 cat=sd.cat, color=CATEGORY_INDEX.get(sd.cat, 1), d3=d3,
                 params={"dims": [56, 56, 128]} if sid in ("conv", "pool", "upsample", "deconv", "tensor") else {},
                 caption=[sid] if sd.label == "none" else [])
        measure_node(n, s)
        nodes.append(n)
    cell_w = (width - 16) / cols
    x0, y, row_h, col = 8.0, 8.0, 0.0, 0
    for n in nodes:
        if col == cols:
            col, y, row_h = 0, y + row_h + 10, 0
        place_node(n, x0 + col * cell_w + (cell_w - n.w) / 2, y + 6)
        row_h = max(row_h, n.h + 6)
        col += 1
    return Figure(id="gallery", title="Shape gallery", kind="gallery", width=width, height=y + row_h + 10, nodes=nodes)


def gallery_svg(s: Settings | None = None, d3: bool = True) -> str:
    s = s or Settings()
    return figure_svg(gallery_figure(s, d3), s)
