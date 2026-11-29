"""Diagram IR: the single source of truth for rendering, validation, export and
(v2) drag-editing. All coordinates are in points (1/72 in) at final print size."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Node(BaseModel):
    id: str
    shape: str
    title: str = ""
    sub: str = ""                       # params line (small text)
    caption: list[str] = Field(default_factory=list)  # lines under the node (dims etc.)
    kind: str = "component"             # component | op | port | input | output | module
    cat: str = "block"
    color: int = 0
    d3: bool = False
    params: dict = Field(default_factory=dict)
    highlight: bool = False
    repeat: int = 1
    tag: str = ""                       # module number badge (M1, M2, ...) in module-by-module mode
    group: str | None = None
    source_ids: list[str] = Field(default_factory=list)
    pinned: bool = False                # v2: user moved it
    # geometry (absolute, pt)
    x: float = 0
    y: float = 0
    w: float = 0
    h: float = 0
    gx: float = 0                       # graphic box
    gy: float = 0
    gw: float = 0
    gh: float = 0
    dx: float = 0                       # 3D extrusion
    dy: float = 0
    title_lines: list[str] = Field(default_factory=list)

    def port(self, side: str) -> tuple[float, float]:
        fy = self.gy + self.dy
        fh = self.gh - self.dy
        mid = fy + fh / 2
        if side == "left":
            return self.gx, mid
        if side == "right":
            return self.gx + self.gw, mid
        if side == "top":
            return self.gx + (self.gw - self.dx) / 2 + self.dx, self.gy
        return self.x + self.w / 2, self.y + self.h  # bottom (below caption)

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.gy + self.dy + (self.gh - self.dy) / 2


class Group(BaseModel):
    id: str
    title: str
    children: list[str] = Field(default_factory=list)
    repeat: int = 1
    highlight: bool = False
    color: int = 0
    tag: str = ""                       # module number badge (M1, M2, ...) at the right of the title row
    source_ids: list[str] = Field(default_factory=list)
    x: float = 0
    y: float = 0
    w: float = 0
    h: float = 0
    title_h: float = 0
    title_lines: list[str] = Field(default_factory=list)   # wrapped title (narrow frames)
    notes: list[str] = Field(default_factory=list)         # `note:` lines of the module (captions, settings)
    note_lines: list[str] = Field(default_factory=list)    # notes wrapped to the frame width (layout)
    note_h: float = 0
    fill: str = ""                      # canvas edit: frame colour

    def title_w(self, size: float) -> float:
        from .text import text_width
        return max([text_width(t, size) for t in (self.title_lines or [self.title])] + [0.0])


class EdgeIR(BaseModel):
    id: str
    src: str
    dst: str
    style: str = "solid"
    label: str = ""
    source_ids: list[str] = Field(default_factory=list)
    points: list[tuple[float, float]] = Field(default_factory=list)
    label_at: tuple[float, float] | None = None
    label_anchor: str = "middle"


class LegendItem(BaseModel):
    kind: str            # op | edge | abbr | note
    key: str             # shape id or edge style
    text: str


class Figure(BaseModel):
    id: str
    title: str
    kind: str                         # overview | module | allinone
    width: float = 252.0              # pt
    height: float = 100.0
    nodes: list[Node] = Field(default_factory=list)
    groups: list[Group] = Field(default_factory=list)
    edges: list[EdgeIR] = Field(default_factory=list)
    legend: list[LegendItem] = Field(default_factory=list)
    legend_box: tuple[float, float, float, float] | None = None
    warnings: list[str] = Field(default_factory=list)
    preset: str = "ieee-1col"

    def node(self, nid: str) -> Node:
        for n in self.nodes:
            if n.id == nid:
                return n
        raise KeyError(nid)


class DiagramIR(BaseModel):
    title: str
    prompt: str
    settings: dict
    figures: list[Figure]
    issues: list[dict] = Field(default_factory=list)
    creator: dict = Field(default_factory=dict)   # M2: model, decision log, call stats
    edits: dict = Field(default_factory=dict)     # v2 canvas edits (moves, arrows, colours), see edits.py
