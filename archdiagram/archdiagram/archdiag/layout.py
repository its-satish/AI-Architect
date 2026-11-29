"""Layered layout with row wrapping (for narrow IEEE columns) + hierarchy.

layered() places rectangular items in columns (layers) left-to-right and
wraps columns into rows when the available width is exceeded. Rows run
alternately left-to-right and right-to-left ("snake") so the arrow between
rows stays short, or always left-to-right ("z").
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .ir import Figure, Group, Node
from .render import GROUP_PAD, place_node
from .styles import Settings
from .text import text_width

GAP_X = 11.0
GAP_Y = 17.0
GAP_STACK = 13.0
GROUP_TOP = 12.0
NOTE_W = 200.0         # module notes wrap at this width at most (a narrow frame widens up to it)


@dataclass
class Item:
    id: str
    w: float
    h: float
    axis: float          # y offset of the main port line from the item top
    order: int = 0


@dataclass
class LEdge:
    src: str
    dst: str
    style: str = "solid"
    label_w: float = 0.0


@dataclass
class Placed:
    pos: dict = field(default_factory=dict)       # id -> (x, y) top-left
    width: float = 0
    height: float = 0
    rows: list = field(default_factory=list)      # list of lists of item ids
    row_dir: list = field(default_factory=list)   # +1 LR, -1 RL
    first_axis: float = 0
    warnings: list = field(default_factory=list)


def _layers(items: dict[str, Item], edges: list[LEdge]) -> dict[str, int]:
    ids = list(items)
    succ = {i: [] for i in ids}
    pred = {i: [] for i in ids}
    for e in edges:
        if e.style == "dotted" or e.src == e.dst:
            continue
        succ[e.src].append(e.dst)
        pred[e.dst].append(e.src)
    # break remaining cycles (DFS back edges)
    state: dict[str, int] = {}
    back = set()

    def dfs(u):
        state[u] = 1
        for v in succ[u]:
            if state.get(v) == 1:
                back.add((u, v))
            elif not state.get(v):
                dfs(v)
        state[u] = 2

    for i in sorted(ids, key=lambda k: items[k].order):
        if not state.get(i):
            dfs(i)
    for u, v in back:
        succ[u].remove(v)
        pred[v].remove(u)
    # dotted links (loss terms, optional paths) also order the layers unless they close a loop
    # (feedback): a loss module whose links are all dotted still reads left to right
    def reaches(a, b):
        seen, stack = {a}, [a]
        while stack:
            x = stack.pop()
            if x == b:
                return True
            for y in succ[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        return False
    for e in edges:
        if e.style == "dotted" and e.src != e.dst and e.dst not in succ[e.src] and not reaches(e.dst, e.src):
            succ[e.src].append(e.dst)
            pred[e.dst].append(e.src)
    # longest path (topological via Kahn)
    indeg = {i: len(pred[i]) for i in ids}
    queue = sorted([i for i in ids if indeg[i] == 0], key=lambda k: items[k].order)
    layer = {i: 0 for i in ids}
    topo = []
    while queue:
        u = queue.pop(0)
        topo.append(u)
        for v in succ[u]:
            layer[v] = max(layer[v], layer[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    # pull pure sources right, next to their first consumer
    for u in ids:
        if not pred[u] and succ[u]:
            layer[u] = max(0, min(layer[v] for v in succ[u]) - 1)
    return layer


LANE = 4.6          # one extra arrow track (router.LANE)


def side_nodes(items: dict[str, Item], edges: list[LEdge]) -> list[str]:
    """Boxes reached only by dotted links and leading nowhere (a loss module): they sit below the
    main flow, under their sources, so their dotted arrows run in a lane outside it."""
    out = []
    for i in items:
        inc = [e for e in edges if e.dst == i and e.src != i]
        outg = [e for e in edges if e.src == i and e.dst != i]
        if len(inc) >= 2 and all(e.style == "dotted" for e in inc) and all(e.style == "dotted" for e in outg):
            out.append(i)
    return out if len(out) < len(items) else []


def layered(items: dict[str, Item], edges: list[LEdge], max_w: float, direction: str = "LR",
            wrap: str = "snake", gap_x: float = GAP_X, gap_y: float = GAP_Y, top: bool = False) -> Placed:
    """`top`: the figure's top level (overview / All-in-one): loss boxes go below the flow and the
    gaps between rows grow with the number of arrows that must pass through them."""
    out = Placed()
    if not items:
        return out
    edges = [e for e in edges if e.src in items and e.dst in items]
    aside = side_nodes(items, edges) if top and direction != "TB" else []
    if aside:
        all_items, all_edges = items, edges
        items = {k: v for k, v in items.items() if k not in aside}
        edges = [e for e in edges if e.src in items and e.dst in items]
    layer = _layers(items, edges)
    ncol = max(layer.values()) + 1
    cols: list[list[str]] = [[] for _ in range(ncol)]
    for i in sorted(items, key=lambda k: items[k].order):
        cols[layer[i]].append(i)

    preds: dict[str, list[str]] = {i: [] for i in items}
    for e in edges:
        preds[e.dst].append(e.src)

    # order inside each column: primary (most links to the previous column) first
    index: dict[str, int] = {}
    for c, col in enumerate(cols):
        prev = set(cols[c - 1]) if c else set()
        col.sort(key=lambda i: (-sum(1 for p in preds[i] if p in prev),
                                sum(index.get(p, 0) for p in preds[i]) / max(1, len(preds[i])),
                                items[i].order))
        for k, i in enumerate(col):
            index[i] = k

    if direction == "TB":
        return _tb(items, cols, max_w, gap_y, out)

    # column geometry relative to the axis
    colw, above, below, rel = [], [], [], {}
    for col in cols:
        w = max(items[i].w for i in col)
        p = items[col[0]]
        top = -p.axis
        rel[col[0]] = top
        bottom = p.h - p.axis
        for i in col[1:]:
            rel[i] = bottom + GAP_STACK
            bottom = rel[i] + items[i].h
        colw.append(w)
        above.append(-top)
        below.append(bottom)

    # gaps widen for labelled edges between neighbouring columns
    gaps = [gap_x] * ncol
    for e in edges:
        a, b = layer[e.src], layer[e.dst]
        if e.label_w and abs(a - b) == 1:
            k = min(a, b)
            gaps[k] = max(gaps[k], e.label_w + 8)

    # rows
    rows, cur, cur_w = [], [], 0.0
    for c in range(ncol):
        need = colw[c] + (gaps[c - 1] if cur else 0)
        if cur and cur_w + need > max_w:
            rows.append(cur)
            cur, cur_w = [], 0.0
            need = colw[c]
        if colw[c] > max_w + 0.5:
            out.warnings.append(f"a column is {colw[c] / 72:.2f} in wide, wider than the {max_w / 72:.2f} in available")
        cur.append(c)
        cur_w += need
    rows.append(cur)

    # x positions, snake alignment; each row then shifts so that as many arrows as possible from the
    # row above run straight down (a U-Net's skip links line up encoder over decoder)
    col_x = {}
    prev_left, prev_right = 0.0, None
    rowc = {c: r for r, row in enumerate(rows) for c in row}
    for r, row in enumerate(rows):
        rw = sum(colw[c] for c in row) + sum(gaps[c] for c in row[:-1])
        rev = wrap == "snake" and r % 2 == 1
        if r == 0:
            left = 0.0
        elif rev:
            left = prev_right - rw
        else:
            left = prev_left
        left = min(max(left, 0.0), max(0.0, max_w - rw))
        seq = list(reversed(row)) if rev else row
        rel_x, x = {}, 0.0
        for k, c in enumerate(seq):
            rel_x[c] = x
            x += colw[c]
            if k < len(seq) - 1:
                x += gaps[min(c, seq[k + 1])]
        if r > 0:
            cands = {}
            for e in edges:
                a, b = layer[e.src], layer[e.dst]
                if rowc.get(a) == r - 1 and rowc.get(b) == r:
                    u, v = a, b
                elif rowc.get(b) == r - 1 and rowc.get(a) == r:
                    u, v = b, a
                else:
                    continue
                want = col_x[u] + colw[u] / 2 - (rel_x[v] + colw[v] / 2)
                if -0.5 <= want <= max_w - rw + 0.5:
                    k = round(want, 1)
                    cands[k] = cands.get(k, 0) + (2 if e.style == "solid" else 1)
            if cands:
                best = max(cands.items(), key=lambda t: (t[1], -abs(t[0] - left)))
                left = min(max(best[0], 0.0), max(0.0, max_w - rw))
        for c in seq:
            col_x[c] = left + rel_x[c]
        prev_left, prev_right = left, left + rw
        out.rows.append([i for c in row for i in cols[c]])
        out.row_dir.append(-1 if rev else 1)
    # then each row may also shift to line up with the row below (a narrow row above a wide one)
    for _ in range(2):
        for r in list(range(len(rows) - 2, -1, -1)) + list(range(1, len(rows))):
            row = rows[r]
            lo = min(col_x[c] for c in row)
            rw = max(col_x[c] + colw[c] for c in row) - lo
            score: dict[float, int] = {}
            for e in edges:
                a, b = layer[e.src], layer[e.dst]
                for u, v in ((a, b), (b, a)):
                    if rowc.get(v) == r and rowc.get(u) in (r - 1, r + 1):
                        want = lo + (col_x[u] + colw[u] / 2) - (col_x[v] + colw[v] / 2)
                        if -0.5 <= want <= max_w - rw + 0.5:
                            k = round(min(max(want, 0.0), max(0.0, max_w - rw)), 1)
                            score[k] = score.get(k, 0) + (2 if e.style == "solid" else 1)
            cur = sum(w for k, w in score.items() if abs(k - lo) < 0.15)
            if score:
                best = max(score.items(), key=lambda t: (t[1], -abs(t[0] - lo)))
                if best[1] > cur:
                    for c in row:
                        col_x[c] += best[0] - lo

    # a box alone in its column sits level with the middle of its inputs in the same row: an operator
    # fed by a stack of three boxes is centred on the middle one, so the arrows into it are symmetric
    row_of = {i: r for r, row in enumerate(rows) for c in row for i in cols[c]}
    for row in rows:
        for c in row:
            if len(cols[c]) != 1:
                continue
            i = cols[c][0]
            ps = [p for p in preds[i] if row_of.get(p) == row_of[i] and layer[p] < c]
            if len(ps) < 2 and not (len(ps) == 1 and len(cols[layer[ps[0]]]) == 1):
                continue
            centre = sum(rel[p] + items[p].axis for p in ps) / len(ps)
            rel[i] = centre - items[i].axis
            above[c] = max(0.0, -rel[i])
            below[c] = rel[i] + items[i].h
    # y positions (extra room where a labelled arrow crosses between rows)
    extra = [0.0] * len(rows)
    for e in edges:
        if e.label_w and row_of[e.src] != row_of[e.dst]:
            extra[min(row_of[e.src], row_of[e.dst])] = 13.0
    top_room = 0.0
    if top:
        # arrows that must run along the gap below row r (or above the first row): one track each,
        # arrows from one source with one style share a track (bundle)
        runs: dict[int, set] = {}
        for e in edges:
            ra, rb = row_of[e.src], row_of[e.dst]
            la, lb = layer[e.src], layer[e.dst]
            if ra != rb:
                straight = abs(col_x[la] + colw[la] / 2 - col_x[lb] - colw[lb] / 2) < 1 and abs(ra - rb) == 1
                if not straight:
                    for r in range(min(ra, rb), max(ra, rb)):
                        runs.setdefault(r, set()).add((e.src, e.style))
            elif abs(la - lb) > 1:          # a long link inside a row arcs over it
                runs.setdefault(ra - 1, set()).add((e.src, e.style))
        for r, k in runs.items():
            if r == -1:
                top_room = max(0.0, (len(k) - 1) * LANE)
            elif r < len(rows) - 1:
                extra[r] = max(extra[r], (len(k) - 1) * LANE)
    y = top_room
    for r, row in enumerate(rows):
        ab = max(above[c] for c in row)
        bl = max(below[c] for c in row)
        axis = y + ab
        if r == 0:
            out.first_axis = axis
        for c in row:
            for i in cols[c]:
                it = items[i]
                out.pos[i] = (col_x[c] + (colw[c] - it.w) / 2, axis + rel[i])
        y = axis + bl + gap_y + extra[r]
    out.height = y - gap_y
    if aside:
        _place_aside(all_items, all_edges, aside, out, max_w, gap_y)
        items = all_items
    xs = [p[0] for p in out.pos.values()] + [out.pos[i][0] + items[i].w for i in items]
    minx = min(xs)
    for i in out.pos:
        out.pos[i] = (out.pos[i][0] - minx, out.pos[i][1])
    out.width = max(xs) - minx
    return out


def _place_aside(items, edges, aside, out: Placed, max_w: float, gap_y: float) -> None:
    """Loss boxes: below the flow, each under the middle of its sources and just below whatever is
    placed above that spot (not below the whole figure: a wrapped last row elsewhere leaves room);
    the gap above holds lanes for the dotted arrows."""
    placed = dict(out.pos)
    y = out.height + gap_y + 2 * LANE
    want = []
    for i in aside:
        srcs = [e.src for e in edges if e.dst == i and e.src in out.pos]
        cx = sum(out.pos[s][0] + items[s].w / 2 for s in srcs) / len(srcs) if srcs else max_w / 2
        want.append((cx - items[i].w / 2, i))
    want.sort()
    x_min, bottom = 0.0, 0.0
    for x, i in want:
        x = min(max(x, x_min), max(x_min, max_w - items[i].w))
        srcs = {e.src for e in edges if e.dst == i}
        above = [placed[k][1] + items[k].h for k in placed
                 if k in srcs or (placed[k][0] < x + items[i].w + GAP_X and placed[k][0] + items[k].w > x - GAP_X)]
        yi = min(y, (max(above) if above else 0.0) + gap_y + 2 * LANE)
        out.pos[i] = (x, yi)
        x_min = x + items[i].w + GAP_X
        bottom = max(bottom, yi + items[i].h)
    out.rows.append(list(aside))
    out.row_dir.append(1)
    out.height = max(out.height, bottom)


def _tb(items, cols, max_w, gap_y, out: Placed) -> Placed:
    y = 0.0
    widths = []
    for col in cols:
        widths.append(sum(items[i].w for i in col) + GAP_X * (len(col) - 1))
    W = max(widths)
    if W > max_w + 0.5:
        out.warnings.append(f"a layer is {W / 72:.2f} in wide, wider than the {max_w / 72:.2f} in available")
    for col, w in zip(cols, widths):
        x = (W - w) / 2
        h = max(items[i].h for i in col)
        for i in col:
            out.pos[i] = (x, y)
            x += items[i].w + GAP_X
        out.rows.append(list(col))
        out.row_dir.append(1)
        y += h + gap_y
    out.width, out.height = W, y - gap_y
    out.first_axis = items[cols[0][0]].axis
    return out


# ----------------------------------------------------------- hierarchy --

def node_item(n: Node, order: int) -> Item:
    return Item(n.id, n.w, n.h, (n.gy - n.y) + n.dy + (n.gh - n.dy) / 2, order)


def layout_figure(fig: Figure, s: Settings, direction: str, max_w: float, margin: float = 6.0,
                  sizes: dict | None = None) -> None:
    """Positions every node and group of a figure (edges are routed later).

    With an explicit height ratio (Settings.aspect, e.g. 2:1 landscape) and module
    frames, narrower frames are tried (their content wraps into more rows, so more
    frames fit side by side) and the widest frame width that meets the target
    height is kept; text size never changes."""
    from .styles import ASPECTS
    ratio = ASPECTS.get(s.aspect)
    base_warnings = list(fig.warnings)
    frac = 1.0
    sizes = sizes or {}
    if ratio and fig.groups and direction == "LR" and not sizes:
        target = (max_w + 2 * margin) / ratio - 2 * margin - (16 if fig.legend else 0)
        best, best_h = None, None
        for f in (1.0, 0.8, 0.66, 0.5, 0.4, 0.33, 0.28):
            fig.warnings = list(base_warnings)
            h = _layout_once(fig, s, direction, max_w, margin, f, sizes)
            if h <= target:
                best = f
                break
            if best_h is None or h < best_h - 1:
                best, best_h = f, h
        frac = best
    fig.warnings = list(base_warnings)
    _layout_once(fig, s, direction, max_w, margin, frac, sizes)


def _layout_group(fig: Figure, gp: Group, s: Settings, direction: str, avail_w: float, order: dict,
                  want: tuple[float, float] | None = None) -> tuple[Placed, Item]:
    """Lays out one module frame's content (positions relative to the content's top-left).
    `want`: the frame size the user dragged to (canvas edit): the content re-flows to that width
    (never narrower than its widest box) and extra height spreads the rows apart."""
    if want:
        avail_w = want[0]
    members = [n for n in fig.nodes if n.group == gp.id]
    its = {n.id: node_item(n, order[n.id]) for n in members}
    les = [LEdge(e.src, e.dst, e.style, _label_w(e.label, s)) for e in fig.edges
           if e.src in its and e.dst in its]
    inner_w = max(avail_w - 2 * GROUP_PAD, max([n.w for n in members] + [0]))
    pl = layered(its, les, inner_w, direction, s.wrap)
    from .render import group_badges_w
    from .text import wrap_label
    badge = group_badges_w(gp, s)
    room = max(pl.width + 2 * GROUP_PAD, avail_w) - 2 * GROUP_PAD - badge
    gp.title_lines = wrap_label(gp.title, s.module_pt, room) if text_width(gp.title, s.module_pt) > room else []
    title_h = s.module_pt * (1.55 + 1.2 * (max(1, len(gp.title_lines)) - 1))
    tw = gp.title_w(s.module_pt) + 2 * GROUP_PAD + badge
    gp.title_h = title_h
    gp.w = max(pl.width + 2 * GROUP_PAD, tw)
    gp.h = title_h + GROUP_TOP + pl.height + GROUP_PAD + 3
    if want:
        gp.w = max(gp.w, want[0])
    if gp.notes:   # module notes: a narrow frame widens for them (up to NOTE_W, within the page), then they wrap
        from .text import wrap_words
        natural = max(text_width(t, s.small_pt) for t in gp.notes)
        gp.w = max(gp.w, min(natural, NOTE_W, max(avail_w - 2 * GROUP_PAD, 0)) + 2 * GROUP_PAD)
        gp.note_lines = [ln for t in gp.notes for ln in wrap_words(t, s.small_pt, gp.w - 2 * GROUP_PAD)]
        gp.note_h = len(gp.note_lines) * s.small_pt * 1.2 + 3
        gp.h += gp.note_h
    else:
        gp.note_lines, gp.note_h = [], 0.0
    if want:
        extra = want[1] - gp.h
        if extra > 0.5:
            rows = [r for r in pl.rows if r]
            row_of = {nid: k for k, r in enumerate(rows) for nid in r}
            step = extra / (len(rows) - 1) if len(rows) > 1 else 0.0
            for nid, (px, py) in pl.pos.items():
                k = row_of.get(nid, 0)
                pl.pos[nid] = (px, py + (k * step if len(rows) > 1 else extra / 2))
            pl.height += extra
            gp.h = want[1]
    item = Item(gp.id, gp.w, gp.h, title_h + GROUP_TOP + pl.first_axis,
                min([order[n.id] for n in members] + [10 ** 6]))
    return pl, item


def _place_group(fig: Figure, gp: Group, pl: Placed, x: float, y: float) -> None:
    nodes = {n.id: n for n in fig.nodes}
    gp.x, gp.y = x, y
    ix = gp.x + (gp.w - pl.width) / 2
    for nid, (px, py) in pl.pos.items():
        place_node(nodes[nid], ix + px, gp.y + gp.title_h + GROUP_TOP + py)


def _layout_once(fig: Figure, s: Settings, direction: str, max_w: float, margin: float, frac: float,
                 sizes: dict | None = None) -> float:
    sizes = sizes or {}
    if fig.kind == "module" and len(fig.groups) == 1 and all(n.group or n.kind == "port" for n in fig.nodes):
        return _layout_module(fig, s, direction, max_w, margin, frac, sizes.get("group:" + fig.groups[0].id))
    nodes = {n.id: n for n in fig.nodes}
    order = {n.id: k for k, n in enumerate(fig.nodes)}
    owner = {n.id: n.group for n in fig.nodes}
    group_rel: dict[str, Placed] = {}
    group_items: dict[str, Item] = {}
    for gp in fig.groups:
        want = sizes.get("group:" + gp.id)
        pl, group_items[gp.id] = _layout_group(fig, gp, s, direction, max_w * frac, order, want)
        fig.warnings += pl.warnings
        group_rel[gp.id] = pl

    top: dict[str, Item] = {}
    for n in fig.nodes:
        if n.group is None:
            top[n.id] = node_item(n, order[n.id])
    top.update(group_items)

    def lift(x):
        return owner.get(x) or x if x in nodes else x
    tes, seen = [], set()
    for e in fig.edges:
        a, b = lift(e.src), lift(e.dst)
        if a == b or (a, b) in seen or a not in top or b not in top:
            continue
        seen.add((a, b))
        tes.append(LEdge(a, b, e.style, _label_w(e.label, s)))
    pl = layered(top, tes, max_w, direction, s.wrap, gap_y=GAP_Y + 2, top=True)
    fig.warnings += pl.warnings

    ox = margin + max(0.0, (max_w - pl.width) / 2)
    oy = margin + 2
    for gp in fig.groups:
        gx, gy = pl.pos[gp.id]
        _place_group(fig, gp, group_rel[gp.id], ox + gx, oy + gy)
    for nid, (x, y) in pl.pos.items():
        if nid in nodes:
            place_node(nodes[nid], ox + x, oy + y)
    return pl.height


# ------------------------------------------------- module figure + link boxes --

PORT_GAP = 4.0       # link box <-> module frame
PORT_STACK = 4.0     # between link boxes on the same side


def _port_sides(fig: Figure, gp: Group, pl: Placed, ports: list[Node], s: Settings) -> dict[str, tuple[str, str | None]]:
    """Which side of the frame each link box goes on, and the box inside it connects to.

    A side is only used when nothing stands between the frame edge and that box (and, for the top,
    when the arrow would not cut the frame title). Incoming links prefer the top for the first row,
    else the side their row starts on; outgoing links prefer the bottom for the last row, else the
    side their row ends on."""
    nodes = {n.id: n for n in fig.nodes}
    loc = {nid: (r, pl.row_dir[r]) for r, row in enumerate(pl.rows) for nid in row}
    last = len(pl.rows) - 1
    rel = {nid: (x, y, nodes[nid].w, nodes[nid].h) for nid, (x, y) in pl.pos.items()}
    # frame title, in content coordinates
    fx = -(gp.w - pl.width) / 2
    title_end = fx + GROUP_PAD + gp.title_w(s.module_pt) + 4

    def free(q, side):
        x, y, w, h = rel[q]
        gh = nodes[q].gh
        for m, (mx, my, mw, mh) in rel.items():
            if m == q:
                continue
            vband = my < y + gh and my + mh > y
            hband = mx < x + w and mx + mw > x
            if side == "left" and vband and mx + mw <= x + 0.5:
                return False
            if side == "right" and vband and mx >= x + w - 0.5:
                return False
            if side == "top" and hband and my + mh <= y + 0.5:
                return False
            if side == "bottom" and hband and my >= y + h - 0.5:
                return False
        if side == "top" and x + w / 2 < title_end + 2:
            return False
        return True

    out = {}
    for p in ports:
        inc = any(e.src == p.id for e in fig.edges)
        peers = [e.dst if e.src == p.id else e.src for e in fig.edges if p.id in (e.src, e.dst)]
        peers = [x for x in peers if x in loc]
        if not peers:
            out[p.id] = ("top" if inc else "bottom", None, [])
            continue
        peers = list(dict.fromkeys(peers))
        if inc:   # the first box the link feeds (in reading order)
            q = min(peers, key=lambda x: (loc[x][0], pl.pos[x][0] * loc[x][1]))
        else:     # the last box that leaves
            q = max(peers, key=lambda x: (loc[x][0], pl.pos[x][0] * loc[x][1]))
        r, d = loc[q]
        start, end = ("left", "right") if d > 0 else ("right", "left")
        if len(pl.rows[r]) == 1:        # alone in its row: the nearer frame edge
            near = "left" if pl.pos[q][0] + nodes[q].w / 2 < pl.width / 2 else "right"
            start = end = near
            start, end = (near, "right" if near == "left" else "left") if inc else ("right" if near == "left" else "left", near)
        multi = len(peers) > 1          # one link box feeding several boxes: beside them, fanning out
        if inc:
            prefs = (["top"] if r == 0 and not multi else []) + [start, end, "top", "bottom"]
        else:
            prefs = (["bottom"] if r == last and not multi else []) + [end, start, "bottom", "top"]
        side = next((sd for sd in prefs if all(free(x, sd) for x in peers)), None) \
            or next((sd for sd in prefs if free(q, sd)), start if inc else end)
        targets = [x for x in peers if free(x, side)] or [q]
        out[p.id] = (side, q, targets)
    return out


def _reserve(sides, nodes) -> dict[str, float]:
    res = {"left": 0.0, "right": 0.0}
    for pid, (side, *_) in sides.items():
        if side in res:
            res[side] = max(res[side], nodes[pid].w + PORT_GAP)
    return res


def _layout_module(fig: Figure, s: Settings, direction: str, max_w: float, margin: float, frac: float,
                   want: tuple[float, float] | None = None) -> float:
    """A module figure: the frame, with its link boxes ("from M2", "to M5") just outside it, next to
    the box each one connects to. Room at the left / right is reserved only for sides in use."""
    gp = fig.groups[0]
    nodes = {n.id: n for n in fig.nodes}
    order = {n.id: k for k, n in enumerate(fig.nodes)}
    ports = [n for n in fig.nodes if n.group is None]
    base = max_w * frac
    res = {"left": 0.0, "right": 0.0}
    for _ in range(5):
        # a frame dragged wider than the page makes the figure wider (with a warning), as asked
        pl, _ = _layout_group(fig, gp, s, direction, base - res["left"] - res["right"], order, want)
        sides = _port_sides(fig, gp, pl, ports, s)
        need = _reserve(sides, nodes)
        if all(need[k] <= res[k] + 0.01 for k in res):
            break
        res = {k: max(res[k], need[k]) for k in res}
    # a side that still has no room (or a frame that cannot shrink): above / below instead
    for pid, (side, q, ts) in list(sides.items()):
        if side in res and (res[side] < nodes[pid].w + PORT_GAP - 0.01
                            or res["left"] + gp.w + res["right"] > max_w + 0.5):
            if not want:        # a frame the user sized keeps its side link boxes (the page grows)
                sides[pid] = ("top" if any(e.src == pid for e in fig.edges) else "bottom", q, [q])
    res = {k: (v if any(v2[0] == k for v2 in sides.values()) else 0.0) for k, v in res.items()}
    fig.warnings += pl.warnings
    tops = [nodes[p] for p, (sd, *_) in sides.items() if sd == "top"]
    top_h = max([p.h for p in tops] + [0.0]) + (PORT_GAP if tops else 0.0)
    total_w = res["left"] + gp.w + res["right"]
    ox = margin + max(0.0, (max_w - total_w) / 2)
    _place_group(fig, gp, pl, ox + res["left"], margin + 2 + top_h)

    by_side: dict[str, list[tuple[float, Node]]] = {"left": [], "right": [], "top": [], "bottom": []}
    stacks: dict[tuple, list] = {}
    for pid, (side, q, ts) in sides.items():
        stacks.setdefault((side, tuple(ts)), []).append(nodes[pid])
    for (side, ts), boxes in stacks.items():
        tn = [nodes[t] for t in ts if t]
        boxes.sort(key=lambda p: order[p.id])
        # level with its box (with several boxes, centred on them); link boxes of one box stack round it
        if side in ("left", "right"):
            ref = sum(t.port("left")[1] for t in tn) / len(tn) if tn else gp.y + gp.h / 2
            start = ref - (sum(p.h for p in boxes) + PORT_STACK * (len(boxes) - 1)) / 2
            for p in boxes:
                by_side[side].append((start, p))
                start += p.h + PORT_STACK
        else:
            ref = sum((t.port("top")[0] if side == "top" else t.port("bottom")[0]) for t in tn) / len(tn) \
                if tn else gp.x + gp.w / 2
            start = ref - (sum(p.w for p in boxes) + PORT_STACK * (len(boxes) - 1)) / 2
            for p in boxes:
                by_side[side].append((start, p))
                start += p.w + PORT_STACK
    for side, lst in by_side.items():
        if not lst:
            continue
        lst.sort(key=lambda t: (t[0], order[t[1].id]))
        if side in ("left", "right"):
            y = -1e9
            for want, p in lst:
                y = max(want, y, margin)
                place_node(p, gp.x - PORT_GAP - p.w if side == "left" else gp.x + gp.w + PORT_GAP, y)
                y += p.h + PORT_STACK
        else:
            xs, x = [], -1e9
            for want, p in lst:
                x = max(want, x, margin)
                xs.append(x)
                x += p.w + PORT_STACK
            over = max(0.0, xs[-1] + lst[-1][1].w - (margin + max_w))
            for (want, p), x in zip(lst, xs):
                py = gp.y - PORT_GAP - p.h if side == "top" else gp.y + gp.h + PORT_GAP
                place_node(p, x - over, py)
    ys = [n.y + n.h for n in fig.nodes] + [gp.y + gp.h]
    return max(ys) - (margin + 2)


def _label_w(label: str, s: Settings) -> float:
    return text_width(label, s.small_pt) if label else 0.0
