"""Orthogonal edge routing that never passes through a box or a caption.

A* on a sparse grid built from obstacle edges, channel midlines and parallel tracks, with costs for
length, bends, crossing another arrow and running on / close beside one; arrows from one source (or
into one module) are bundled. A rip-up-and-reroute pass then improves the worst arrows.
"""
from __future__ import annotations

import heapq
import itertools
import math

import numpy as np

from .ir import EdgeIR, Figure, Group, Node
from .render import group_badges_w, node_obstacles
from .styles import Settings
from .text import text_width

MARGIN = 3.2       # clearance around obstacles
STUB = MARGIN + 3.0
BEND = 9.0
LANE = 4.6         # spacing of parallel tracks in a channel between boxes
CROSS = 32.0       # crossing another arrow (tuned on all examples + PISF: 120 -> 86 crossings, +0.3 % length)
OVER_PT = 3.0      # per pt run on top of another arrow (ambiguous: never wanted)
NEAR_D = 3.4       # a parallel arrow closer than this crowds the run ...
NEAR_PT = 0.9      # ... per pt
MATE = 0.35        # cost factor along a bundle mate (same source, or same top-level target; same style)
SIDE_ALT = 6.0     # leaving / entering by a side that is not the natural one
DIRS = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}
SIDE_OUT = {"right": "right", "left": "left", "top": "up", "bottom": "down"}
TOP_KINDS = ("module", "input", "output")


class _Grid:
    """Sparse routing grid: obstacle borders, channel midlines and extra tracks (lanes) next to the
    borders of wide channels, so parallel arrows get their own track instead of sharing a line."""

    def __init__(self, rects, W, H, extra_x, extra_y):
        xs, ys = {2.0, W - 2.0}, {2.0, H - 2.0}
        for x, y, w, h in rects:
            xs.update((x, x + w))
            ys.update((y, y + h))
        xs.update(extra_x)
        ys.update(extra_y)
        xs = self._tracks(sorted(v for v in xs if 0 <= v <= W))
        ys = self._tracks(sorted(v for v in ys if 0 <= v <= H))
        self.xs, self.ys = np.array(xs), np.array(ys)
        nx, ny = len(xs), len(ys)
        self.free = np.ones((nx, ny), bool)
        self.hfree = np.ones((max(nx - 1, 0), ny), bool)   # segment (i,j)-(i+1,j)
        self.vfree = np.ones((nx, max(ny - 1, 0)), bool)   # segment (i,j)-(i,j+1)
        X, Y = self.xs, self.ys
        mx, my = (X[:-1] + X[1:]) / 2, (Y[:-1] + Y[1:]) / 2
        for x, y, w, h in rects:
            ix = (X > x + 1e-6) & (X < x + w - 1e-6)
            iy = (Y > y + 1e-6) & (Y < y + h - 1e-6)
            self.free[np.ix_(ix, iy)] = False
            hx = (mx > x) & (mx < x + w)
            self.hfree[np.ix_(hx, iy)] = False
            vy = (my > y) & (my < y + h)
            self.vfree[np.ix_(ix, vy)] = False
        self.xi = {round(v, 3): i for i, v in enumerate(xs)}
        self.yi = {round(v, 3): j for j, v in enumerate(ys)}

    @staticmethod
    def _tracks(base):
        out = set(base)
        for a, b in zip(base, base[1:]):
            g = b - a
            if g > 4:
                out.add((a + b) / 2)
            if g > 3 * LANE:
                out.update((a + LANE, b - LANE))
            if g > 5 * LANE:
                out.update((a + 2 * LANE, b - 2 * LANE))
        return sorted(out)

    def idx(self, p):
        return self.xi[round(p[0], 3)], self.yi[round(p[1], 3)]


def _cost_maps(g: _Grid, segs):
    """Extra cost of every grid step given the arrows already drawn: crossing one, running on top of
    one, or running close beside one; running along a bundle mate is cheaper instead (`segs` holds
    (p, q, mate) tuples)."""
    X, Y = g.xs, g.ys
    nx, ny = len(X), len(Y)
    hx, vx = np.zeros((max(nx - 1, 0), ny)), np.zeros((nx, max(ny - 1, 0)))
    hf, vf = np.ones_like(hx), np.ones_like(vx)
    x0, x1, y0, y1 = X[:-1], X[1:], Y[:-1], Y[1:]
    for p, q, mate in segs:
        if abs(p[1] - q[1]) < 0.01 and abs(p[0] - q[0]) > 0.01:          # horizontal
            c, a, b, ax_lo, ax_hi, other, f, x, cross, inter = p[1], *sorted((p[0], q[0])), x0, x1, Y, hf, hx, vx, X
        elif abs(p[0] - q[0]) < 0.01 and abs(p[1] - q[1]) > 0.01:        # vertical
            c, a, b, ax_lo, ax_hi, other, f, x, cross, inter = p[0], *sorted((p[1], q[1])), y0, y1, X, vf, vx, hx, Y
        else:
            continue
        ov = np.clip(np.minimum(ax_hi, b) - np.maximum(ax_lo, a), 0, None)    # overlap of each step along
        d = np.abs(other - c)
        on = d < 0.5
        if f is hf:
            if mate:
                f[np.ix_(ov > 0.5, on)] = MATE
                continue
            x += np.outer(ov, on) * OVER_PT + np.outer(ov, (d >= 0.5) & (d < NEAR_D)) * NEAR_PT
            # vertical steps crossing this segment: x strictly inside (a, b), y passing through c
            cx = (inter > a + 0.5) & (inter < b - 0.5)
            cy = (y0 < c - 1e-6) & (y1 >= c - 1e-6)
            cross += np.outer(cx, cy) * CROSS
        else:
            if mate:
                f[np.ix_(on, ov > 0.5)] = MATE
                continue
            x += np.outer(on, ov) * OVER_PT + np.outer((d >= 0.5) & (d < NEAR_D), ov) * NEAR_PT
            cy = (inter > a + 0.5) & (inter < b - 0.5)
            cxs = (x0 < c - 1e-6) & (x1 >= c - 1e-6)
            cross += np.outer(cxs, cy) * CROSS
    return hx, vx, hf, vf


def _search(g: _Grid, starts, goals, cm):
    """Multi-start, multi-goal A* over the grid. starts: [(point, direction, cost, tag)];
    goals: [(point, arrival direction, cost, tag)]. -> (points, cost, start tag, goal tag) or None."""
    hx, vx, hf, vf = cm
    X, Y = g.xs, g.ys
    nx, ny = len(X), len(Y)
    gidx: dict[tuple, list] = {}
    for pt, edir, gc, tag in goals:
        try:
            gidx.setdefault(g.idx(pt), []).append((edir, gc, tag))
        except KeyError:
            pass
    if not gidx:
        return None
    gpts = [(float(X[i]), float(Y[j])) for i, j in gidx]

    def h(i, j):
        return 0.9 * min(abs(X[i] - gx) + abs(Y[j] - gy) for gx, gy in gpts)
    dist, prev, stag, heap = {}, {}, {}, []
    cnt = itertools.count()
    for pt, sdir, sc, tag in starts:
        try:
            i, j = g.idx(pt)
        except KeyError:
            continue
        st = (i, j, sdir)
        if sc < dist.get(st, math.inf):
            dist[st], stag[st] = sc, tag
            heapq.heappush(heap, (sc + h(i, j), next(cnt), sc, st))
    steps = (("right", 1, 0), ("left", -1, 0), ("down", 0, 1), ("up", 0, -1))
    opp = {"right": "left", "left": "right", "up": "down", "down": "up"}
    end = None
    while heap:
        _, _, d, st = heapq.heappop(heap)
        if d > dist.get(st, math.inf):
            continue
        if st[0] == "G":
            end = st
            break
        i, j, dr = st
        for nd, di, dj in steps:
            if nd == opp[dr]:
                continue
            ni, nj = i + di, j + dj
            if not (0 <= ni < nx and 0 <= nj < ny):
                continue
            goal = gidx.get((ni, nj))
            if not g.free[ni, nj] and goal is None:
                continue
            if di:
                k = min(i, ni)
                if not g.hfree[k, j]:
                    continue
                c = (X[k + 1] - X[k]) * hf[k, j] + hx[k, j]
            else:
                k = min(j, nj)
                if not g.vfree[i, k]:
                    continue
                c = (Y[k + 1] - Y[k]) * vf[i, k] + vx[i, k]
            if nd != dr:
                c += BEND
            nst, nd_cost = (ni, nj, nd), d + c
            if nd_cost < dist.get(nst, math.inf):
                dist[nst], prev[nst] = nd_cost, st
                heapq.heappush(heap, (nd_cost + h(ni, nj), next(cnt), nd_cost, nst))
            if goal:
                for edir, gc, tag in goal:
                    T = ("G", tag)
                    t = nd_cost + gc + (BEND * 2 if nd != edir else 0.0)
                    if t < dist.get(T, math.inf):
                        dist[T], prev[T] = t, nst
                        heapq.heappush(heap, (t, next(cnt), t, T))
    if end is None:
        return None
    pts, st = [], prev[end]
    while True:
        pts.append((float(X[st[0]]), float(Y[st[1]])))
        if st not in prev:
            break
        st = prev[st]
    return list(reversed(pts)), dist[end], stag[st], end[1]


def _inflate(r, m=MARGIN):
    x, y, w, h = r
    return (x - m, y - m, w + 2 * m, h + 2 * m)


def _rect_of(fig: Figure, ref: str):
    for n in fig.nodes:
        if n.id == ref:
            return n
    for g in fig.groups:
        if g.id == ref:
            return g
    raise KeyError(ref)


def _ports(obj, side: str, off: float = 0.0):
    """Attachment point on a side; `off` slides it along the side (several arrows into one side)."""
    if isinstance(obj, Node):
        x, y = obj.port(side)
        if off and obj.kind != "op":
            if side in ("left", "right"):
                return x, y + off
            return x + off, y
        return x, y
    g: Group = obj
    ay = g.y + g.title_h + 2 + min(14.0, (g.h - g.title_h) / 2)
    return {"left": (g.x, ay), "right": (g.x + g.w, ay), "top": (g.x + g.w / 2, g.y),
            "bottom": (g.x + g.w / 2, g.y + g.h)}[side]


def _vrange(obj):
    if isinstance(obj, Node):
        return obj.gy, obj.gy + obj.gh
    return obj.y, obj.y + obj.h


def _hcenter(obj):
    return obj.x + obj.w / 2


def _choose_sides(a, b, style, blocked_straight) -> tuple[str, str]:
    a0, a1 = _vrange(a)
    b0, b1 = _vrange(b)
    overlap = min(a1, b1) - max(a0, b0)
    dx = _hcenter(b) - _hcenter(a)
    if overlap > 2 and style == "dotted" and dx < 0:
        return "bottom", "bottom"            # feedback loops (running back) go under the row
    if overlap > 2:
        if style == "skip" and blocked_straight:
            return "top", "top"
        return ("right", "left") if dx >= 0 else ("left", "right")
    if b0 >= a1:
        return "bottom", "top"
    return "top", "bottom"


def _seg_hits(p, q, rects) -> bool:
    (x1, y1), (x2, y2) = p, q
    lo_x, hi_x = min(x1, x2), max(x1, x2)
    lo_y, hi_y = min(y1, y2), max(y1, y2)
    for x, y, w, h in rects:
        if lo_x < x + w and hi_x > x and lo_y < y + h and hi_y > y:
            return True
    return False


def route_figure(fig: Figure, s: Settings, forced: dict | None = None, pinned: dict | None = None) -> None:
    """Routes every edge. Canvas edits: `pinned` {edge id: points} keeps a hand-drawn path as it is;
    `forced` {edge id: (source side, target side)} makes the router use those sides.

    Each arrow is found by a multi-start / multi-goal A* (all sensible sides at once) whose costs
    count length, bends, crossings with arrows already drawn, running on or close beside them, and
    reward running along a bundle mate (arrows from one source, or into one module, share a trunk).
    Arrows that still cross or crowd others are then ripped up and routed again (2 rounds)."""
    forced, pinned = forced or {}, pinned or {}
    R = _Router(fig, s, forced, pinned)
    R.route_all()
    _place_labels(fig, s)


class _Router:
    def __init__(self, fig: Figure, s: Settings, forced: dict, pinned: dict):
        self.fig, self.forced, self.pinned = fig, forced, pinned
        self.group_of = {n.id: n.group for n in fig.nodes}
        self.node_rects = {n.id: [_inflate(r) for r in node_obstacles(n)] for n in fig.nodes}
        self.group_title = {}
        for g in fig.groups:
            tw = g.title_w(s.module_pt) + 2 * 7.0
            self.group_title[g.id] = _inflate((g.x, g.y, tw, g.title_h), 1.0)
            if g.note_h:                   # the module's note lines at the bottom of the frame
                self.group_title[g.id + "#note"] = _inflate((g.x, g.y + g.h - 7.0 - g.note_h, g.w, g.note_h), 1.0)
            bw = group_badges_w(g, s)
            if bw:
                self.group_title[g.id + "#badge"] = _inflate((g.x + g.w - bw, g.y + 1, bw, g.title_h - 2), 1.0)
        self.group_frame = {g.id: (g.x + 1.5, g.y + 1.5, g.w - 3, g.h - 3) for g in fig.groups}
        self.kind = {n.id: n.kind for n in fig.nodes}
        self.kind.update({g.id: "group" for g in fig.groups})
        self.plan = _plan_sides(fig, self.node_rects)
        for eid, sides in forced.items():
            if eid in self.plan and all(x in SIDE_OUT for x in sides):
                self.plan[eid] = (sides[0], sides[1])
        self.slot = _plan_slots(fig, self.plan)
        self.fixed = self._plan_straight()
        self.occ: dict[tuple, int] = {}
        self.sides: dict[str, tuple[str, str]] = {}
        self.cost: dict[str, float] = {}

    # ------------------------------------------------------------------ helpers --
    def mates(self, e: EdgeIR, o: EdgeIR) -> bool:
        if e.style != o.style:
            return False
        if e.src == o.src:
            return True
        return e.dst == o.dst and self.kind.get(e.dst) in TOP_KINDS + ("group",)

    def segs_for(self, e: EdgeIR):
        out = []
        for o in self.fig.edges:
            if o is e or len(o.points) < 2:
                continue
            m = self.mates(e, o)
            out += [(p, q, m) for p, q in zip(o.points, o.points[1:])]
        return out

    def port(self, e, obj, side, end):
        primary = self.plan[e.id]
        if side == primary[end] and (e.id, end) in self.fixed:
            return self.fixed[(e.id, end)]
        return _ports(obj, side, self.slot.get((e.id, end), 0.0) if side == primary[end] else 0.0)

    def _plan_straight(self) -> dict:
        """Boxes that overlap across the gap between them: the arrow attaches inside the overlap so it
        runs straight (no jog). Bundle mates sharing that end use the same point, so they still meet."""
        fig, fixed = self.fig, {}
        at: dict[tuple, list] = {}
        for e in fig.edges:
            at.setdefault((e.src, self.plan[e.id][0]), []).append((e, 0))
            at.setdefault((e.dst, self.plan[e.id][1]), []).append((e, 1))
        rank = {"solid": 0, "thick": 0, "both": 0, "skip": 1, "dashed": 1, "dotted": 2}
        for e in sorted(fig.edges, key=lambda e: rank.get(e.style, 1)):
            if e.id in self.forced or e.id in self.pinned or (e.id, 0) in fixed or (e.id, 1) in fixed \
                    or ((e.id, 0) in self.slot and (e.id, 1) in self.slot):
                continue
            pr = self.plan[e.id]
            a, b = _rect_of(fig, e.src), _rect_of(fig, e.dst)
            sp = _straight_ports(a, b, pr, _ports(a, pr[0]), _ports(b, pr[1]))
            if not sp:
                continue
            k = 0 if pr[0] in ("top", "bottom") else 1
            plan_pts, ok = {}, True
            for end, (ref, obj) in enumerate(((e.src, a), (e.dst, b))):
                g = at[(ref, pr[end])]
                if (e.id, end) in self.slot:
                    # this side spreads several arrows: shift the whole spread so this one runs straight
                    rng = _side_range(obj, pr[end])
                    delta = sp[end][k] - _ports(obj, pr[end], self.slot[(e.id, end)])[k]
                    for o, oend in g:
                        q = list(_ports(obj, pr[end], self.slot.get((o.id, oend), 0.0)))
                        q[k] += delta
                        if (o.id, oend) in fixed or not rng or not (rng[0] - 0.01 <= q[k] <= rng[1] + 0.01):
                            ok = False
                            break
                        plan_pts[(o.id, oend)] = tuple(q)
                elif all(o is e or (self.mates(e, o) and (o.id, oend) not in fixed and (o.id, oend) not in self.slot)
                         for o, oend in g):
                    for o, oend in g:
                        plan_pts[(o.id, oend)] = sp[end]
                else:
                    ok = False
                if not ok:
                    break
            if ok:
                fixed.update(plan_pts)
        return fixed

    def _use(self, e, sa, sb, k=1):
        self.occ[(e.src, sa)] = self.occ.get((e.src, sa), 0) + k
        self.occ[(e.dst, sb)] = self.occ.get((e.dst, sb), 0) + k

    def side_pen(self, e, ref, side, end):
        own = (e.id, end) in self.slot and side == self.plan[e.id][end]
        n = self.occ.get((ref, side), 0)
        if own or not n:
            return 0.0
        # a side shared with a bundle mate costs nothing: they meet there anyway
        mates = [o for o in self.fig.edges if o is not e and o.id in self.sides and self.mates(e, o)
                 and ((o.src == ref and self.sides[o.id][0] == side) or (o.dst == ref and self.sides[o.id][1] == side))]
        return 0.0 if len(mates) >= n else 40.0 * (n - len(mates))

    # ------------------------------------------------------------------- routing --
    def route_all(self):
        fig = self.fig
        for e in fig.edges:                      # hand-placed arrows first: the others route around them
            if e.id in self.pinned:
                e.points = [tuple(p) for p in self.pinned[e.id]]
        rank = {"solid": 0, "thick": 0, "both": 0, "skip": 1, "dashed": 1, "dotted": 2}

        def elen(e):
            a, b = _rect_of(fig, e.src), _rect_of(fig, e.dst)
            return abs(_hcenter(a) - _hcenter(b)) + abs(_vrange(a)[0] - _vrange(b)[0])
        order = [e for e in sorted(fig.edges, key=lambda e: (rank.get(e.style, 1), elen(e))) if e.id not in self.pinned]
        for e in order:
            e.points = []
        for e in order:
            self.route(e)
        # rip up and re-route the arrows that still cross or crowd others
        for _ in range(2):
            bad = sorted(((self.badness(e), k, e) for k, e in enumerate(order)), key=lambda t: (-t[0], t[1]))
            changed = False
            for b, _, e in bad:
                if b <= 0:
                    break
                if e.id in self.forced:
                    continue
                old, old_sides = e.points, self.sides.get(e.id)
                if old_sides:
                    self._use(e, *old_sides, k=-1)
                e.points = []
                self.route(e)
                if self.badness(e) + _plen(e.points) > b + _plen(old) - 0.5:     # no better: keep the old one
                    self._use(e, *self.sides[e.id], k=-1)
                    e.points, self.sides[e.id] = old, old_sides
                    if old_sides:
                        self._use(e, *old_sides)
                else:
                    changed = True
            if not changed:
                break

    def badness(self, e: EdgeIR) -> float:
        """Crossings and crowding of one arrow against all others (bundle mates excluded)."""
        tot = 0.0
        for o in self.fig.edges:
            if o is e or len(o.points) < 2 or self.mates(e, o):
                continue
            shared = {e.src, e.dst} & {o.src, o.dst}
            for p, q in zip(e.points, e.points[1:]):
                for r, t in zip(o.points, o.points[1:]):
                    c = _seg_cross(p, q, r, t)
                    if c == "x" and not shared:
                        tot += CROSS
                    elif isinstance(c, float):
                        tot += c
        return tot

    def route(self, e: EdgeIR):
        fig = self.fig
        a, b = _rect_of(fig, e.src), _rect_of(fig, e.dst)
        excl = set()
        for ref in (e.src, e.dst):
            if ref in self.group_frame:
                excl.add(ref)
            if self.group_of.get(ref):
                excl.add(self.group_of[ref])
        all_rects = [r for rs in self.node_rects.values() for r in rs] + list(self.group_title.values())
        frames = [self.group_frame[g] for g in self.group_frame if g not in excl]
        others = [r for nid, rs in self.node_rects.items() if nid not in (e.src, e.dst) for r in rs]
        primary = self.plan[e.id]
        p0, p1 = self.port(e, a, primary[0], 0), self.port(e, b, primary[1], 1)
        # straight shot when aligned and clear
        if ((abs(p0[1] - p1[1]) < 0.6 and primary[0] in ("left", "right"))
                or (abs(p0[0] - p1[0]) < 0.6 and primary[0] in ("top", "bottom") and primary[1] != primary[0])):
            if not _seg_hits(p0, p1, others + frames + list(self.group_title.values())) and \
                    not self.side_pen(e, e.src, primary[0], 0) and not self.side_pen(e, e.dst, primary[1], 1):
                e.points = [p0, p1]
                self.sides[e.id] = primary
                self._use(e, *primary)
                return
        cands = [primary] if e.id in self.forced else _candidates(a, b, primary)
        # an operator circle keeps its planned sides (each input has its own side, the output another)
        src_sides = [primary[0]] if self.kind.get(e.src) == "op" else list(dict.fromkeys(c[0] for c in cands))
        dst_sides = [primary[1]] if self.kind.get(e.dst) == "op" else list(dict.fromkeys(c[1] for c in cands))
        q0 = {sa: self.port(e, a, sa, 0) for sa in src_sides}
        q1 = {sb: self.port(e, b, sb, 1) for sb in dst_sides}
        s0 = {sa: (q0[sa][0] + DIRS[SIDE_OUT[sa]][0] * STUB, q0[sa][1] + DIRS[SIDE_OUT[sa]][1] * STUB) for sa in src_sides}
        s1 = {sb: (q1[sb][0] + DIRS[SIDE_OUT[sb]][0] * STUB, q1[sb][1] + DIRS[SIDE_OUT[sb]][1] * STUB) for sb in dst_sides}
        ex = [p[0] for p in list(q0.values()) + list(q1.values()) + list(s0.values()) + list(s1.values())]
        ey = [p[1] for p in list(q0.values()) + list(q1.values()) + list(s0.values()) + list(s1.values())]
        grid = _Grid(all_rects + frames, fig.width, fig.height, ex, ey)
        cm = _cost_maps(grid, self.segs_for(e))
        starts = [(s0[sa], SIDE_OUT[sa], (0.0 if sa == primary[0] else SIDE_ALT) + self.side_pen(e, e.src, sa, 0), sa)
                  for sa in src_sides]
        goals = [(s1[sb], _opp(SIDE_OUT[sb]), (0.0 if sb == primary[1] else SIDE_ALT) + self.side_pen(e, e.dst, sb, 1), sb)
                 for sb in dst_sides]
        res = _search(grid, starts, goals, cm)
        if res is None:
            fig.warnings.append(f"could not route {e.src} → {e.dst} cleanly; drew a direct connector")
            sa, sb = primary
            mid = (p0[0], p1[1]) if sa in ("top", "bottom") else (p1[0], p0[1])
            e.points = _simplify([p0, mid, p1])
        else:
            path, cost, sa, sb = res
            e.points = _simplify([q0[sa]] + path + [q1[sb]])
            self.cost[e.id] = cost
        self.sides[e.id] = (sa, sb)
        self._use(e, sa, sb)


def _side_range(obj, side: str):
    """Where along a side an arrow may attach (an operator circle: only its port)."""
    if not isinstance(obj, Node):
        return None
    n = obj
    p = n.port(side)
    if n.kind == "op":
        return (p[0], p[0]) if side in ("top", "bottom") else (p[1], p[1])
    if side == "bottom":
        obs = node_obstacles(n)
        lo, hi = (obs[1][0], obs[1][0] + obs[1][2]) if n.h > n.gh + 0.5 and len(obs) > 1 else (n.gx, n.gx + n.gw - n.dx)
    elif side == "top":
        lo, hi = n.gx + n.dx, n.gx + n.gw
    else:
        lo, hi = n.gy + n.dy, n.gy + n.gh
    lo, hi = lo + 3.0, hi - 3.0
    return (lo, hi) if hi >= lo else (p[0], p[0]) if side in ("top", "bottom") else (p[1], p[1])


def _straight_ports(a, b, primary, p0, p1):
    sa, sb = primary
    vert = {sa, sb} == {"top", "bottom"}
    horiz = {sa, sb} == {"left", "right"}
    if not (vert or horiz):
        return None
    k = 0 if vert else 1
    if abs(p0[k] - p1[k]) < 0.6:
        return None
    ra, rb = _side_range(a, sa), _side_range(b, sb)
    if not ra or not rb:
        return None
    lo, hi = max(ra[0], rb[0]), min(ra[1], rb[1])
    if hi < lo - 0.01:
        return None
    t = min(max((p0[k] + p1[k]) / 2, lo), hi)
    if vert:
        return (t, p0[1]), (t, p1[1])
    return (p0[0], t), (p1[0], t)


def _seg_cross(p, q, r, t):
    """'x' when two axis-parallel segments cross; the length of a parallel run closer than NEAR_D
    (weighted: on top = OVER_PT, beside = NEAR_PT) as a float; None otherwise."""
    h1, h2 = abs(p[1] - q[1]) < 0.01, abs(r[1] - t[1]) < 0.01
    if h1 != h2:
        if not h1:
            p, q, r, t = r, t, p, q
        y, x = p[1], r[0]
        if min(p[0], q[0]) + 0.5 < x < max(p[0], q[0]) - 0.5 and min(r[1], t[1]) + 0.5 < y < max(r[1], t[1]) - 0.5:
            return "x"
        return None
    if h1:
        d = abs(p[1] - r[1])
        lo, hi = max(min(p[0], q[0]), min(r[0], t[0])), min(max(p[0], q[0]), max(r[0], t[0]))
    else:
        d = abs(p[0] - r[0])
        lo, hi = max(min(p[1], q[1]), min(r[1], t[1])), min(max(p[1], q[1]), max(r[1], t[1]))
    if d >= NEAR_D or hi - lo <= 0.5:
        return None
    return (hi - lo) * (OVER_PT if d < 0.5 else NEAR_PT)


def _plen(pts) -> float:
    """Length plus a bend cost: what a re-route must beat."""
    return sum(abs(p[0] - q[0]) + abs(p[1] - q[1]) for p, q in zip(pts, pts[1:])) + BEND * max(0, len(pts) - 2)


def _plan_sides(fig: Figure, node_rects) -> dict[str, tuple[str, str]]:
    """Natural side pair of every edge; several arrows into one operator circle get different sides
    (the side facing each source), so they never merge into one point."""
    plan = {}
    for e in fig.edges:
        a, b = _rect_of(fig, e.src), _rect_of(fig, e.dst)
        sa_try = _choose_sides(a, b, e.style, False)
        p0, p1 = _ports(a, sa_try[0]), _ports(b, sa_try[1])
        others = [r for nid, rs in node_rects.items() if nid not in (e.src, e.dst) for r in rs]
        blocked = _seg_hits(p0, p1, others) if abs(p0[1] - p1[1]) < 0.5 else True
        plan[e.id] = _choose_sides(a, b, e.style, blocked)
    for o in fig.nodes:
        if o.kind != "op":
            continue
        inc = [e for e in fig.edges if e.dst == o.id]
        if len(inc) < 2:
            continue
        taken = {plan[e.id][0] for e in fig.edges if e.src == o.id}
        free = [sd for sd in ("left", "top", "bottom", "right") if sd not in taken]
        if len(free) < len(inc):
            continue
        normal = {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}
        vecs = []
        for e in inc:
            src = _rect_of(fig, e.src)
            dx, dy = _hcenter(src) - o.cx, (sum(_vrange(src)) / 2) - o.cy
            L = math.hypot(dx, dy) or 1.0
            vecs.append((dx / L, dy / L))
        best = None
        for perm in itertools.permutations(free, len(inc)):
            cost = sum(1 - (v[0] * normal[sd][0] + v[1] * normal[sd][1]) for v, sd in zip(vecs, perm))
            if best is None or cost < best[0] - 1e-9:
                best = (cost, perm)
        for e, sd, v in zip(inc, best[1], vecs):
            # leave the source on the side facing the entry point
            src = _rect_of(fig, e.src)
            ex, ey = _ports(o, sd)
            dx, dy = ex - _hcenter(src), ey - sum(_vrange(src)) / 2
            r0, r1 = _vrange(src)
            if r0 - 2 <= ey <= r1 + 2:
                ss = "right" if dx > 0 else "left"
            elif abs(dx) > abs(dy) * 1.5 and sd in ("left", "right"):
                ss = "right" if dx > 0 else "left"
            else:
                ss = "bottom" if dy > 0 else "top"
            plan[e.id] = (ss, sd)
    return plan


SLOT_STEP = 7.0


def _plan_slots(fig: Figure, plan) -> dict[tuple[str, int], float]:
    """Several arrows entering the same side of a box are spread along it (ordered by where they
    come from, so they do not cross) instead of meeting in one point."""
    at: dict[tuple[str, str], list[tuple[EdgeIR, int]]] = {}
    for e in fig.edges:
        at.setdefault((e.dst, plan[e.id][1]), []).append((e, 1))
        at.setdefault((e.src, plan[e.id][0]), []).append((e, 0))
    slot = {}
    for (nid, side), lst in at.items():
        n = next((x for x in fig.nodes if x.id == nid), None)
        if n is None or n.kind == "op" or len(lst) < 2:
            continue
        # a plain fan-out (only arrows leaving) keeps one branching point, except from a link box
        if all(end == 0 for _, end in lst) and n.kind != "port":
            continue

        def other(t):
            e, end = t
            return _rect_of(fig, e.src if end == 1 else e.dst)
        if side in ("left", "right"):
            L = n.gh - n.dy
            key = lambda t: sum(_vrange(other(t))) / 2
        else:
            L = n.gw - n.dx
            key = lambda t: _hcenter(other(t))
        lst.sort(key=key)
        # arrows of one style into a module box (overview) are bundled: they share one entry point
        groups: list[list] = []
        for t in lst:
            g = next((g for g in groups if n.kind in TOP_KINDS and t[1] == 1 and g[0][1] == 1
                      and g[0][0].style == t[0].style), None)
            if g is None:
                groups.append([t])
            else:
                g.append(t)
        if len(groups) < 2:
            continue
        step = min(SLOT_STEP, L / (len(groups) + 1))
        for k, g in enumerate(groups):
            for e, end in g:
                slot[(e.id, end)] = (k - (len(groups) - 1) / 2) * step
    return slot


def _candidates(a, b, primary):
    """Primary side pair first, then sensible alternatives."""
    acx, bcx = _hcenter(a), _hcenter(b)
    a0, a1 = _vrange(a)
    b0, b1 = _vrange(b)
    alts = []
    horiz = "right" if bcx >= acx else "left"
    back = "left" if horiz == "right" else "right"
    if b0 >= a1 - 2:          # target lower
        alts += [(horiz, "top"), ("bottom", back), (horiz, back), ("bottom", "top")]
    elif b1 <= a0 + 2:        # target higher
        alts += [(horiz, "bottom"), ("top", back), (horiz, back), ("top", "bottom")]
    else:
        alts += [(horiz, back), ("top", "top"), ("bottom", "bottom"), (horiz, "top")]
    out = [primary]
    for c in alts:
        if c not in out:
            out.append(c)
    return out[:4]


def _opp(d):
    return {"right": "left", "left": "right", "up": "down", "down": "up"}[d]


def _simplify(pts):
    out = []
    for p in pts:
        p = (round(p[0], 2), round(p[1], 2))
        if out and abs(out[-1][0] - p[0]) < 0.01 and abs(out[-1][1] - p[1]) < 0.01:
            continue
        out.append(p)
    k = 1
    while k < len(out) - 1:
        a, b, c = out[k - 1], out[k], out[k + 1]
        if (abs(a[0] - b[0]) < 0.01 and abs(b[0] - c[0]) < 0.01) or (abs(a[1] - b[1]) < 0.01 and abs(b[1] - c[1]) < 0.01):
            out.pop(k)
        else:
            k += 1
    return out


def _place_labels(fig: Figure, s: Settings):
    obstacles = [r for n in fig.nodes for r in node_obstacles(n)]
    obstacles += [(g.x, g.y, g.w, g.title_h) for g in fig.groups]
    obstacles += [(g.x, g.y + g.h - 7.0 - g.note_h, g.w, g.note_h) for g in fig.groups if g.note_h]
    for g in fig.groups:  # frame lines
        obstacles += [(g.x, g.y - 0.8, g.w, 1.6), (g.x, g.y + g.h - 0.8, g.w, 1.6),
                      (g.x - 0.8, g.y, 1.6, g.h), (g.x + g.w - 0.8, g.y, 1.6, g.h)]
    for e2 in fig.edges:  # every arrow segment
        for p, q in zip(e2.points, e2.points[1:]):
            obstacles.append((min(p[0], q[0]) - 0.9, min(p[1], q[1]) - 0.9, abs(p[0] - q[0]) + 1.8, abs(p[1] - q[1]) + 1.8))
    placed = []
    sp = s.small_pt
    for e in fig.edges:
        if not e.label or len(e.points) < 2:
            continue
        lw = text_width(e.label, sp)
        lh = sp * 1.1
        cands = []
        segs = list(zip(e.points, e.points[1:]))
        dst = next((n for n in fig.nodes if n.id == e.dst), None)
        if dst is not None and dst.kind == "op":     # weights into Σ / ⊕: on the arrow, just before it
            p, q = segs[-1]
            if abs(p[1] - q[1]) < 0.01:
                d = 1 if q[0] > p[0] else -1
                for mx in (q[0] - d * (lw / 2 + 6.5), (p[0] + q[0]) / 2):
                    cands += [((mx, p[1] - 2.6), "middle", (mx - lw / 2, p[1] - 2.6 - lh * 0.8, lw, lh)),
                              ((mx, p[1] + sp + 1.6), "middle", (mx - lw / 2, p[1] + 1.2, lw, lh))]
            else:
                d = 1 if q[1] > p[1] else -1
                my = q[1] - d * (lh / 2 + 6.5)
                cands += [((p[0] + 3, my + sp * 0.34), "start", (p[0] + 2.5, my - lh / 2, lw, lh)),
                          ((p[0] - 3, my + sp * 0.34), "end", (p[0] - 2.5 - lw, my - lh / 2, lw, lh))]
        for p, q in sorted(segs, key=lambda pq: -(abs(pq[0][0] - pq[1][0]) + abs(pq[0][1] - pq[1][1]))):
            if abs(p[1] - q[1]) < 0.01:      # horizontal: above, then below
                for mx in ((p[0] + q[0]) / 2, min(p[0], q[0]) + lw / 2 + 3, max(p[0], q[0]) - lw / 2 - 3):
                    cands += [((mx, p[1] - 2.6), "middle", (mx - lw / 2, p[1] - 2.6 - lh * 0.8, lw, lh)),
                              ((mx, p[1] + sp + 1.6), "middle", (mx - lw / 2, p[1] + 1.2, lw, lh))]
            else:                            # vertical: right, then left
                my = (p[1] + q[1]) / 2
                cands += [((p[0] + 3, my + sp * 0.34), "start", (p[0] + 2.5, my - lh / 2, lw, lh)),
                          ((p[0] - 3, my + sp * 0.34), "end", (p[0] - 2.5 - lw, my - lh / 2, lw, lh))]
        best = None
        for at, anchor, box in cands:
            hits = sum(_overlap(box, o) for o in obstacles + placed)
            inside = box[0] >= 1 and box[0] + box[2] <= fig.width - 1 and box[1] >= 1
            score = hits * 10 + (0 if inside else 50)
            if best is None or score < best[0]:
                best = (score, at, anchor, box)
            if score == 0:
                break
        _, at, anchor, box = best
        e.label_at, e.label_anchor = at, anchor
        placed.append(box)


def _overlap(a, b) -> int:
    return int(a[0] < b[0] + b[2] and a[0] + a[2] > b[0] and a[1] < b[1] + b[3] and a[1] + a[3] > b[1])
