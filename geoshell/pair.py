"""Build printable tiles: two shells standing back to back (a pair), or one shell on its own.

A pair: both tiles stand on their chosen walls with their backs facing, the second slid along the plate by
`offset` x the base length so the tops pass each other, then brought in until the shells are `clear` apart.
The offset is found by trying both directions (best_place), unless one is given.
One fin between the two backs braces them: as tall as the shells allow, held by tabs that snap off. Pads on
the plate under each bottom corner. A single tile gets fins on its own back instead.

The result is one .3mf, its seams painted onto the backs (in Bambu Studio set Seam position: Nearest as well,
and check the preview: the slicer ignores painting in files it didn't write).
"""
from __future__ import annotations

import dataclasses
import math
import os
import time
from types import SimpleNamespace

import numpy as np
from manifold3d import CrossSection, Manifold, OpType
from scipy.spatial import cKDTree

from . import geometry as G
from . import joints as J
from . import shell as SH
from . import standing as SU

MOVE_KEYS = ("keep0", "keep_gap", "keep_tab", "text_clear")
FIN_DEPTH = 25.0     # a fin end runs at most about this deep into a tile's hollow
FIN_CENTRE_W = 5.0   # fin placement: mm of fin height traded for each mm nearer the point midway between the two
                     # tiles' peaks. The fin belongs there; it moves off only if a pin post is in the way (the label
                     # moves instead: relabel). It once stood 42 mm off 16-06's peak, near its edge, holding little.
LABEL_EDGE = 16.0    # a moved label stays this far inside the tile's edges (clear of the posts at the corners)
MIN_SPAN = 2.0       # a fin stops 1 mm below where less than this separates the two backs
# The offset search: every step from 10% to 25% of the base length, both ways. Too little and the tops hold the tiles
# apart; too much and the backs cross lower down. Each pair has a best offset on either side of 0, and which side wins
# depends on how lopsided the tiles stand; pin posts make the fin height jump, so it is tried, not worked out.
OFFSETS = [s * k / 1000 for k in range(100, 251, 25) for s in (1, -1)]
LIGHT_SPACING = 1.0  # mesh spacing of the light copies the pair is placed with, mm (places them within 0.02 mm of 0.3)
TRIAL_CENTRE_W = 0.2 # search: mm of fin height traded for each mm the fin stands off the middle
PLATE_MAX = 250.0    # longest side of a pair on the plate, mm (over it, the pair is turned 45 degrees)
PLACED_WITHIN = 1.5  # a full tile's bounding box must match its light copy's this closely, mm
GLOBAL_60S = "ETOPO_2022_v1_60s_N90W180_surface.tif"
GRID_30S = "etopo2022_30s_global"


class Context:
    """Everything shared by all tiles: the joint plan (from the 1' grid, smoothed to the plan's 0.3 mm spacing),
    the 30" grid for terrain and backs, and the back fitter, whose corner and edge solutions every tile shares."""

    def __init__(self, cfg: G.Config, data_dir: str, terrain: bool = True, say=print):
        self.cfg = cfg
        glob = G.load_geotiff(os.path.join(data_dir, GLOBAL_60S))
        mesh_deg = math.degrees(cfg.spacing_mm / cfg.a)
        glob.smooth(0.5 * mesh_deg / glob.pixel_deg)           # anti-alias to the plan's mesh spacing
        self.plan = J.solve(cfg, glob)
        say("joint plan solved")
        if terrain:
            self.elev = G.Elevation.lazy(os.path.join(data_dir, GRID_30S))
            self.back = SH.Back(cfg, self.elev)

    def shell(self, tid, spacing, ctrl=None, wall=None):
        cfg = dataclasses.replace(self.cfg, spacing_mm=spacing)
        return SH.standing_shell(SH.tile_parts(tid, cfg, self.elev, self.elev, self.plan, self.back, ctrl), wall)


def floating(v, f, plate=0.15):
    """Mesh vertices lower than every neighbour with the surface there facing down: where a print would start
    in mid-air (each is the first layer of a 'floating region')."""
    z = v[:, 2]
    nb_min = np.full(len(v), np.inf)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        np.minimum.at(nb_min, f[:, a], z[f[:, b]])
        np.minimum.at(nb_min, f[:, b], z[f[:, a]])
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])        # area-weighted
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    nz = vn[:, 2] / (np.linalg.norm(vn, axis=1) + 1e-12)
    return np.where((z < nb_min - 1e-6) & (z > plate) & (nz < -0.3))[0]


def _compose(X2, X1):
    """3 x 4 affine X2 after X1."""
    return np.column_stack([X2[:, :3] @ X1[:, :3], X2[:, :3] @ X1[:, 3] + X2[:, 3]])


def _inverse(X):
    """The inverse of a rigid 3 x 4 affine."""
    return np.column_stack([X[:, :3].T, -X[:, :3].T @ X[:, 3]])


def move(P, X):
    P["X"] = _compose(X, P.get("X", np.column_stack([np.eye(3), np.zeros(3)])))
    for k in MOVE_KEYS:
        P[k] = P[k].transform(X)
    P["posts_gap"] = [q.transform(X) for q in P["posts_gap"]]
    P["R"] = X[:, :3] @ P["R"]
    P["m"] = P["m"].transform(X)


def closest_shift(pa, pb, clear, cell=2.0):
    """How far B must sit along y from A (A's back faces +y, B moves along y only) so the two are `clear` apart.

    Columns along y on a grid in x and z: in each, A's front-most point and B's rear-most; the 3 x 3 neighbourhood
    max of A's makes it conservative, giving a first shift in one pass. Then an exact refinement by nearest-point
    distance, on only the points within 3 mm of each facing surface."""
    from scipy.ndimage import maximum_filter, minimum_filter
    lo = np.minimum(pa[:, [0, 2]].min(0), pb[:, [0, 2]].min(0)) - 3 * cell
    ga = np.floor((pa[:, [0, 2]] - lo) / cell).astype(np.int64)
    gb = np.floor((pb[:, [0, 2]] - lo) / cell).astype(np.int64)
    shape = tuple(np.maximum(ga.max(0), gb.max(0)) + 3)
    amax = np.full(shape, -np.inf); np.maximum.at(amax, (ga[:, 0], ga[:, 1]), pa[:, 1])
    bmin = np.full(shape, np.inf); np.minimum.at(bmin, (gb[:, 0], gb[:, 1]), pb[:, 1])
    ad = maximum_filter(amax, size=3, mode="constant", cval=-np.inf)
    ok = np.isfinite(ad) & np.isfinite(bmin)
    t0 = float((clear + ad[ok] - bmin[ok]).max())          # conservative: at least `clear` everywhere
    fa = pa[pa[:, 1] > minimum_filter(np.where(np.isfinite(amax), amax, np.inf), 1)[ga[:, 0], ga[:, 1]] - 3.0]
    fb = pb[pb[:, 1] < bmin[gb[:, 0], gb[:, 1]] + 3.0]
    tree = cKDTree(fa)
    gap = lambda t: float(tree.query(fb + [0.0, t, 0.0], k=1, distance_upper_bound=clear * 4, workers=-1)[0].min())
    lo_t, hi_t = t0 - clear * 1.5, t0
    for _ in range(14):
        mid = (lo_t + hi_t) / 2
        if gap(mid) >= clear:
            hi_t = mid
        else:
            lo_t = mid
    return hi_t


def _clean(out, again):
    """Drop boolean specks and collapse sub-micron slivers (again: drop the empty specks that leaves too)."""
    out = Manifold.batch_boolean([p for p in out.decompose() if p.volume() > 10.0], OpType.Add)
    # Boolean cuts leave slivers thinner than the file's 0.0001 mm rounding; Bambu Studio welds them into
    # non-manifold edges. Simplify collapses them (it keeps each part's id, which the painting needs).
    out = out.simplify(SH.CLEAN_TOL)
    if again:
        out = Manifold.batch_boolean([p for p in out.decompose() if p.volume() > 10.0], OpType.Add)
    return out


def _write(out, tiles, tdirs, name, out_dir, stl, say):
    v, f, code, report = SH.paint(out, tiles, tdirs)
    say(f"painted: {report}")
    base = os.path.join(out_dir, name)
    if stl:
        G.write_stl(base + ".stl", v, f, name)
    SH.write_3mf(base + ".3mf", v, f, code, name)
    tips = floating(np.asarray(v, float), np.asarray(f, np.int64))
    say(f"floating starts: {len(tips)}" + (f" at heights {sorted(round(float(v[i, 2]), 1) for i in tips)[:12]}" if len(tips) else ""))
    return base + ".3mf"


def relabel(P, band_x, pad, cfg):
    """If the tile's carved label lies in the fin's band (x within band_x +- pad, in the tile's current frame), move
    it to the nearest spot on the back that is clear of the band, the posts and the edges. Returns the offset. (The
    carving itself is cut at the end, at P["text_at"].)"""
    bb = P["text_clear"].bounding_box()
    if bb[3] < band_x - pad or bb[0] > band_x + pad:
        return None
    d = SH.DEGREE
    Xc = _compose(P["X"], P["A"])
    corners, ctrl, tid = P["corners"], P["ctrl"], P["tid"]
    u = G._unit(corners.sum(0))
    north = np.array([0, 0, 1.0]) - u[2] * u
    N = G._unit(north) if np.linalg.norm(north) > 1e-6 else G._unit(np.cross(u, [1.0, 0, 0]))
    X = np.cross(u, N)
    c2 = np.array([[(c * cfg.a - u * cfg.a) @ X, (c * cfg.a - u * cfg.a) @ N] for c in corners])

    def inside(pt):                                  # distance inside the tile's outline (tangent plane), mm
        out = []
        for i in range(3):
            a_, b_, o = c2[i], c2[(i + 1) % 3], c2[(i + 2) % 3]
            e = b_ - a_; n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
            if (o - a_) @ n < 0:
                n = -n
            out.append((pt - a_) @ n)
        return min(out)
    segs = SH.stroke_segments(tid)
    xs = [p[0] for s_ in segs for p in s_]; ys = [p[1] for s_ in segs for p in s_]
    box = [(x, y) for x in (min(xs), max(xs)) for y in (min(ys), max(ys))]
    clip = SH.region(corners, ctrl, d, -SU.GAP - 0.5, cfg).transform(Xc)
    posts = Manifold.batch_boolean(P["posts_gap"], OpType.Add)
    # Where the lettering falls along x, by arithmetic: rules out most spots before any solid is built for them.
    ex = Xc[0, :3]
    ink = np.array([p for s_ in segs for p in s_]) @ [ex @ X, ex @ N]
    fat = (SH.VWIDTH / 2 + 0.6) * np.hypot(ex @ X, ex @ N)
    ink_lo, ink_hi = np.array([ink.min() - fat, ink.max() + fat]) + (ex @ u) * cfg.a + Xc[0, 3]
    sure = 1.0 + 20.0 * abs(ex @ u)                  # only where the solid can't disagree
    for r in np.arange(6.0, 90.0, 3.0):
        for ang in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            off = (r * np.cos(ang), r * np.sin(ang))
            if min(inside(np.array([x + off[0], y + off[1]])) for x, y in box) < LABEL_EDGE:
                continue
            along = off[0] * (ex @ X) + off[1] * (ex @ N)
            if ink_hi + along > band_x - pad + sure and ink_lo + along < band_x + pad - sure:
                continue
            tc = SH._text_clearance(tid, corners, ctrl, d, cfg, widen=0.6, at=off).transform(Xc) ^ clip
            tb = tc.bounding_box()
            if not (tb[3] < band_x - pad or tb[0] > band_x + pad) or not (tc ^ posts).is_empty():
                continue
            P["text_clear"], P["text_at"] = tc, off
            return off
    return "nowhere"


class NoRoom(SystemExit):
    """No place for a fin between the two tiles."""


def _top_edge(on):
    """height(x): the highest of the points `on` within 1 mm of x along the plate (0 if there are none), for a whole
    array of x at once: a table of the maxima over runs of 1, 2, 4, ... points."""
    order = np.argsort(on[:, 0], kind="stable")
    xs, runs = on[order, 0], [on[order, 2]]
    while 2 ** len(runs) <= len(xs):
        h = 2 ** (len(runs) - 1)
        runs.append(np.maximum(runs[-1][:-h], runs[-1][h:]))

    def height(x):
        x = np.asarray(x, float)
        i, j = np.searchsorted(xs, x - 1.0, "right"), np.searchsorted(xs, x + 1.0, "left")
        out = np.zeros(x.shape)
        for k, run in enumerate(runs):
            sel = (j - i >= 2 ** k) & (j - i < 2 ** (k + 1))
            out[sel] = np.maximum(run[i[sel]], run[j[sel] - 2 ** k])
        return out
    return height


def _in_hollow(P, solids):
    """What of these stands in the hollow behind the shell, as ranges along x."""
    out = []
    for q in solids:
        stick = (q ^ P["m"]) - P["keep0"]
        if not stick.is_empty():
            bb = stick.bounding_box(); out.append((bb[0], bb[3]))
    return out


def _face(P, flip):
    """Turn a light tile so its back faces +y (-y if flip), and work out once what every offset needs from it."""
    _, n, d, v, Rz = SU._aligned(P["m"], P["R"], flip)
    move(P, np.column_stack([Rz, np.zeros(3)]))
    on, xs = SU._base_face(v, n, d)
    pv, pf = SU.arrays(P["plain"].transform(P["X"]))
    e = np.linalg.norm(pv[pf[:, 1]] - pv[pf[:, 0]], axis=1)
    P.update(n=n, d=d, v=v, xs=xs, on=on, apex=float(v[v[:, 2].argmax(), 0]),
             points=np.vstack([pv, pv[pf[e > 1.0]].mean(1)]),       # plus the centres of the big flat triangles (backs)
             posts_at=_in_hollow(P, P["posts_gap"]))
    return P


def place(A, B, offset, clear, cfg):
    """Place light tile B behind A, slid by `offset` x A's base length, and the fin between them."""
    A, B = dict(A), dict(B)                             # the callers' tiles stay where they are
    na, da, va, nb, db, vb = A["n"], A["d"], A["v"], B["n"], B["d"], B["v"]
    L = float(np.ptp(va[va[:, 2] < 0.5, 0]))
    dx = A["apex"] - B["apex"] + offset * L             # tops over each other, then slid
    x_mid = (A["apex"] + B["apex"] + dx) / 2            # midway between the two peaks: where the fin belongs
    moved = {}                                          # any label in its way moves instead
    for P, bx in ((A, x_mid), (B, x_mid - dx)):
        off = relabel(P, bx, SU.FIN_T / 2 + 4.0, cfg)
        if off is not None:
            moved[P["tid"]] = off
    shift = closest_shift(A["points"], B["points"] + [dx, 0.0, 0.0], clear)
    blk_a = A["posts_at"] + _in_hollow(A, [A["text_clear"]])
    blk_b = [(p + dx, q + dx) for p, q in B["posts_at"] + _in_hollow(B, [B["text_clear"]])]
    by = np.array([dx, shift, 0.0])
    move(B, np.column_stack([np.eye(3), by]))
    db = db + nb @ by; vb = vb + by
    tiles = [A, B]
    ya = lambda z: (da - na[2] * z) / na[1]
    yb = lambda z: (db - nb[2] * z) / nb[1]
    xa, xb = A["xs"], B["xs"] + dx
    top_a, top_b = _top_edge(A["on"]), _top_edge(B["on"] + by)
    apex_a, apex_b = A["apex"], B["apex"] + dx

    # The fin: a straight vertical plate, free to run diagonally from a point on A's back to a point on B's,
    # so each end meets its tile where it is tall and misses the posts and lettering. Its ends are flat-topped
    # FIN_TOP below each tile's top edge; its top slopes between them.
    pad_x = SU.FIN_T / 2 + 1.0
    Ya0 = ya(0.0); Yb0 = yb(0.0)
    depths = np.arange(0.0, FIN_DEPTH + 0.1, 2.5)

    def clear_of(x, dx_per_depth, blk):
        lo, hi = np.minimum(x, x + dx_per_depth * FIN_DEPTH), np.maximum(x, x + dx_per_depth * FIN_DEPTH)
        return ~np.any([(p - pad_x < hi) & (lo < q + pad_x) for p, q in blk], axis=0) if blk else np.ones(x.shape, bool)

    def end_h(top, x0, k):                             # FIN_TOP below the top edge all along the fin's run into the tile
        return top(x0[:, None] + k[:, None] * depths).min(1) - SU.FIN_TOP
    off_mid = lambda x_a, x_b: FIN_CENTRE_W * (abs(x_a - x_mid) + abs(x_b - x_mid))
    x_as = np.arange(xa.min() + 4, xa.max() - 4, 2.0)
    x_bs = [np.arange(max(xb.min() + 4, x - 60), min(xb.max() - 4, x + 60), 2.0) for x in x_as]
    XA, XB = np.repeat(x_as, [len(x) for x in x_bs]), np.concatenate(x_bs)
    k = (XB - XA) / (Yb0 - Ya0)
    HA, HB = end_h(top_a, XA, -k), end_h(top_b, XB, k)
    tall = np.minimum(HA, HB) >= 10
    free = clear_of(XA, -k, blk_a) & clear_of(XB, k, blk_b)
    if not (tall & free).any():
        raise NoRoom(f"no room for a fin between {A['tid']} and {B['tid']}: {(~tall).sum()} positions under 10 mm tall, "
                     f"{(tall & ~free).sum()} blocked by posts or lettering")
    # tallest first; among equals, nearest the two top points
    score = HA + HB - 0.2 * np.hypot(XB - XA, Yb0 - Ya0) - off_mid(XA, XB)
    cands = sorted(zip(score[tall & free], XA[tall & free], XB[tall & free], HA[tall & free], HB[tall & free]), reverse=True)
    # How high the fin can really go: build it tall, trim it to the shells as for printing, and stop 1 mm below
    # where less than MIN_SPAN separates the backs (higher up, the tops pass each other).
    cut_fin = Manifold.batch_boolean([P["keep_gap"] for P in tiles] + [q for P in tiles for q in P["posts_gap"]]
                                     + [P["text_clear"] for P in tiles], OpType.Add)
    up = np.array([0, 0, 1.0])
    into = SH.INTO

    def fin_solid(x_a, x_b, hA, hB):
        d = np.array([x_b - x_a, Yb0 - Ya0]); length = float(np.linalg.norm(d)); d = d / length
        u_a = lambda z: (ya(z) - Ya0) / d[1]
        u_b = lambda z: (yb(z) - Ya0) / d[1]
        ia = into / d[1]
        lo, ua0, ub0, hi = u_a(0) - ia, u_a(0), u_b(0), u_b(0) + ia
        poly = [(lo, 0.0), (hi, 0.0), (hi, hB), (ub0, hB), (ua0, hA), (lo, hA)]
        d3 = np.array([d[0], d[1], 0.0])
        M = np.column_stack([d3, up, np.cross(d3, up), [x_a, Ya0, 0.0]])
        fin = Manifold.extrude(CrossSection([poly]), SU.FIN_T).translate([0, 0, -SU.FIN_T / 2]).transform(M)
        return fin, d, u_a, u_b, M, ia, length

    def cap_for(x_a, x_b, hA, hB):
        t = fin_solid(x_a, x_b, hA, hB)[0] - cut_fin
        for z in np.arange(1.0, max(hA, hB), 1.0):
            if t.slice(float(z)).area() / SU.FIN_T < MIN_SPAN:
                return z - 1.0
        return max(hA, hB)
    scored = []
    for _, x_a, x_b, hA, hB in cands[:10]:
        c = cap_for(x_a, x_b, hA, hB)
        hA, hB = min(hA, c), min(hB, c)
        scored.append((hA + hB - off_mid(x_a, x_b), x_a, x_b, hA, hB))
    _, x_a, x_b, hA, hB = max(scored)
    fin, d, u_a, u_b, M, ia, length = fin_solid(x_a, x_b, hA, hB)

    def supports():
        """The fin with its tabs, and the pads, trimmed to the tiles."""
        tabs = []
        g = (SU.GAP + 1.0) / d[1]
        # tabs from the top down: the highest sits right under the fin's top edge, so the fin is held at its top.
        # The fin is trimmed to the shells, posts and lettering first, and every tab must reach what is left of it:
        # one placed by the fin's planned height once stuck out of its tile into thin air (00-15 + 16-06).
        fin_t = fin - cut_fin
        cut_tab = Manifold.batch_boolean([P["keep_tab"] for P in tiles] + [P["text_clear"] for P in tiles], OpType.Add)

        def side_tabs(h, make):
            out, z = [], h - SU.TAB / 2 - 0.75
            while z >= 3.0 - 1e-6:
                t = make(z)
                if not ((t - cut_tab) ^ fin_t).is_empty():
                    out.append(t); z -= SU.TAB_EVERY
                else:
                    z -= 0.5                               # slide down until it meets the fin
            return out
        tabs += side_tabs(hA, lambda z: Manifold.cube([g + ia, SU.TAB, SU.TAB]).translate([u_a(z) - ia, z - SU.TAB / 2, -SU.TAB / 2]).transform(M))
        tabs += side_tabs(hB, lambda z: Manifold.cube([g + ia, SU.TAB, SU.TAB]).translate([u_b(z) - g, z - SU.TAB / 2, -SU.TAB / 2]).transform(M))
        pads = [pad for pad, _ in plate_pads]
        return SH.trim_supports(dict(fins=[fin], tabs=tabs, pads=pads), tiles)
    plate_pads = []                                     # behind each tile's bottom corners
    for xs, n_, d_, ys in ((xa, na, da, ya), (xb, nb, db, yb)):
        for xc in (xs.min() + 1.0, xs.max() - 1.0):
            pad = Manifold.cylinder(SU.PAD[1], SU.PAD[0] * 1.3, SU.PAD[0] * 1.3, 48).translate([xc, ys(0.0), 0])
            pad = pad.trim_by_plane(n_.tolist(), d_ - into)
            plate_pads.append((pad, SU.arrays(pad)[0]))
    xy = np.vstack([va, vb] + [v for _, v in plate_pads])[:, :2]
    side = min(float(np.ptp(xy @ np.array(T), axis=0).max()) for T in       # as it stands, and turned 45 degrees
               (np.eye(2), np.array([[1, -1], [1, 1]]) / math.sqrt(2)))
    return SimpleNamespace(
        offset=offset, tiles=tiles, moved=moved, shift=shift, supports=supports, base_gap=float(yb(0) - ya(0)), side=side,
        low=float(min(hA, hB)), off_middle=float(max(abs(x_a - x_mid), abs(x_b - x_mid))),
        fin=dict(height_mm=[round(hA), round(hB)], length_mm=round(length),
                 from_tops_mm=[round(float(x_a - apex_a)), round(float(x_b - apex_b))],
                 from_peaks_midpoint_mm=[round(float(x_a - x_mid)), round(float(x_b - x_mid))]))


def best_place(A, B, clear, cfg, say=print):
    """The placement whose fin braces both tiles highest: each of OFFSETS is tried, and the tallest fin (by its
    shorter end, less a little for standing off the middle) that fits the plate wins."""
    best = None
    for o in OFFSETS:
        try:
            t = place(A, B, o, clear, cfg)
        except NoRoom:
            say(f"  offset {o:+.1%}: no room for a fin")
            continue
        fits = t.side <= PLATE_MAX
        score = t.low - TRIAL_CENTRE_W * t.off_middle
        say(f"  offset {o:+.1%}: fin {t.fin['height_mm'][0]}/{t.fin['height_mm'][1]} mm, {t.off_middle:.0f} mm off the middle"
            + ("" if fits else f"; too long for the plate ({t.side:.0f} mm)"))
        if fits and (best is None or score > best[0]):
            best = (score, t)
    if best is None:
        raise NoRoom(f"no offset from {min(OFFSETS):+.0%} to {max(OFFSETS):+.0%} gives {A['tid']} and {B['tid']} a fin and fits the plate")
    say(f"offset {best[1].offset:+.1%} chosen")
    return best[1]


def build_pair(ctx: Context, tids, out_dir, spacing=SH.SPACING_MM, offset=None, clear=2.0, stl=False, say=print,
               name_suffix=""):
    """Two shells back to back, one fin between them. Returns (path, info). offset None: best_place picks it.

    Placing needs only the backs, so it is done on light copies (a coarse mesh, the same back exactly). The full
    tiles, millions of triangles each, are cut one at a time and then left alone until the two are joined."""
    full, light = [], []
    for tid, flip in zip(tids, (False, True)):
        P = ctx.shell(tid, spacing)
        pieces = {k: P[k] for k in ("tid", "plain", "all_posts", "ids", "S_id", "A", "corners", "ctrl")}
        wall = P["stand_info"]["wall"]
        pieces["plain"].num_tri()                       # cut now, so the solid tile can go
        del P
        full.append(pieces)
        light.append(_face(ctx.shell(tid, max(spacing, LIGHT_SPACING), pieces["ctrl"], wall), flip))
        say(f"{tid} cut")
    if offset is None:
        say(f"trying {len(OFFSETS)} offsets")
        at = best_place(*light, clear, ctx.cfg, say)
    else:
        at = place(*light, offset, clear, ctx.cfg)
    for tid, off in at.moved.items():
        say(f"{tid}: label moved {'off the back: no room' if off == 'nowhere' else f'by ({off[0]:.0f}, {off[1]:.0f}) mm'}, out of the fin's way")
    say(f"second tile placed {at.shift:.2f} mm along")
    say(f"fin: {at.fin}")
    sup = at.supports()
    del light
    up = np.array([0, 0, 1.0])
    Ks, tiles = [], []
    for P, Q in zip(full, at.tiles):                    # the full tiles, where their light copies stand
        text = SH._vcarve(P["tid"], P["corners"], P["ctrl"], SH.DEGREE, ctx.cfg, at=Q.get("text_at", (0.0, 0.0))).transform(P["A"])
        # By way of the globe's frame: each copy's own print frame is turned to fit the bed best, and where two turns
        # nearly tie, the light copy can come out turned from the full one (12-02: 90 degrees).
        X = _compose(_compose(Q["X"], Q["A"]), _inverse(P["A"]))
        K = P["plain"].transform(X)
        off = np.abs(np.subtract(K.bounding_box(), Q["plain"].transform(Q["X"]).bounding_box())).max()
        if off > PLACED_WITHIN:
            raise SystemExit(f"{P['tid']}: the full tile stands {off:.1f} mm away from the copy it was placed with")
        centre = np.asarray(K.bounding_box()).reshape(2, 3).mean(0)
        Ks.append(K - (text - P["all_posts"]).transform(X))        # not measured carved: that would cut it twice
        tiles.append(dict(tid=P["tid"], ids=P["ids"], S_id=P["S_id"], centre=centre, R=Q["R"]))
    del full, P, K
    crossed = (Ks[0] ^ Ks[1]).volume()
    if crossed > 0.01:
        raise SystemExit(f"{tids[0]} and {tids[1]} run through each other ({crossed:.1f} mm3)")
    out = Ks[0] + Ks[1] + sup
    del Ks
    out = _clean(out, again=True)
    # on the plate: turned 45 degrees if it is too long for it
    bb = out.bounding_box()
    turn = np.eye(3)
    if max(bb[3] - bb[0], bb[4] - bb[1]) > PLATE_MAX:
        c, s = np.cos(np.radians(45)), np.sin(np.radians(45))
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        out = out.transform(np.column_stack([turn, np.zeros(3)]))
    bb = out.bounding_box()
    sh = np.array([-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, -bb[2]])
    out = out.translate(sh.tolist())
    tdirs = [(turn @ P["centre"] + sh, turn @ P["R"] @ up) for P in tiles]
    if len(out.decompose()) != 1:
        raise SystemExit(f"{tids[0]} and {tids[1]} came out in {len(out.decompose())} pieces: the fin must hold both tiles")
    name = f"shellpair_{tids[0]}_{tids[1]}_offset{round(at.offset * 100, 1):g}_1fins" + name_suffix
    bb = out.bounding_box()
    info = dict(base_gap_at_plate_mm=round(at.base_gap, 1), fin=at.fin,
                footprint_mm=[round(bb[3] - bb[0]), round(bb[4] - bb[1])], height_mm=round(bb[5], 1),
                pieces=len(out.decompose()), volume_cm3=round(out.volume() / 1000, 1))
    return _write(out, tiles, tdirs, name, out_dir, stl, say), info


def build_single(ctx: Context, tid, out_dir, spacing=SH.SPACING_MM, stl=False, say=print, name_suffix=""):
    """One shell, standing, with fins on its own back. Returns (path, info)."""
    P = ctx.shell(tid, spacing)
    say(f"{tid} cut")
    tiles = [P]
    up = np.array([0, 0, 1.0])
    parts = SU.brace(P["m"], P["R"], into=SH.INTO)
    sup = SH.trim_supports(parts, tiles)
    # Build the union before anything evaluates the shell on its own: manifold3d merges unevaluated unions
    # into one, and the order changes how the result is triangulated (same shape, different file).
    joined = P["K"] + sup
    tdirs = [(np.mean(np.asarray(P["K"].bounding_box()).reshape(2, 3), 0), P["R"] @ up)]
    out = _clean(joined, again=False)
    bb = out.bounding_box()
    shift = np.array([-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, -bb[2]])
    out = out.translate(shift.tolist())
    tdirs = [(c + shift, t) for c, t in tdirs]
    path = _write(out, tiles, tdirs, f"shell_{tid}" + name_suffix, out_dir, stl, say)
    bb = out.bounding_box()
    return path, dict(footprint_mm=[round(bb[3] - bb[0]), round(bb[4] - bb[1])], height_mm=round(bb[5], 1),
                      pieces=len(out.decompose()), volume_cm3=round(out.volume() / 1000, 1))


def timer():
    t0 = time.time()
    return lambda msg: print(f"[{time.time() - t0:5.0f} s] {msg}", flush=True)
