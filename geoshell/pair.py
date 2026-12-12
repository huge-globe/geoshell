"""Build printable tiles: two shells standing back to back (a pair), or one shell on its own.

A pair: both tiles stand on their chosen walls with their backs facing, the second slid along the plate by
`offset` x the base length so the tops pass each other, then brought in until the shells are `clear` apart.
One fin between the two backs braces them: as tall as the shells allow, held by tabs that snap off. Pads on
the plate under each bottom corner. A single tile gets fins on its own back instead.

The result is one .3mf, its seams painted onto the backs (in Bambu Studio set Seam position: Nearest as well,
and check the preview: the slicer ignores painting in files it didn't write).
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import time

import numpy as np
from manifold3d import CrossSection, Manifold, OpType
from scipy.spatial import cKDTree

from . import geometry as G
from . import joints as J
from . import shell as SH
from . import standing as SU

MOVE_KEYS = ("K", "keep0", "keep_gap", "keep_tab", "text_clear")
FIN_DEPTH = 25.0     # a fin end runs at most about this deep into a tile's hollow
FIN_CENTRE_W = 5.0   # fin placement: mm of fin height traded for each mm nearer the point midway between the two
                     # tiles' peaks. The fin belongs there; it moves off only if a pin post is in the way (the label
                     # moves instead: relabel). It once stood 42 mm off 16-06's peak, near its edge, holding little.
LABEL_EDGE = 16.0    # a moved label stays this far inside the tile's edges (clear of the posts at the corners)
MIN_SPAN = 2.0       # a fin stops 1 mm below where less than this separates the two backs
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

    def shell(self, tid, spacing):
        cfg = dataclasses.replace(self.cfg, spacing_mm=spacing)
        return SH.standing_shell(SH.tile_parts(tid, cfg, self.elev, self.elev, self.plan, self.back))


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
    it to the nearest spot on the back that is clear of the band, the posts and the edges. Returns the offset."""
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
    for r in np.arange(6.0, 90.0, 3.0):
        for ang in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            off = (r * np.cos(ang), r * np.sin(ang))
            if min(inside(np.array([x + off[0], y + off[1]])) for x, y in box) < LABEL_EDGE:
                continue
            tc = SH._text_clearance(tid, corners, ctrl, d, cfg, widen=0.6, at=off).transform(Xc) ^ clip
            tb = tc.bounding_box()
            if not (tb[3] < band_x - pad or tb[0] > band_x + pad) or not (tc ^ posts).is_empty():
                continue
            new = SH._vcarve(tid, corners, ctrl, d, cfg, at=off).transform(Xc)
            posts = Manifold.batch_boolean([q.transform(P["X"]) for q in P["posts"]], OpType.Add)
            P["K"] = ((P["m"] ^ P["keep0"]) - new) + (P["m"] ^ posts)     # the shell again, as standing_shell cuts it
            P["text_clear"], P["text_at"] = tc, off
            return off
    return "nowhere"


def build_pair(ctx: Context, tids, out_dir, spacing=SH.SPACING_MM, offset=0.2, clear=2.0, stl=False, say=print,
               name_suffix=""):
    """Two shells back to back, one fin between them. Returns (path, info)."""
    A, B = (ctx.shell(t, spacing) for t in tids)
    say(f"{tids[0]} and {tids[1]} cut")
    tiles = [A, B]
    # turn each so its back faces the other: A's back toward +y, B's toward -y
    _, na, da, va, Rza = SU._aligned(A["m"], A["R"], flip=False)
    _, nb, db, vb, Rzb = SU._aligned(B["m"], B["R"], flip=True)
    Xa, Xb = np.column_stack([Rza, np.zeros(3)]), np.column_stack([Rzb, np.zeros(3)])
    move(A, Xa); move(B, Xb)
    L = float(np.ptp(va[va[:, 2] < 0.5, 0]))
    dx = va[va[:, 2].argmax(), 0] - vb[vb[:, 2].argmax(), 0] + offset * L     # tops over each other, then slid
    # the fin stands midway between the two peaks: move any label that is in its way
    x_mid = (va[va[:, 2].argmax(), 0] + vb[vb[:, 2].argmax(), 0] + dx) / 2
    band = SU.FIN_T / 2 + 4.0
    for P, bx in ((A, x_mid), (B, x_mid - dx)):
        off = relabel(P, bx, band, ctx.cfg)
        if off is not None:
            say(f"{P['tid']}: label moved {'off the back: no room' if off == 'nowhere' else f'by ({off[0]:.0f}, {off[1]:.0f}) mm'}, out of the fin's way")

    def points(K):                                     # vertices, plus centres of the big flat triangles (backs)
        me = K.to_mesh(); v = np.asarray(me.vert_properties)[:, :3]; f = np.asarray(me.tri_verts)
        e = np.linalg.norm(v[f[:, 1]] - v[f[:, 0]], axis=1)
        return np.vstack([v, v[f[e > 1.0]].mean(1)])
    cfg = ctx.cfg
    cache = os.path.join(out_dir, f".placement_{A['tid']}_{B['tid']}_{offset}_{clear}_{spacing}"
                                  f"_{cfg.diameter_mm}_{cfg.exaggeration}.json")       # the slow step, saved for reruns
    if os.path.exists(cache):
        shift = json.load(open(cache))["shift"]
    else:
        pa = points(A["K"]); pb = points(B["K"]) + [dx, 0.0, 0.0]
        shift = closest_shift(pa, pb, clear)
        json.dump(dict(shift=shift, dx=float(dx)), open(cache, "w"))
    say(f"second tile placed {shift:.2f} mm along")
    move(B, np.column_stack([np.eye(3), [dx, shift, 0.0]]))
    db += nb @ np.array([dx, shift, 0.0]); vb = vb + [dx, shift, 0.0]
    ya = lambda z: (da - na[2] * z) / na[1]
    yb = lambda z: (db - nb[2] * z) / nb[1]
    ona, xa = SU._base_face(va, na, da); onb, xb = SU._base_face(vb, nb, db)
    top = lambda on, xs, x: float(on[np.abs(xs - x) < 1.0][:, 2].max()) if np.any(np.abs(xs - x) < 1.0) else 0.0

    # The fin: a straight vertical plate, free to run diagonally from a point on A's back to a point on B's,
    # so each end meets its tile where it is tall and misses the posts and lettering. Its ends are flat-topped
    # FIN_TOP below each tile's top edge; its top slopes between them.
    def keep_out(P):                                   # what stands in the hollow behind the shell, along x
        out = []
        for q in P["posts_gap"] + [P["text_clear"]]:
            stick = (q ^ P["m"]) - P["keep0"]
            if stick.is_empty():
                continue
            bb = stick.bounding_box(); out.append((bb[0], bb[3]))
        return out
    blk_a, blk_b = keep_out(A), keep_out(B)
    pad_x = SU.FIN_T / 2 + 1.0

    def clear_of(x, dx_per_depth, blk):
        lo, hi = sorted((x, x + dx_per_depth * FIN_DEPTH))
        return not any(a - pad_x < hi and lo < b + pad_x for a, b in blk)
    Ya0 = ya(0.0); Yb0 = yb(0.0)

    def fin_geom(x_a, x_b):
        d = np.array([x_b - x_a, Yb0 - Ya0]); length = float(np.linalg.norm(d)); d = d / length
        u_a = lambda z: (ya(z) - Ya0) / d[1]
        u_b = lambda z: (yb(z) - Ya0) / d[1]
        k = d[0] / d[1]

        def end_h(on, xs, x0_, sgn):                   # FIN_TOP below the top edge all along the fin's run into the tile
            xs_path = [x0_ + sgn * k * t for t in np.arange(0.0, FIN_DEPTH + 0.1, 2.5)]
            return min(top(on, xs, x) for x in xs_path) - SU.FIN_TOP
        return d, length, u_a, u_b, end_h(ona, xa, x_a, -1.0), end_h(onb, xb, x_b, 1.0)
    apex_a, apex_b = va[va[:, 2].argmax(), 0], vb[vb[:, 2].argmax(), 0]
    x_mid = (apex_a + apex_b) / 2                       # midway between the two peaks: where the fin belongs
    off_mid = lambda x_a, x_b: FIN_CENTRE_W * (abs(x_a - x_mid) + abs(x_b - x_mid))
    cands, too_low, blocked = [], 0, 0
    for x_a in np.arange(xa.min() + 4, xa.max() - 4, 2.0):
        for x_b in np.arange(max(xb.min() + 4, x_a - 60), min(xb.max() - 4, x_a + 60), 2.0):
            d, length, u_a, u_b, hA, hB = fin_geom(x_a, x_b)
            if min(hA, hB) < 10:
                too_low += 1
                continue
            k = d[0] / d[1]
            if not (clear_of(x_a, -k, blk_a) and clear_of(x_b, k, blk_b)):
                blocked += 1
                continue
            # tallest first; among equals, nearest the two top points
            cands.append((hA + hB - 0.2 * length - off_mid(x_a, x_b), x_a, x_b))
    if not cands:
        raise SystemExit(f"no room for a fin between {A['tid']} and {B['tid']}: {too_low} positions under 10 mm tall, "
                         f"{blocked} blocked by posts or lettering")
    cands.sort(reverse=True)
    # How high the fin can really go: build it tall, trim it to the shells as for printing, and stop 1 mm below
    # where less than MIN_SPAN separates the backs (higher up, the tops pass each other).
    cut_fin = Manifold.batch_boolean([P["keep_gap"] for P in tiles] + [q for P in tiles for q in P["posts_gap"]]
                                     + [P["text_clear"] for P in tiles], OpType.Add)
    up = np.array([0, 0, 1.0])
    into = SH.INTO

    def fin_solid(x_a, x_b, cap=None):
        d, length, u_a, u_b, hA, hB = fin_geom(x_a, x_b)
        if cap is not None:
            hA, hB = min(hA, cap), min(hB, cap)
        ia = into / d[1]
        lo, ua0, ub0, hi = u_a(0) - ia, u_a(0), u_b(0), u_b(0) + ia
        poly = [(lo, 0.0), (hi, 0.0), (hi, hB), (ub0, hB), (ua0, hA), (lo, hA)]
        d3 = np.array([d[0], d[1], 0.0])
        M = np.column_stack([d3, up, np.cross(d3, up), [x_a, Ya0, 0.0]])
        fin = Manifold.extrude(CrossSection([poly]), SU.FIN_T).translate([0, 0, -SU.FIN_T / 2]).transform(M)
        return fin, d, u_a, u_b, hA, hB, M, ia, length

    def cap_for(x_a, x_b):
        fin, *_, hA, hB, M, ia, length = fin_solid(x_a, x_b)
        t = fin - cut_fin
        for z in np.arange(1.0, max(hA, hB), 1.0):
            if t.slice(float(z)).area() / SU.FIN_T < MIN_SPAN:
                return z - 1.0
        return max(hA, hB)
    scored = []
    for _, x_a, x_b in cands[:10]:
        c = cap_for(x_a, x_b)
        *_, hA, hB, M, ia, length = fin_solid(x_a, x_b, cap=c)
        scored.append((hA + hB - off_mid(x_a, x_b), x_a, x_b, c))
    scored.sort(reverse=True)
    _, x_a, x_b, c = scored[0]
    fin, d, u_a, u_b, hA, hB, M, ia, length = fin_solid(x_a, x_b, cap=c)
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
    fin_info = dict(height_mm=[round(hA), round(hB)], length_mm=round(length),
                    from_tops_mm=[round(float(x_a - apex_a)), round(float(x_b - apex_b))],
                    from_peaks_midpoint_mm=[round(float(x_a - x_mid)), round(float(x_b - x_mid))])
    pads = []
    for v_, n_, d_, ys in ((va, na, da, ya), (vb, nb, db, yb)):       # pads behind each tile's bottom corners
        on, xs_ = SU._base_face(v_, n_, d_)
        for xc in (xs_.min() + 1.0, xs_.max() - 1.0):
            pad = Manifold.cylinder(SU.PAD[1], SU.PAD[0] * 1.3, SU.PAD[0] * 1.3, 48).translate([xc, ys(0.0), 0])
            pads.append(pad.trim_by_plane(n_.tolist(), d_ - into))
    say(f"fin: {fin_info}")
    sup = SH.trim_supports(dict(fins=[fin], tabs=tabs, pads=pads), tiles)
    out = _clean(A["K"] + B["K"] + sup, again=True)
    # on the plate: turned 45 degrees if it is too long for it
    bb = out.bounding_box()
    turn = np.eye(3)
    if max(bb[3] - bb[0], bb[4] - bb[1]) > 250:
        c, s = np.cos(np.radians(45)), np.sin(np.radians(45))
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        out = out.transform(np.column_stack([turn, np.zeros(3)]))
        for P in tiles:
            P["R"] = turn @ P["R"]; P["K"] = P["K"].transform(np.column_stack([turn, np.zeros(3)]))
    bb = out.bounding_box()
    sh = np.array([-(bb[0] + bb[3]) / 2, -(bb[1] + bb[4]) / 2, -bb[2]])
    out = out.translate(sh.tolist())
    tdirs = [(np.mean(np.asarray(P["K"].bounding_box()).reshape(2, 3), 0) + sh, P["R"] @ up) for P in tiles]
    name = f"shellpair_{A['tid']}_{B['tid']}_offset{int(round(offset * 100))}_1fins" + name_suffix
    path = _write(out, tiles, tdirs, name, out_dir, stl, say)
    bb = out.bounding_box()
    return path, dict(base_gap_at_plate_mm=round(yb(0) - ya(0), 1), fin=fin_info,
                      footprint_mm=[round(bb[3] - bb[0]), round(bb[4] - bb[1])], height_mm=round(bb[5], 1),
                      pieces=len(out.decompose()), volume_cm3=round(out.volume() / 1000, 1))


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
