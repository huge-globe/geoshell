"""The joint plan, and the printed parts that hold the tiles on the frame.

Every tile corner meets a joint, either over a frame hub or over the middle of a strut. A joint is one flat
plate. All its steel pins are parallel to the plate's axis, so each tile's pin pockets lean a little. Each pin
is 4 mm in the tile and 4 mm out, and lands on a magnet that stands proud of the plate. For one flat plate to
work, each tile's base is tilted slightly so its three pins end exactly on their three plates: solve() works
out those tilts, and every tile's base plane and pins come from it.

Parts per joint (printed):
  plate    flat, with a recess per magnet and the joint's number V-carved on top
  stalk    strut joints: printed head down; clamps onto the strut with the cap and two M3 x 20 bolts,
           located by a 4 x 30 pin through the strut's middle hole; the joint number is carved on the stem
  spacer   hub joints: a tube between the hub's lid and the plate
  cap      the clamp's other half, the same for every strut joint
  collar   slides along the axle at the south pole; magnet shims
"""
from __future__ import annotations

import csv
import math
import os

import numpy as np
from manifold3d import Manifold, Mesh, OpType

from . import geometry as G
from . import shell as SH


# frame
HUB_FRACTION = (6371.0 - 410.0) / 6378.137   # on the 1.5 m globe the hub centres sit at the 410 km discontinuity:
HUB_GAP = 750.0 - 750.0 * HUB_FRACTION          # 49.05 mm under the surface. Kept for every size: the hardware stacked
                                                # between hub and tile (hub top, lid, spacer, plate, magnet, pin) doesn't scale
HUB_TOP = 12.0          # printed hub: top face this far out from the hub centre
HUB_LID_T = 2.0         # printed lid on the hub's top face, under the spacer (hub.py)
AXLE_CLEAR = 27.0       # polar plates and spacers: hole round the 25 mm axle
TUBE_D = 16.1           # strut tube, as measured
# plates and spacers
SEG = 40
LOBE_R = 8.0            # plate lobe round each magnet
CENTRE_R = 17.0         # middle of the plate: the round gaps between lobes touch this
POLAR_CENTRE_R = 30.0   # polar plates: a ring round the axle
SCREW_HOLE = 5.5        # M5 clearance through the plate and spacer
SHIM_T = 0.5            # the plate's magnet recess is designed for one of these under the magnet
WASHER = 0.9            # an M5 flat washer under every plate (sold as 1 mm, measured 0.8-0.9): take it out to lower
                        # a joint, add 0.1/0.2/0.5 mm shims to raise it. Stalks and spacers are this much shorter
SPACER_R = 12.0
POLAR_SPACER_R = 20.0
COLLAR_R = 35.0         # south-pole collar
COLLAR_H = 8.0
COLLAR_BORE = 25.6
# stalk and clamp cap: printed without bridges or overhangs past 45 degrees
STALK_R = 9.0
PILOT_D = 4.7           # M5 thread-forming hole in the stalk's head. 4.6 (the jig's pick) got harder and harder to drive
                        # over the full 13 mm of an M5 x 20, very hard at the end: stripped a hex key (12-02)
PILOT_DEPTH = 14.0
CLAMP_R = 14.0
CLAMP_GAP = 0.6         # gap left between the clamp halves, so the bolts squeeze the tube
BLOCK_W = 17.5          # half width across the strut (bolts at +-BOLT_X)
BLOCK_L = 10.0          # half length along the strut
BOLT_X = 13.5
M3_CLEAR = 3.4
M3_PILOT = 2.7          # thread-forming M3 (printed upright: 2.4 to 3.0 all work)
M3_DEPTH = 7.5          # M3 x 20 bolts: about 6 mm of thread in the stalk past a 13.5 mm cap
CAP_DEPTH = 13.5        # cap: split face to its flat bottom
STALK_BLOCK = 10.0      # stalk: split face to the start of the flare (just covers the groove and the M3 pilots)
FLARE_H = 11.5          # the flare from the block to the stem (corners about 44 degrees from vertical)
PIN_HOLE = 4.4          # locating pin: a 4 mm pin slides in a printed 4.4
PIN_L = 30.0
PIN_UP = 10.9           # into the stalk (up into its flare and stem); the last 3 mm go into the cap
# V-carved numbers: width, depth, glyph height
PLATE_V = (1.1, 0.4, 5.5)     # on the plate's top face
STALK_V = (1.6, 0.7, 6.0)     # on the stem's side: groove sides about 41 deg off the wall, so they print standing.
                              # (1.0 x 0.3 x 5 printed too faint to read past the layer lines, 12-02)
LABEL_HEAD_R = 5.5      # keep the plate's label outside an M5 screw head


def hub_radius(cfg: G.Config) -> float:
    """Hub centres, mm from the globe's centre (701 mm on the 1.5 m globe)."""
    return cfg.a - HUB_GAP


def _shell_between(outer_bot, outer_top, inner_bot=None, inner_top=None, bot_ctr=None, top_ctr=None):
    """Closed solid from rings sampled at the same angles: an annulus (with inner rings) or a
    plug (with centre points). Returns verts, tris (orientation fixed later)."""
    m = len(outer_bot)
    V = [outer_bot, outer_top]
    k = np.arange(m)
    k1 = (k + 1) % m
    T = [np.stack([k, k1, m + k1], 1), np.stack([k, m + k1, m + k], 1)]       # outer wall
    if inner_bot is not None:
        V += [inner_bot, inner_top]
        a, b = 2 * m, 3 * m
        T += [np.stack([a + k, b + k1, a + k1], 1), np.stack([a + k, b + k, b + k1], 1)]   # inner wall
        T += [np.stack([k, a + k1, k1], 1), np.stack([k, a + k, a + k1], 1)]               # bottom
        T += [np.stack([m + k, m + k1, b + k1], 1), np.stack([m + k, b + k1, b + k], 1)]   # top
    else:
        V += [bot_ctr[None], top_ctr[None]]
        cb, ct = 2 * m, 2 * m + 1
        T += [np.stack([np.full(m, cb), k1, k], 1), np.stack([np.full(m, ct), m + k, m + k1], 1)]
    return np.vstack(V), np.concatenate(T)


def _proj(v, a):
    return v - (v @ a) * a


def frame_struts(cfg: G.Config):
    """(hub a, hub b) for every strut, a < b."""
    lay2 = G.Layout(G.Config(frequency=cfg.frame_frequency, rotate_deg=cfg.rotate_deg))
    return sorted({tuple(sorted((t.gids[i], t.gids[(i + 1) % 3]))) for t in lay2.tiles for i in range(3)})


def _strut_crossing(pa, pb, h):
    """Where the radial line h crosses the strut from pa to pb."""
    ax = G._unit(pb - pa)
    c = np.cross(h, ax)
    return pa - float(np.cross(h, pa) @ c) / float(c @ c) * ax, ax


def _build_joints(cfg: G.Config, layout: G.Layout):
    """One dict per corner point."""
    hubs = G.frame_hubs(cfg)
    hub_r = hub_radius(cfg)
    joints = {}
    by_gid = {}
    pts = layout.points
    for hi, h in enumerate(hubs):
        gid = int(np.argmax(pts @ h))
        j = dict(name=f"hub{hi:02d}", kind="hub", hub=hi, gid=gid, axis=h, origin=np.zeros(3),
                 polar=bool(abs(h[2]) > 1 - 1e-9), hubs=(hi,))
        joints[j["name"]] = by_gid[gid] = j
    for ha, hb in frame_struts(cfg):
        m = G._unit(hubs[ha] + hubs[hb])
        gid = int(np.argmax(pts @ m))
        h = pts[gid]
        pa, pb = hubs[ha] * hub_r, hubs[hb] * hub_r
        mid, ax = _strut_crossing(pa, pb, h)
        j = dict(name=f"s{ha:02d}-{hb:02d}", kind="strut", gid=gid, axis=G._unit(_proj(h, ax)), origin=mid,
                 strut_dir=ax, polar=False, hubs=(ha, hb), from_hub=float(np.linalg.norm(mid - pa)),
                 strut_len=float(np.linalg.norm(pb - pa)))
        joints[j["name"]] = by_gid[gid] = j
    return joints, by_gid


class Plan:
    """Solved base planes and joint heights.

    tiles[id] = dict(nrm, d, pins=[dict(x, axis, joint)])   base plane is p . nrm = d
    joints[name] gets height (pin base point along its axis), seats (one per pin), top (of the plate).
    """

    def __init__(self, tiles, joints, cfg):
        self.tiles, self.joints, self.cfg = tiles, joints, cfg


def _tile_points(t, j, pin_r, height, cfg):
    """Where this tile's pin leaves its base, on this joint's axis system."""
    a, o = j["axis"], j["origin"]
    cen = G._unit(t.corners.sum(0)) * cfg.a
    e = G._unit(_proj(cen - o, a))
    return o + a * (height - o @ a) + e * pin_r, e


def solve(cfg: G.Config, elev, n: int = 120, verbose: bool = False) -> Plan:
    """Lower the joints until every tile's base clears its terrain, starting from too high.

    Each tile's base passes through the three points where its pins leave it, so all the pins at a
    joint end on the same plane. Tiles stay as thin as the terrain and pockets allow."""
    layout = G.Layout(cfg)
    joints, by_gid = _build_joints(cfg, layout)
    meshes = {t.id: G.tile_mesh(t, n, cfg, elev) for t in layout.tiles}
    height = {name: cfg.a + 12.0 for name in joints}
    corners = []
    for t in layout.tiles:
        row = []
        for k in range(3):
            j = by_gid[t.gids[k]]
            row.append((j, cfg.pin_from_corner + (cfg.axle_hole_d / 2 if j["polar"] else 0.0)))
        corners.append((t, row))

    def plane(t, row):
        x = [_tile_points(t, j, r, height[j["name"]], cfg)[0] for j, r in row]
        nrm = G._unit(np.cross(x[1] - x[0], x[2] - x[0]))
        if nrm @ t.corners.sum(0) < 0:
            nrm = -nrm
        return x, nrm, float(nrm @ x[0])

    need_pocket = cfg.pocket_ceiling + cfg.pocket_skin + cfg.solve_margin
    need_plain = cfg.base_mm + cfg.solve_margin
    for sweep in range(500):
        worst = 0.0
        for t, row in corners:
            top = meshes[t.id]["top"]
            for _ in range(4):
                x, nrm, d = plane(t, row)
                ex = G._unit(x[1] - x[0])
                ey = np.cross(nrm, ex)
                need = np.full(len(top), need_plain)
                for q in x:
                    rel = top - q
                    rad = rel - np.outer(rel @ nrm, nrm)
                    need[np.einsum("ij,ij->i", rad, rad) < (cfg.pocket_d / 2 + 3.0) ** 2] = need_pocket
                viol = need - (top @ nrm - d)
                i = int(np.argmax(viol))
                v = float(viol[i])
                if v <= 1e-3:
                    break
                worst = max(worst, v)
                A = np.array([[q @ ex for q in x], [q @ ey for q in x], [1.0, 1.0, 1.0]])
                w = np.linalg.solve(A, np.array([top[i] @ ex, top[i] @ ey, 1.0]))
                dlt = v * w / (w @ w) * 1.05
                for (j, _r), dk in zip(row, dlt):
                    height[j["name"]] -= float(dk)
        if worst < 1e-3:
            break
    else:
        raise RuntimeError(f"joint heights did not settle (worst {worst:.3f} mm)")
    if verbose:
        print(f"  joint heights settled after {sweep + 1} passes")

    tiles = {}
    for j in joints.values():
        j["height"] = height[j["name"]]
        j["top"] = j["height"] - cfg.pin_out - cfg.magnet_proud
        j["seats"] = []
    for t, row in corners:
        x, nrm, d = plane(t, row)
        pins = []
        for q, (j, r) in zip(x, row):
            a = j["axis"]
            e = _tile_points(t, j, r, j["height"], cfg)[1]
            pins.append(dict(x=q, axis=a, joint=j["name"]))
            j["seats"].append(dict(tile=t.id, e=e, r=r, end=q - a * cfg.pin_out))
        tiles[t.id] = dict(nrm=nrm, d=d, pins=pins)
    return Plan(tiles, joints, cfg)


def _frame(axis):
    e1 = G._unit(np.cross(axis, [0.3, 0.5, 0.81]))
    return e1, np.cross(axis, e1)


def _ring(c, axis, r, seg=SEG):
    e1, e2 = _frame(axis)
    th = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    return c + r * (np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2))


def tube(c0, axis, h, r_out, r_in=0.0, seg=SEG):
    """A cylinder from c0 along the axis, with a through hole if r_in > 0."""
    c1 = c0 + axis * h
    if r_in > 0:
        return _shell_between(_ring(c0, axis, r_out, seg), _ring(c1, axis, r_out, seg),
                                 _ring(c0, axis, r_in, seg), _ring(c1, axis, r_in, seg))
    return _shell_between(_ring(c0, axis, r_out, seg), _ring(c1, axis, r_out, seg), bot_ctr=c0, top_ctr=c1)


def merge(parts):
    verts, tris, off = [], [], 0
    for v, t in parts:
        verts.append(v)
        tris.append(t + off)
        off += len(v)
    return np.vstack(verts), np.concatenate(tris)


def label_rows(j):
    """What a plate says. A strut's top row is the hub the top of the label points at."""
    return ("H", f"{j['hub']:02d}") if j["kind"] == "hub" else (f"{j['hubs'][1]:02d}", f"{j['hubs'][0]:02d}")


def _gap_circle(r0, c1, r1, c2, r2):
    """The circle in the gap between two lobes, touching both and the plate's middle (radius r0 at the origin)."""
    A = 2 * np.array([c1, c2])
    u = np.linalg.solve(A, [c1 @ c1 - r1 ** 2 + r0 ** 2, c2 @ c2 - r2 ** 2 + r0 ** 2])
    v = np.linalg.solve(A, [-2 * (r1 - r0), -2 * (r2 - r0)])
    roots = np.roots([v @ v - 1, 2 * (u @ v - r0), u @ u - r0 ** 2])
    rho = min(float(x.real) for x in roots if abs(x.imag) < 1e-9 and x.real > 0 and (u + x.real * v) @ (c1 + c2) > 0)
    return u + rho * v, rho


def _arc(c, r, a0, a1, ccw):
    """Points on an arc from angle a0 to a1, leaving out the end."""
    sweep = (a1 - a0) % (2 * math.pi) if ccw else -((a0 - a1) % (2 * math.pi))
    n = max(4, math.ceil(abs(sweep) / (2 * math.pi / SEG)))
    th = a0 + sweep * np.arange(n) / n
    return c + r * np.stack([np.cos(th), np.sin(th)], 1)


def plate_outline(j, r0):
    """Lobe arcs joined by round gaps, so the whole edge is smooth. Also returns the gap circles."""
    a = j["axis"]
    e1, e2 = _frame(a)
    cs = [np.array([s["e"] @ e1, s["e"] @ e2]) * s["r"] for s in j["seats"]]
    cs.sort(key=lambda c: math.atan2(c[1], c[0]))
    gaps = [_gap_circle(r0, cs[i], LOBE_R, cs[(i + 1) % len(cs)], LOBE_R) for i in range(len(cs))]

    def ang(p, q):
        return math.atan2(q[1] - p[1], q[0] - p[0])

    arcs = []
    for i, c in enumerate(cs):
        before, after = gaps[i - 1][0], gaps[i][0]
        arcs.append(_arc(c, LOBE_R, ang(c, before), ang(c, after), True))
        nxt = cs[(i + 1) % len(cs)]
        arcs.append(_arc(after, gaps[i][1], ang(after, c), ang(after, nxt), False))
    return np.vstack(arcs), cs, gaps


def plate_solid(j, bot, cfg, r0, r_in):
    """The plate as one solid: smooth outline, middle hole, magnet recesses, label. x, y run along _frame(axis)."""
    a = j["axis"]
    e1, e2 = _frame(a)
    pts, zs, tris = [], [], []

    def loop(xy, z):
        start = sum(len(p) for p in pts)
        pts.append(np.asarray(xy, dtype=float))
        zs.append(np.full(len(xy), z))
        return np.arange(start, start + len(xy))

    def clip(ids, xy, hole_loops):
        """The digits share many straight lines, which the bridging can trip over, so triangulate with
        each point nudged a hair, trying the holes in a different order if need be. The triangles
        still join the true points."""
        for seed in range(20):
            rng = np.random.default_rng(seed)
            nudge = lambda p: p + rng.uniform(-1e-3, 1e-3, np.shape(p))
            try:
                order = rng.permutation(len(hole_loops))
                return G._earclip(ids, nudge(xy), [(hole_loops[k][0], nudge(hole_loops[k][1])) for k in order])
            except RuntimeError:
                pass
        raise RuntimeError("could not triangulate a plate")

    def wall(lo, hi):
        """Between two copies of a loop that runs with the empty side on its left."""
        k1 = np.roll(np.arange(len(lo)), -1)
        return np.stack([lo, hi[k1], lo[k1]], 1), np.stack([lo, hi, hi[k1]], 1)

    th = np.linspace(0, 2 * math.pi, SEG, endpoint=False)
    circle = np.stack([np.cos(th), np.sin(th)], 1)
    outline, cs, _ = plate_outline(j, r0)
    t, rec_floor = cfg.plate_t, cfg.plate_t - (cfg.magnet_t + SHIM_T - cfg.magnet_proud)

    out_b, out_t = loop(outline, 0.0), loop(outline, t)
    w = wall(out_b, out_t)
    tris.extend([w[0][:, [0, 2, 1]], w[1][:, [0, 2, 1]]])       # outside faces out
    in_xy = circle * r_in
    in_b, in_t = loop(in_xy, 0.0), loop(in_xy, t)
    tris.extend(wall(in_b, in_t))
    tris.append(clip(out_b, outline, [(in_b, in_xy)])[:, [0, 2, 1]])    # underside

    holes = [(in_t, in_xy)]
    for c in cs:
        xy = c + circle * cfg.magnet_recess_d / 2
        r_f, r_t = loop(xy, rec_floor), loop(xy, t)
        tris.extend(wall(r_f, r_t))
        tris.append(clip(r_f, xy, []))
        holes.append((r_t, xy))
    tris.append(clip(out_t, outline, holes))

    xy, z = np.vstack(pts), np.concatenate(zs)
    return bot + np.outer(xy[:, 0], e1) + np.outer(xy[:, 1], e2) + np.outer(z, a), np.concatenate(tris)


def _arrays(m):
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3].astype(float), np.asarray(mesh.tri_verts).astype(np.int64)


def _box(lo, hi):
    return Manifold.cube((np.array(hi) - np.array(lo)).tolist()).translate(list(lo))


def _clamp_frame(up, ax):
    side = np.cross(up, ax)                                  # right-handed: a mirrored frame would carve the number backwards
    return np.column_stack([ax, side, up])                   # local x along the strut, y across, z along the stalk


def stalk_mesh(j, cfg):
    """The stalk in its local frame (z along the stalk axis, from the strut's axis): head at z = 12 + support length."""
    a, mid, ax = j["axis"], j["origin"], j["strut_dir"]
    head = j["height"] - cfg.pin_out - cfg.magnet_proud - cfg.plate_t - WASHER
    start = mid + a * (CLAMP_R - 2.0)
    h = head - float(start @ a)
    z_head = (CLAMP_R - 2.0) + h
    g = CLAMP_GAP / 2
    block = _box([-BLOCK_L, -BLOCK_W, g], [BLOCK_L, BLOCK_W, STALK_BLOCK])
    slab = _box([-BLOCK_L, -BLOCK_W, STALK_BLOCK - 0.01], [BLOCK_L, BLOCK_W, STALK_BLOCK])
    disc = Manifold.cylinder(0.01, STALK_R, STALK_R, 64).translate([0, 0, STALK_BLOCK + FLARE_H])
    flare = Manifold.batch_hull([slab, disc])
    stem = Manifold.cylinder(z_head - (STALK_BLOCK + FLARE_H), STALK_R, STALK_R, 64).translate([0, 0, STALK_BLOCK + FLARE_H])
    m = Manifold.batch_boolean([block, flare, stem], OpType.Add)
    groove = Manifold.cylinder(2 * BLOCK_L + 2, TUBE_D / 2 + 0.1, TUBE_D / 2 + 0.1, 96).rotate([0, 90, 0]).translate([-BLOCK_L - 1, 0, 0])
    cuts = [groove,
            Manifold.cylinder(PIN_UP + 1.6, PIN_HOLE / 2, PIN_HOLE / 2, 32).translate([0, 0, TUBE_D / 2 - 1.0]),
            Manifold.cylinder(PILOT_DEPTH + 1, PILOT_D / 2, PILOT_D / 2, 48).translate([0, 0, z_head - PILOT_DEPTH]),
            # a 45 degree point at the pilot's blind end: printed head down it is the hole's roof, not a flat bridge
            Manifold.cylinder(PILOT_D / 2 + 0.01, 0.0, PILOT_D / 2, 48).translate([0, 0, z_head - PILOT_DEPTH - PILOT_D / 2])]
    for y in (BOLT_X, -BOLT_X):
        cuts.append(Manifold.cylinder(M3_DEPTH + 1, M3_PILOT / 2, M3_PILOT / 2, 24).translate([0, y, g - 1]))
    m = m - Manifold.batch_boolean(cuts, OpType.Add)
    # the joint's number V-carved up the stem's side, facing along the strut, reading from the clamp toward the head
    w, d, gh = STALK_V
    z0, z1 = STALK_BLOCK + FLARE_H, z_head
    zc = (z0 + z1) / 2
    def on_stem(x, y):                                       # text x -> up the stem, text y -> round it (to the left)
        th = -y / STALK_R
        return np.array([STALK_R * math.cos(th), STALK_R * math.sin(th), zc + x])
    def into_stem(x, y):
        th = -y / STALK_R
        return -np.array([math.cos(th), math.sin(th), 0.0])
    m = m - _vcarve(_text_segs(stalk_label(j), gh / 7.0), on_stem, into_stem, w, d, step=0.8)
    M = np.column_stack([_clamp_frame(a, ax), mid])
    v, f = _arrays(m.transform(M))
    return v, f, h


def _vcarve(segs, place, inward, w, d, extra=0.5, step=None):
    """V-grooves along 2D segments. place(x, y) -> the surface point, inward(x, y) -> unit normal into the material.
    Curved surfaces: give step, and each segment is cut into pieces that short, so the depth follows the surface."""
    r_out = (w / 2) * (d + extra) / d
    ang = np.linspace(0, 2 * math.pi, 14, endpoint=False)
    hulls = []
    for p, q in segs:
        p, q = np.asarray(p, float), np.asarray(q, float)
        n = 1 if step is None else max(1, math.ceil(np.linalg.norm(q - p) / step))
        for k in range(n):
            pts = []
            for t in (k / n, (k + 1) / n):
                x, y = p + (q - p) * t
                s0, nn = place(x, y), inward(x, y)
                e1, e2 = _frame(nn)
                pts.append(s0 + nn * d)
                for c in ang:
                    pts.append(s0 - nn * extra + r_out * (math.cos(c) * e1 + math.sin(c) * e2))
            hulls.append(Manifold.hull_points(np.array(pts)))
    return Manifold.batch_boolean(hulls, OpType.Add)


def _text_segs(text, scale, centre=(0.0, 0.0)):
    return [((a[0] * scale + centre[0], a[1] * scale + centre[1]), (b[0] * scale + centre[0], b[1] * scale + centre[1]))
            for a, b in SH.stroke_segments(text, arrow=False)]


def plate_mesh(j, cfg):
    """The plate with its number V-carved into the top face: one row above the middle hole, one below, the top of
    the label pointing along label_dir (which sets which way round the plate goes), as before."""
    a = j["axis"]
    centre = j["origin"] + a * (j["height"] - j["origin"] @ a)
    bot = centre - a * (cfg.pin_out + cfg.magnet_proud + cfg.plate_t)
    middle = POLAR_CENTRE_R if j["polar"] else CENTRE_R
    hole = (AXLE_CLEAR if j["polar"] else SCREW_HOLE) / 2
    v, f = plate_solid(j, bot, cfg, middle, hole)
    m = Manifold(Mesh(vert_properties=np.asarray(v, np.float32), tri_verts=np.asarray(f, np.uint32)))
    w, d, gh = PLATE_V
    sc = gh / 7.0
    e1, e2 = _frame(a)
    dd = j.get("label_dir", e2)
    up = np.array([dd @ e1, dd @ e2]); up /= np.linalg.norm(up)
    right = np.array([up[1], -up[0]])
    y0 = max(hole + 0.5, LABEL_HEAD_R) + 0.5 + w / 2 + gh / 2       # row centres, clear of the hole and the screw head
    segs = []
    for text, yc in zip(label_rows(j), (y0, -y0)):
        for p, q in _text_segs(text, sc, (0.0, yc)):
            segs.append((p[0] * right + p[1] * up, q[0] * right + q[1] * up))
    top = bot + a * cfg.plate_t
    cut = _vcarve(segs, lambda x, y: top + x * e1 + y * e2, lambda x, y: -a, w, d)
    return _arrays(m - cut)


def stalk_label(j):
    hs = sorted(j["hubs"])
    return f"{hs[0]:02d}-{hs[1]:02d}"


def cap_mesh():
    """The clamp cap in print position: flat bottom on the bed, the strut's groove facing up."""
    g = CLAMP_GAP / 2
    m = _box([-BLOCK_L, -BLOCK_W, 0], [BLOCK_L, BLOCK_W, CAP_DEPTH - g])
    top = CAP_DEPTH                                          # where the strut's axis sits above the bed
    below = PIN_L - TUBE_D - PIN_UP
    cuts = [Manifold.cylinder(2 * BLOCK_L + 2, TUBE_D / 2 + 0.1, TUBE_D / 2 + 0.1, 96).rotate([0, 90, 0]).translate([-BLOCK_L - 1, 0, top]),
            Manifold.cylinder(below + 1.6, PIN_HOLE / 2, PIN_HOLE / 2, 32).translate([0, 0, top - TUBE_D / 2 + 1.0 - (below + 1.6)])]
    for y in (BOLT_X, -BOLT_X):
        cuts.append(Manifold.cylinder(CAP_DEPTH + 2, M3_CLEAR / 2, M3_CLEAR / 2, 24).translate([0, y, -1]))
    return _arrays(m - Manifold.batch_boolean(cuts, OpType.Add))


def collar_parts():
    """Hides the south-pole hole. Lies flat on the bed."""
    return [tube(np.zeros(3), np.array([0, 0, 1.0]), COLLAR_H, COLLAR_R, COLLAR_BORE / 2)]


def spacer_parts(j, cfg):
    """Tube between the lid on a hub's top face and the plate. The printed polar hubs have the same top."""
    a = j["axis"]
    hub_top = hub_radius(cfg) + HUB_TOP + HUB_LID_T
    bottom = j["height"] - cfg.pin_out - cfg.magnet_proud - cfg.plate_t - WASHER
    r_out, hole = (POLAR_SPACER_R, AXLE_CLEAR / 2) if j["polar"] else (SPACER_R, SCREW_HOLE / 2)
    return [tube(a * hub_top, a, bottom - hub_top, r_out, hole)], bottom - hub_top


def to_print(verts, axis):
    """Axis up, lowest point on the bed, centred."""
    e1, e2 = _frame(axis)
    v = verts @ np.array([e1, e2, axis]).T
    v[:, 2] -= v[:, 2].min()
    v[:, :2] -= (v[:, :2].max(0) + v[:, :2].min(0)) / 2
    return v


def set_label_dirs(plan, cfg):
    """Each plate's label points along a strut, or a line between two tiles at a hub."""
    hubs = G.frame_hubs(cfg)
    hub_r = hub_radius(cfg)
    lay2 = G.Layout(G.Config(frequency=cfg.frame_frequency, rotate_deg=cfg.rotate_deg))
    nbrs = {}
    for t in lay2.tiles:
        for i in range(3):
            a, b = t.gids[i], t.gids[(i + 1) % 3]
            nbrs.setdefault(a, set()).add(b)
            nbrs.setdefault(b, set()).add(a)
    for j in plan.joints.values():
        if j["kind"] == "strut":
            j["points_to"] = j["hubs"][1]
        else:
            j["points_to"] = min(nbrs[j["hub"]])
        target = hubs[j["points_to"]] * hub_r
        j["label_dir"] = G._unit(_proj(target - j["origin"], j["axis"]))


def write_joints(plan: Plan, cfg: G.Config, names, out_dir: str, say=print):
    """Plate and stalk (strut joints) or plate and spacer (hub joints) for each named joint, plus the parts that
    are the same everywhere (clamp cap, south collar, magnet shim) and an index of what goes where."""
    set_label_dirs(plan, cfg)
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for name in names:
        j = plan.joints[name]
        a = j["axis"]
        v, f = plate_mesh(j, cfg)
        G.write_stl(os.path.join(out_dir, f"plate_{name}.stl"), to_print(v, a), f, f"globe plate {name}")
        if j["kind"] == "strut":
            v, f, length = stalk_mesh(j, cfg)
            support = f"stalk_{name}.stl"
            G.write_stl(os.path.join(out_dir, support), to_print(v, -a), f, f"globe stalk {name}")     # head down
        else:
            parts, length = spacer_parts(j, cfg)
            if length < 2.0:
                raise RuntimeError(f"joint {name}: only {length:.1f} mm between the hub and the plate")
            support = f"spacer_{name}.stl"
            v, f = merge(parts)
            G.write_stl(os.path.join(out_dir, support), to_print(v, a), f, f"globe spacer {name}")
        lat, lon, _ = G.unit_to_geodetic(G._unit(j["origin"] + a * j["height"])[None], cfg)
        rows.append(dict(joint=name, kind=j["kind"], lat=round(float(lat[0]), 2), lon=round(float(lon[0]), 2),
                         tiles=" ".join(s["tile"] for s in j["seats"]), magnets=len(j["seats"]),
                         support_length_mm=round(length, 1), label_points_at_hub=j["points_to"],
                         clamp_from_hub_mm=round(j.get("from_hub", 0.0), 1), from_hub=j["hubs"][0],
                         plate=f"plate_{name}.stl", support=support))
    v, f = merge(collar_parts())
    G.write_stl(os.path.join(out_dir, "south_collar.stl"), v, f, "globe south collar")
    v, f = cap_mesh()
    G.write_stl(os.path.join(out_dir, "clamp_cap.stl"), to_print(v, np.array([0, 0, 1.0])), f, "globe clamp cap")   # groove up
    v, f = tube(np.zeros(3), np.array([0, 0, 1.0]), SHIM_T, 4.95, 0.0)
    G.write_stl(os.path.join(out_dir, "magnet_shim.stl"), v, f, "globe magnet shim")
    with open(os.path.join(out_dir, "joints_index.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    say(f"{len(rows)} joints, {sum(r['magnets'] for r in rows)} magnets, supports "
        f"{min(r['support_length_mm'] for r in rows)}-{max(r['support_length_mm'] for r in rows)} mm")
