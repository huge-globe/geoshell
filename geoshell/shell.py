"""Shell tiles: the terrain over a thin, smooth back, cut from the solid tile.

  * The back is a smooth surface under each tile: its radius is a triangular Bezier patch (degree DEGREE, in the
    tile's barycentric coordinates). A linear program pushes it as high as it can go while it stays at least
    SHELL_T below the terrain everywhere.
  * Corners and edges are solved first, from the global data along them only, so neighbouring tiles get exactly
    the same back along a shared edge: the seam walls match face to face, at least SEAM_D deep. Edges are curves of
    degree EDGE_DEGREE, raised to DEGREE exactly (degree elevation), so the interior gets more freedom while every
    edge stays the curve tiles printed before have.
  * Every pin pocket sits in a solid post reaching back to the solid tile's flat base, shaped like a volcano
    (45 degree sides) so it prints standing without support.
  * The tile's number and a north arrow are V-carved into the back, readable from inside the globe.
  * Written as a .3mf with the seams painted onto the back (Bambu Studio's paint_seam attribute).
"""
from __future__ import annotations

import math
import zipfile

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, Mesh, OpType
from scipy.optimize import linprog

from . import geometry as G
from . import standing as SU


SHELL_T = 4.0        # least thickness under the terrain, mm
SEAM_D = 4.0         # least depth of the seam walls below the terrain, mm
DEGREE = 10          # Bezier degree of the back's patch: more control points inside the tile, so it can follow
                     # the terrain locally (at 6 there were only 10 interior points, and one tight spot made whole
                     # corners sag: 16-04 had a lump 10.7 mm thick. 10 saves about 5% of a shell, up to 17%)
EDGE_DEGREE = 6      # the edge curves, shared with neighbours: kept at 6, the degree the first tiles printed with
CORNER_R = 20.0      # a corner sits SEAM_D below the lowest terrain within this radius of it
CELL = 1.5           # terrain samples for the fit: the lowest point in each cell this size
POST_WALL = 3.0      # posts: this much round each pin pocket
VWIDTH = 1.2         # V-carved tile number: groove width at the back's surface, mm
VDEPTH = 0.35        # and its depth along the stroke's centre line (sides 30 deg from the surface: with the back
                     # facing up to 15 deg down, a groove's upper side stays within 45 deg of vertical)
DEBOSS = VDEPTH      # the fins' clearance round the lettering is sized from this
INTO = 40.0          # fins and tabs start this far inside the solid tile, then get trimmed
OUT_R = 150.0        # the trimming solids reach this far above the sphere
CLEAN_TOL = 0.001    # mm: before writing, collapse edges shorter than this (see pair._clean)
SPACING_MM = 0.1     # mesh spacing for tiles: finer than the 30" data (about 0.12 mm on a 1.5 m globe)
ENFORCE, BLOCK = "4", "8"   # Bambu Studio's paint_seam codes for a whole triangle


def multi_index(d):
    return [(i, j, d - i - j) for i in range(d, -1, -1) for j in range(d - i, -1, -1)]


def bernstein(L, d):
    """Triangular Bernstein basis at barycentric points L (N, 3) -> (N, K)."""
    idx = multi_index(d)
    out = np.empty((len(L), len(idx)))
    f = math.factorial
    for k, (i, j, l) in enumerate(idx):
        out[:, k] = f(d) / (f(i) * f(j) * f(l)) * L[:, 0] ** i * L[:, 1] ** j * L[:, 2] ** l
    return out


def bary(U, corners):
    """Barycentric coordinates of directions U in the flat triangle through the three corners."""
    W = np.linalg.solve(corners.T, np.atleast_2d(U).T).T
    return W / W.sum(1, keepdims=True)


def elevate(c, d):
    """Bezier control values of a curve, rewritten at a higher degree d: exactly the same curve."""
    c = np.asarray(c, float)
    while len(c) - 1 < d:
        n = len(c)                                  # raising degree n - 1 to n
        i = np.arange(1, n)
        c = np.concatenate([c[:1], (i / n) * c[i - 1] + (1 - i / n) * c[i], c[-1:]])
    return c


def bern1(s, d):
    f = math.factorial
    return np.stack([f(d) / (f(k) * f(d - k)) * (1 - s) ** (d - k) * s ** k for k in range(d + 1)], axis=1)


def _lp_max(A, b, n, lo=None):
    """max sum(x) s.t. A x <= b, with a slack per row (heavily penalised) so it never fails."""
    m = len(b)
    c = np.concatenate([-np.ones(n), 1e4 * np.ones(m)])
    A2 = np.hstack([A, -np.eye(m)]) if m < 4000 else None
    if A2 is None:
        from scipy.sparse import hstack, identity, csr_matrix
        A2 = hstack([csr_matrix(A), -identity(m)]).tocsr()
    bounds = [(lo, None)] * n + [(0, None)] * m
    r = linprog(c, A_ub=A2, b_ub=b, bounds=bounds, method="highs")
    if r.status != 0:
        raise RuntimeError(f"back fit failed: {r.message}")
    return r.x[:n], float(r.x[n:].max(initial=0.0))


class Back:
    """Solves corners and edges from the global data (so neighbours agree), then each tile's interior."""

    def __init__(self, cfg, glob, d=EDGE_DEGREE):
        self.cfg, self.glob, self.d = cfg, glob, d
        self.corners, self.edges = {}, {}

    def _r(self, U):
        return G.surface_radius(G._unit(U), self.cfg, self.glob)

    def corner(self, P):
        key = tuple(np.round(P, 9))
        if key not in self.corners:
            e1 = G._unit(np.cross(P, [0.3, 0.5, 0.8])); e2 = np.cross(P, e1)
            g = np.arange(-CORNER_R, CORNER_R + 0.01, 0.5)
            X, Y = np.meshgrid(g, g); keep = X ** 2 + Y ** 2 <= CORNER_R ** 2
            pts = P + (X[keep][:, None] * e1 + Y[keep][:, None] * e2) / self.cfg.a
            self.corners[key] = float(self._r(pts).min()) - SEAM_D
        return self.corners[key]

    def edge(self, P, Q):
        """Control values along edge P->Q (d+1 of them, ends included)."""
        flip = tuple(np.round(P, 9)) > tuple(np.round(Q, 9))
        if flip:
            P, Q = Q, P
        key = (tuple(np.round(P, 9)), tuple(np.round(Q, 9)))
        if key not in self.edges:
            d = self.d
            cP, cQ = self.corner(P), self.corner(Q)
            L = np.linalg.norm(P - Q) * self.cfg.a
            s = np.linspace(0, 1, max(50, int(L / 0.5)))
            line = G._unit(np.outer(1 - s, P) + np.outer(s, Q))
            w = G._unit(np.cross(P, Q))
            band = max(self.cfg.seam_band_mm, 3.0)
            offs = np.linspace(-band, band, 9) / self.cfg.a
            r = np.min([self._r(line + o * w) for o in offs], axis=0)
            B = bern1(s, d)
            A = B[:, 1:d]
            rhs = r - SEAM_D - B[:, 0] * cP - B[:, d] * cQ
            x, slack = _lp_max(A, rhs, d - 1)
            self.edges[key] = (np.concatenate([[cP], x, [cQ]]), slack)
        ctrl, slack = self.edges[key]
        return (ctrl[::-1] if flip else ctrl), slack

    def tile(self, corners, top):
        """Control values (degree DEGREE) for one tile, given its terrain points `top` (globe mm)."""
        d = DEGREE
        idx = multi_index(d)
        ctrl = np.full(len(idx), np.nan)
        slacks = []
        for a in range(3):                                  # the three edges: exponent of the third corner is 0
            b = (a + 1) % 3
            ev, sl = self.edge(corners[a], corners[b])
            ev = elevate(ev, d)                             # the same curve, written at the patch's degree
            slacks.append(sl)
            for k in range(d + 1):                          # k steps from corner a towards b
                e = [0, 0, 0]; e[a] = d - k; e[b] = k
                ctrl[idx.index(tuple(e))] = ev[k]
        free = np.isnan(ctrl)
        # terrain samples: the lowest point in each small cell
        r = np.linalg.norm(top, axis=1)
        Lb = bary(top / r[:, None], corners)
        edge_len = np.linalg.norm(corners[0] - corners[1]) * self.cfg.a
        q = np.floor(Lb[:, :2] * edge_len / CELL).astype(np.int64)
        key = q[:, 0] * 1_000_003 + q[:, 1]
        order = np.lexsort((r, key))
        first = order[np.r_[True, key[order][1:] != key[order][:-1]]]
        Bm = bernstein(Lb[first], d)
        rhs = r[first] - SHELL_T - Bm[:, ~free] @ ctrl[~free]
        if free.any():
            x, sl = _lp_max(Bm[:, free], rhs, int(free.sum()))
            ctrl[free] = x
        else:
            sl = float(np.maximum(-rhs, 0).max(initial=0.0))
        thin = float((r[first] - Bm @ ctrl).min())
        return ctrl, dict(edge_slack_mm=round(max(slacks), 2), thinnest_mm=round(thin, 2), samples=len(first))


def region(corners, ctrl, d, delta, cfg, n=120, grow=1.15):
    """Solid between the back (raised by delta) and OUT_R above the sphere, over the tile and a margin."""
    tri = CrossSection([[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]])
    prism = Manifold.extrude(tri, 1.0).refine(n)
    c3 = 1.0 / 3.0

    def warp(P):
        P = np.asarray(P, float)
        L = np.column_stack([1 - P[:, 0] - P[:, 1], P[:, 0], P[:, 1]])
        L = (L - c3) * grow + c3
        U = G._unit(L @ corners)
        r0 = bernstein(L, d) @ ctrl + delta
        r = r0 + P[:, 2] * (cfg.a + OUT_R - r0)
        return U * r[:, None]
    return prism.warp_batch(warp).as_original()


def _posts(pins, A, Rp, sweep=30.0):
    """Pin posts (standing frame) shaped like a volcano: a 45 degree cone round each pin's axis, Rp at the pocket's
    mouth on the old flat base and widening toward the shell. Then swept down and in toward the shell at 45 degrees
    in the real vertical (the hull of the cone and its moved copy), so the underside never overhangs more than
    45 degrees, whatever the axis' tilt, and every post grows from the shell below it instead of starting in
    mid-air. (Round posts printed with stringy, sagging undersides.)"""
    down = np.array([0.0, 0.0, -1.0])
    out = []
    for x, axis in pins:
        p = A[:, :3] @ x + A[:, 3]
        a = G._unit(A[:, :3] @ axis)                          # into the tile, from the pocket's mouth
        h = a - (a @ down) * down
        h = h / np.linalg.norm(h)                             # level, toward the shell
        cone = Manifold.cylinder(41.0, Rp - 1.0, Rp + 40.0, 64)    # from 1 mm outside the base to 40 mm in
        cone = cone.transform(np.column_stack([np.eye(3), [0, 0, -1.0]]))
        upp = G._unit(np.cross(a, np.cross(down, a))) if abs(a @ down) < 0.99 else np.array([1.0, 0, 0])
        side = np.cross(upp, a)
        cone = cone.transform(np.column_stack([side, upp, a, p]))
        out.append(Manifold.batch_hull([cone, cone.translate(((h + down) * sweep).tolist())]))
    return out


# The stroke font for the tile numbers: each glyph is polylines on a 4 x 7 box (stroke ends are rounded).
STROKE = 1.0
GLYPHS = {
    "0": [[(1, 0), (3, 0), (4, 1), (4, 6), (3, 7), (1, 7), (0, 6), (0, 1), (1, 0)]],
    "1": [[(0.8, 5.6), (2, 7), (2, 0)], [(0.8, 0), (3.2, 0)]],
    "2": [[(0, 6), (1, 7), (3, 7), (4, 6), (4, 4.6), (0, 0), (4, 0)]],
    "3": [[(0, 6), (1, 7), (3, 7), (4, 6), (4, 4.6), (3, 3.6), (1.6, 3.6)], [(3, 3.6), (4, 2.6), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "4": [[(3, 0), (3, 7), (0, 2), (4, 2)]],
    "5": [[(4, 7), (0, 7), (0, 4), (3, 4), (4, 3), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "6": [[(3.6, 7), (1, 7), (0, 6), (0, 1), (1, 0), (3, 0), (4, 1), (4, 3), (3, 4), (0, 4)]],
    "7": [[(0, 7), (4, 7), (1.5, 0)]],
    "8": [[(1, 3.6), (0, 4.6), (0, 6), (1, 7), (3, 7), (4, 6), (4, 4.6), (3, 3.6), (1, 3.6), (0, 2.6), (0, 1), (1, 0),
           (3, 0), (4, 1), (4, 2.6), (3, 3.6)]],
    "9": [[(0.4, 0), (3, 0), (4, 1), (4, 6), (3, 7), (1, 7), (0, 6), (0, 4), (1, 3), (4, 3)]],
    "-": [[(0.8, 3.5), (3.2, 3.5)]],
    "H": [[(0, 0), (0, 7)], [(4, 0), (4, 7)], [(0, 3.5), (4, 3.5)]],
}
ARROW = [[(0.0, 5.0), (0.0, 10.5)], [(-2.0, 8.5), (0.0, 10.5), (2.0, 8.5)]]    # the north arrow, as strokes


def stroke_segments(code, pitch=6.0, arrow=True, at=(0.0, 0.0)):
    """The code (and the north arrow above it) as straight segments, centred on `at` (default the origin), 7 mm tall."""
    segs = []
    x0 = -(len(code) * pitch - (pitch - 4.0)) / 2
    for k, ch in enumerate(code):
        for line in GLYPHS[ch]:
            pts = [(x0 + k * pitch + p[0], p[1] - 3.5) for p in line]
            segs += list(zip(pts[:-1], pts[1:]))
    if arrow:
        for line in ARROW:
            segs += list(zip(line[:-1], line[1:]))
    if at[0] or at[1]:
        segs = [((a[0] + at[0], a[1] + at[1]), (b[0] + at[0], b[1] + at[1])) for a, b in segs]
    return segs


def _text_clearance(tid, corners, ctrl, d, cfg, widen=0.0, at=(0.0, 0.0)):
    """The tile number and north arrow, widened, as a prism from DEBOSS under the back to 10 mm out into the
    hollow (globe frame): the room the fins keep clear of the lettering. The back is sampled under the lettering,
    as it curves, so the floor is below it everywhere."""
    u = G._unit(corners.sum(0))
    north = np.array([0, 0, 1.0]) - u[2] * u
    if np.linalg.norm(north) < 1e-6:
        north = np.cross(u, [1.0, 0, 0])
    N = G._unit(north)
    X = np.cross(u, N)                                       # right, seen from inside looking out
    dots = lambda p: CrossSection.circle(VWIDTH / 2, 16).translate(list(p))
    cs = CrossSection.batch_boolean([CrossSection.batch_hull([dots(a), dots(b)]) for a, b in stroke_segments(tid, at=at)],
                                    OpType.Add)
    if widen:
        cs = cs.offset(widen, CrossSection.JoinType.Round) if hasattr(CrossSection, "JoinType") else cs.offset(widen)
    # the back's height along u under the lettering (and a margin round it)
    g = np.linspace(-20.0, 20.0, 21)
    gx, gy = np.meshgrid(g + at[0], g + at[1])
    P = np.outer(gx.ravel(), X) + np.outer(gy.ravel(), N) + u * cfg.a
    U = P / np.linalg.norm(P, axis=1)[:, None]
    r = bernstein(bary(U, corners), d) @ ctrl
    along = np.asarray(r).ravel() * (U @ u)                  # how far out along u the back is at each sample
    r_floor = float(along.max()) + DEBOSS                    # at least DEBOSS into the shell everywhere
    M = np.column_stack([X, N, -u, u * r_floor])
    return Manifold.extrude(cs, 10.0).transform(M)


def _vcarve(tid, corners, ctrl, d, cfg, extra=0.6, at=(0.0, 0.0)):
    """The V-carved tile number and north arrow, as the solid to cut from the shell (globe frame).

    Each segment is the hull of its centre line VDEPTH below the back and the stroke's outline at the surface, carried
    on outward (into the hollow) by `extra` so the groove opens cleanly. The back's position under every point comes
    from a quadratic fit to the back sampled under the lettering, so the depth is the same all along a stroke."""
    u = G._unit(corners.sum(0))
    north = np.array([0, 0, 1.0]) - u[2] * u
    if np.linalg.norm(north) < 1e-6:
        north = np.cross(u, [1.0, 0, 0])
    N = G._unit(north)
    X = np.cross(u, N)                                       # right, seen from inside looking out
    g = np.linspace(-20.0, 20.0, 17)
    gx, gy = np.meshgrid(g + at[0], g + at[1])
    Pq = np.outer(gx.ravel(), X) + np.outer(gy.ravel(), N) + u * cfg.a
    U = Pq / np.linalg.norm(Pq, axis=1)[:, None]
    r = np.asarray(bernstein(bary(U, corners), d) @ ctrl).ravel()
    B = U * r[:, None]                                       # back points
    bx, by, bs = B @ X, B @ N, B @ u
    F = lambda x, y: np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])
    coef = np.linalg.lstsq(F(bx, by), bs, rcond=None)[0]
    surf = lambda x, y: float((F(np.array([x]), np.array([y])) @ coef).ravel()[0])
    half = VWIDTH / 2
    r_out = half * (VDEPTH + extra) / VDEPTH                 # the cone carried on outward by `extra`
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    hulls = []
    for p, q in stroke_segments(tid, at=at):
        pts = []
        for x, y in (p, q):
            s0 = surf(x, y)
            pts.append(X * x + N * y + u * (s0 + VDEPTH))      # the groove's bottom line, into the shell
            for a in ang:
                pts.append(X * (x + r_out * np.cos(a)) + N * (y + r_out * np.sin(a)) + u * (s0 - extra))
        hulls.append(Manifold.hull_points(np.array(pts)))
    return Manifold.batch_boolean(hulls, OpType.Add)


def tile_parts(tid, cfg, glob, elev, plan, back: Back, ctrl=None):
    """Solid tile, its back fit and everything needed to cut a shell from it, in the print frame.
    ctrl: use this back instead of fitting one (a light copy of a tile must have exactly its back)."""
    lay = G.Layout(cfg)
    t = lay.by_id[tid]
    if any(abs(abs(c[2]) - 1) < 1e-9 for c in t.corners):
        raise SystemExit(f"{tid} is a polar tile: not supported yet (it needs the axle hole and the polar plate)")
    n = G.grid_counts(cfg, lay)
    mesh = G.tile_mesh(t, n, cfg, elev, plan.tiles[tid])
    corners = np.array(t.corners)
    n_top = len(mesh["top"])
    top = np.asarray(mesh["verts"])[:n_top]
    ctrl, fit = back.tile(corners, top) if ctrl is None else (ctrl, None)
    # classify the tile's own triangles: terrain, seam walls, the rest
    V = np.asarray(mesh["verts"], float); F = np.asarray(mesh["tris"], np.int64)
    terrain = (F < n_top).all(1)
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-12
    radial = G._unit(V[F].mean(1))
    wall = ~terrain & (np.abs((nrm * radial).sum(1)) < 0.35)
    cls = np.where(terrain, 1, np.where(wall, 2, 0)).astype(np.uint32)
    v, T = G.print_frame(mesh, t, cfg)
    # Face ids (1 terrain, 2 seam walls) only steer how manifold3d re-triangulates flat areas. as_original gives
    # the solid its own original id, which survives every boolean: the seam painting finds the tile's faces by it.
    S = Manifold(Mesh(vert_properties=v.astype(np.float32), tri_verts=F.astype(np.uint32), face_id=cls)).as_original()
    S_id = S.original_id()
    pins = [(np.asarray(p["x"], float), np.asarray(p["axis"], float)) for p in plan.tiles[tid]["pins"]]
    return dict(tid=tid, t=t, cfg=cfg, corners=corners, ctrl=ctrl, fit=fit, S=S, S_id=S_id, T=T,
                globe_from_print=np.linalg.inv(T), pins=pins,
                solid_cm3=round(S.volume() / 1000, 1))


def standing_shell(P, wall=None):
    """Stand the solid tile up (standing.standing), then cut the shell from it in the standing frame."""
    cfg, T = P["cfg"], P["T"]
    m, R, info = SU.standing(P["S"], P["globe_from_print"], cfg, P["tid"], wall)
    Rg, tg = P["globe_from_print"][:3, :3], P["globe_from_print"][:3, 3]
    z0 = float((R @ (Rg.T @ (-tg)))[2])
    A = np.column_stack([R @ T[:3, :3], R @ T[:3, 3] - [0, 0, z0]])     # globe -> standing
    d = DEGREE
    reg = lambda delta: region(P["corners"], P["ctrl"], d, delta, cfg).transform(A)
    keep0 = reg(0.0).as_original()                          # its own id: the back gets "seam here" by it
    keep_gap = reg(-SU.GAP)
    keep_tab = reg(SU.TAB_IN)
    Rp = cfg.pocket_d / 2 + POST_WALL
    posts = [p.as_original() for p in _posts(P["pins"], A, Rp)]
    posts_gap = _posts(P["pins"], A, Rp + SU.GAP)
    text = _vcarve(P["tid"], P["corners"], P["ctrl"], d, cfg).transform(A)
    text_clear = _text_clearance(P["tid"], P["corners"], P["ctrl"], d, cfg, widen=0.6).transform(A)
    # The shell: the solid tile within the back's region or a post. The small shapes are joined first, so the big
    # tile is cut once. plain: the same without the lettering, which a pair carves once it knows where the fin goes.
    all_posts = Manifold.batch_boolean(posts, OpType.Add)
    K, plain = m ^ ((keep0 - text) + all_posts), m ^ (keep0 + all_posts)
    P.update(m=m, R=R, A=A, keep0=keep0, keep_gap=keep_gap, keep_tab=keep_tab, posts=posts, posts_gap=posts_gap,
             text_clear=text_clear ^ reg(-SU.GAP - 0.5), K=K, plain=plain, all_posts=all_posts, stand_info=info,
             ids=dict(back=keep0.original_id(), posts=[p.original_id() for p in posts]))
    return P


def trim_supports(parts, tiles):
    """Fins stop GAP short of each shell's back and clear its posts and text; tabs reach TAB_IN into it."""
    cut_fin = Manifold.batch_boolean([P["keep_gap"] for P in tiles] + [q for P in tiles for q in P["posts_gap"]]
                                     + [P["text_clear"] for P in tiles], OpType.Add)
    cut_tab = Manifold.batch_boolean([P["keep_tab"] for P in tiles] + [P["text_clear"] for P in tiles], OpType.Add)
    fins = [f - cut_fin for f in parts["fins"]]
    tabs = [t - cut_tab for t in parts["tabs"]]
    # Guard: a tab (the small nub from a tile to its fin) must reach the fin as trimmed. One that misses it sticks
    # out of its tile into thin air and prints as a floating rectangle (00-15 + 16-06, 2026-12-12). Never write one.
    all_fins = Manifold.batch_boolean([f for f in fins if not f.is_empty()], OpType.Add)
    loose = [round(t.bounding_box()[5] - TAB_HALF_Z, 1) for t in tabs if not t.is_empty() and (t ^ all_fins).is_empty()]
    if loose:
        raise SystemExit(f"tabs not touching a fin at heights {loose} mm: they would print as floating rectangles")
    pads = [_no_slivers(p - cut_tab) for p in parts.get("pads", []) + parts.get("corner_pads", [])]
    return Manifold.batch_boolean([x for x in fins + tabs + pads if not x.is_empty()], OpType.Add)


TAB_HALF_Z = 0.75     # half a tab's height (standing.TAB / 2), for reporting where a loose tab is
PAD_MIN_W = 4.0      # pad parts narrower than this are dropped: a trimmed disc left a tapering tail that curled up


def _no_slivers(pad: Manifold) -> Manifold:
    """A flat pad on the plate, less any part narrower than PAD_MIN_W (a 2D opening, which can only remove)."""
    if pad.is_empty():
        return pad
    bb = pad.bounding_box()
    r = PAD_MIN_W / 2
    cs = pad.slice((bb[2] + bb[5]) / 2)
    opened = cs.offset(-r, JoinType.Round, circular_segments=48).offset(r, JoinType.Round, circular_segments=48)
    if opened.is_empty():
        return Manifold()
    keep = Manifold.extrude(opened, bb[5] - bb[2] + 2.0).translate([0, 0, bb[2] - 1.0])
    return pad ^ keep


def paint(out, tiles, terrain_dirs):
    """Per output triangle: '4' seam here, '8' never here, '' no preference."""
    mesh = out.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3].astype(float)
    f = np.asarray(mesh.tri_verts).astype(np.int64)
    run_idx = np.asarray(mesh.run_index); run_id = np.asarray(mesh.run_original_id)
    src = np.repeat(run_id, np.diff(run_idx) // 3)
    tri_n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    tri_n /= np.linalg.norm(tri_n, axis=1)[:, None] + 1e-12
    cent = v[f].mean(1)
    code = np.full(len(f), "", dtype=object)
    enforce_ids = {P["ids"]["back"] for P in tiles} | {i for P in tiles for i in P["ids"]["posts"]}
    # The solid tile's own faces (terrain, seam walls, the post ends on the old base): each tile by its original id,
    # against its own terrain direction. Not by face id (simplify scrambles those), and not by the nearest tile's
    # centre (where the two tiles of a pair cross, that picks the wrong one).
    for k, P in enumerate(tiles):
        sel = src == P["S_id"]
        if sel.any() and k < len(terrain_dirs):
            dot = tri_n[sel] @ terrain_dirs[k][1]
            code[sel] = np.where(dot > -0.3, BLOCK, ENFORCE)  # terrain and seam walls never; post ends on the base: seams
    code[np.isin(src, list(enforce_ids))] = ENFORCE         # the back and the posts
    report = {P["tid"]: {lab: int(((src == P["S_id"]) & (code == c)).sum()) for lab, c in (("terrain+walls never", BLOCK), ("solid seam-here", ENFORCE))}
                    | {"back+posts seam-here": int((np.isin(src, [P["ids"]["back"]] + P["ids"]["posts"]) & (code == ENFORCE)).sum())}
                    for P in tiles}
    # everything else (the bottom fill, pocket cuts, text, fins, tabs, pads): by which way it faces,
    # relative to the nearest tile's terrain direction
    rest = code == ""
    if rest.any() and terrain_dirs:
        cen = [c for c, _ in terrain_dirs]
        near = np.argmin(np.stack([np.linalg.norm(cent[rest] - c, axis=1) for c in cen]), axis=0)
        tdir = np.stack([terrain_dirs[k][1] for k in near])
        dot = (tri_n[rest] * tdir).sum(1)
        sub = np.full(rest.sum(), "", dtype=object)
        sub[dot > 0.3] = BLOCK
        sub[dot < -0.3] = ENFORCE
        code[rest] = sub
    # faces on the plate stay unpainted: paint is applied by distance, and a blocked bottom face blocks
    # the whole outline of the first layers, which then fall back to the process default
    code[tri_n[:, 2] < -0.7] = ""
    return v, f, code, report


def write_3mf(path, v, f, code, name):
    """A plain 3MF with seam painting on its triangles (Bambu Studio's paint_seam attribute).

    Not tagged as a Bambu Studio project: a project needs plate and settings files, and without them the slicer
    crashes. Bambu Studio's command-line slicer honours the painting; the desktop app may ignore it in a file it
    didn't write (use Seam position: Nearest there). Written in chunks, so a 12-million-triangle pair doesn't
    have to fit in memory as one string, with fixed timestamps, so the same tile always gives the same file."""
    ctypes = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
              '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
              '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
              '<Default Extension="config" ContentType="text/xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>\n  <object id="1">\n'
                f'    <metadata key="name" value="{name}"/>\n    <metadata key="extruder" value="1"/>\n'
                f'    <part id="1" subtype="normal_part">\n      <metadata key="name" value="{name}"/>\n    </part>\n'
                '  </object>\n</config>\n')
    head = ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
            '<resources>\n<object id="1" type="model">\n<mesh>\n<vertices>\n')
    tail = ('</triangles>\n</mesh>\n</object>\n</resources>\n<build>\n'
            '<item objectid="1" transform="1 0 0 0 1 0 0 0 1 128 128 0" printable="1"/>\n</build>\n</model>\n')
    step = 200_000
    line = {k: '<triangle v1="%d" v2="%d" v3="%d"' + (f' paint_seam="{k}"' if k else "") + "/>\n" for k in ("", ENFORCE, BLOCK)}

    def entry(name):                                              # fixed timestamps: the same tile, the same file
        zi = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        return zi
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(entry("[Content_Types].xml"), ctypes)
        z.writestr(entry("_rels/.rels"), rels)
        z.writestr(entry("Metadata/model_settings.config"), settings)
        with z.open(entry("3D/3dmodel.model"), "w") as out:       # no ZIP64: Bambu Studio reads it as empty
            out.write(head.encode())
            for i in range(0, len(v), step):
                part = v[i:i + step]
                out.write(('<vertex x="%.4f" y="%.4f" z="%.4f"/>\n' * len(part) % tuple(part.ravel().tolist())).encode())
            out.write(b"</vertices>\n<triangles>\n")
            for i in range(0, len(f), step):
                out.write(("".join([line[k] for k in code[i:i + step]]) % tuple(f[i:i + step].ravel().tolist())).encode())
            out.write(tail.encode())
