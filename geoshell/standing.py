"""Printing a tile standing on one of its side walls.

Standing, the terrain is drawn by the outer walls of thin layers, with no contour steps on gentle slopes. A tile
stands on the seam wall (a plane through the globe's centre) that leaves the least steep terrain underside, among
walls with a decent footprint; the sphere's curvature leans the tile back toward the top. Its sideways pin pockets
get a 45 degree roof so they print without support, and fins on the hidden back brace it (single tiles).
"""
from __future__ import annotations

import numpy as np
from manifold3d import CrossSection, Manifold, OpType

from . import geometry as G


FILL = 0.35          # fill the wall's relief up to this far above the plate (the relief is 0.3)
OVERHANG_FROM = 40.0 # terrain facing down more steeply than this (degrees from vertical) counts against a wall
FOOT_MIN = 0.6       # any wall with at least this share of the biggest footprint may be chosen
POCKET_HEX = 7.9     # pin pockets: hexagon, a corner up, this far across the flats. A press fit for the 8 mm pins, no
                     # glue (2026-12-17 coupons cut from 00-14's top post at its print angle: hex 8.0 held against a
                     # magnet's pull, 8.1 let go; teardrops 8.2 and 8.3 let the pin fall out). None for the old teardrop.
PIN_LENGTH = 7.85    # the "8 x 8 mm" steel pins as measured (calipers flicker 7.8 / 7.9, 2026-12-17)
POCKET_DEPTH = PIN_LENGTH - G.Config().pin_out    # pin pockets: roof square to the pin, this far in along it, so a pin
                     # pressed home sits flat on the roof and stands out by exactly pin_out (4.0 mm): 3.85 mm
ROOF_LIFT = 0.4      # pin pockets: the flat roof sits this far above the circle's top, room for a sagging bridge
# fins and pads (shared with pair.py)
GAP = 0.3            # fins stand this far off the back, except at the tabs
FIN_T = 2.5          # fin thickness: thicker is too rigid to snap off
FIN_TOP = 3.0        # each fin stops this far below the top of the back where it stands
TAB = 1.5            # tab section, mm
TAB_EVERY = 10.0     # one tab this often up each fin
TAB_IN = 0.5         # tabs reach this far into the tile
PAD = (9.0, 0.56)    # pads on the plate: radius, thickness (thinner pads tear when peeled)
# single tiles: fins on the tile's own back
FIN_AT = (0.16, 0.39, 0.61, 0.84)   # at about these fractions along the base (an even number misses the apex pocket)
POCKET_CLEAR = 3.0   # fins stay this far, along the base, from the edge of any pin pocket
FIN_REACH = (0.4, 45.0, 85.0)    # fin foot along the plate: this fraction of its height, within these limits (mm)


def arrays(m):
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3].astype(float), np.asarray(mesh.tri_verts).astype(np.int64)


def rotation_to(a, b):
    """Rotation matrix taking unit vector a onto unit vector b."""
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (np.linalg.norm(v) ** 2))


def brace(m: Manifold, R: np.ndarray, into: float):
    """Fins for a single standing tile: on its hidden back, from the plate up, held to it by tabs.

    The fins and tabs start `into` mm inside the solid tile, past its old flat base, and are trimmed against
    the shell's curved back afterwards (shell.trim_supports). Returns the fins, tabs and pads."""
    up = np.array([0.0, 0.0, 1.0])
    nb = R @ np.array([0.0, 0.0, -1.0])                     # out of the base (it faced -z when printed flat)
    v, _ = arrays(m)
    base_d = float((v @ nb).max())
    wb = np.cross(nb, up); wb /= np.linalg.norm(wb)          # along the plate, in the base's plane
    bdir = nb - (nb @ up) * up; bdir /= np.linalg.norm(bdir) # straight out from the base, along the plate
    on = v[np.abs(v @ nb - base_d) < 0.5]                    # the base face
    xs = on @ wb
    x0, x1 = xs.min(), xs.max()

    def top(x):                                              # height of the base's edge at x
        sel = on[np.abs(xs - x) < 1.0]
        return float(sel[:, 2].max()) if len(sel) else 0.0
    # pin pockets: holes in the base, found just inside it
    Rb = rotation_to(nb, up)                                 # base level, facing up: pockets are holes in a slice
    sec = m.transform(np.column_stack([Rb, np.zeros(3)])).slice(base_d - 0.6)
    pockets = []
    for poly in sec.to_polygons():
        poly = np.asarray(poly)
        span = np.ptp(poly, axis=0)
        if 6 < span[0] < 12 and 6 < span[1] < 12:
            c3 = Rb.T @ np.append(poly.mean(0), base_d - 0.6)
            pockets.append((float(c3 @ wb), float(span.max() / 2)))
    fins, tabs, pads = [], [], []
    for f in FIN_AT:
        x = x0 + f * (x1 - x0)
        for px, pr in pockets:                               # slide clear of any pocket
            clear = pr + POCKET_CLEAR + FIN_T / 2
            if abs(x - px) < clear:
                x = px + clear * (1 if x >= px else -1)
        H = min(top(x - FIN_T / 2), top(x + FIN_T / 2)) - FIN_TOP   # the fin's outer corner stays below the edge
        if H < 10:
            continue
        L = float(np.clip(FIN_REACH[0] * H, FIN_REACH[1], FIN_REACH[2]))
        q0 = wb * x

        def P(u, z):
            # u mm out from the base (along the plate), at height z; the base leans, so follow it
            p0 = q0 + up * z
            return p0 + bdir * ((base_d - p0 @ nb) / (bdir @ nb) + u)
        pts = (P(-into, 0), P(GAP + L, 0), P(GAP, H), P(-into, H))
        tri = np.array([[(p - q0) @ bdir, p[2]] for p in pts])
        area2 = sum(tri[i - 1][0] * tri[i][1] - tri[i][0] * tri[i - 1][1] for i in range(len(tri)))
        if area2 < 0:
            tri = tri[::-1]
        M = np.column_stack([bdir, up, wb, q0])
        fins.append(Manifold.extrude(CrossSection([[tuple(t) for t in tri]]), FIN_T).translate([0, 0, -FIN_T / 2]).transform(M))
        t_in = max(TAB_IN, into)
        for z in np.arange(3.0, H - 2.0, TAB_EVERY):         # tabs: from inside the tile into the fin
            c = P(-t_in, z)
            tab = Manifold.cube([t_in + GAP + 1.0, TAB, TAB]).translate([0, -TAB / 2, -TAB / 2])
            tabs.append(tab.transform(np.column_stack([bdir, up, wb, c])))
        pads.append(Manifold.cylinder(PAD[1], PAD[0], PAD[0], 48).translate((P(GAP + L - PAD[0] * 0.6, 0)).tolist()))
    # pads behind the two bottom corners, cut off inside the tile (the shell trims them against its back)
    corner_pads = []
    for xc in (x0 + 1.0, x1 - 1.0):
        p = wb * xc + nb * (base_d - (wb * xc) @ nb)
        p[2] = 0.0
        pad = Manifold.cylinder(PAD[1], PAD[0] * 1.3, PAD[0] * 1.3, 48).translate(p.tolist())
        corner_pads.append(pad.trim_by_plane(nb.tolist(), base_d - into))
    return dict(fins=fins, tabs=tabs, pads=pads, corner_pads=corner_pads)


def teardrop_pockets(m: Manifold, R: np.ndarray) -> Manifold:
    """Standing up, the pin pockets run sideways, and the top of a round hole would have to bridge and sag
    into the pin's way. Each pocket's top rises at 45 degrees from the circle instead and stops ROOF_LIFT above
    it in a short flat roof (about 2.8 mm across): every layer prints cleanly, the bridge has room to sag, and
    little extra glue is needed. The pin still sits in the round part."""
    up = np.array([0.0, 0.0, 1.0])
    nb = R @ np.array([0.0, 0.0, -1.0])
    v, _ = arrays(m)
    base_d = float((v @ nb).max())
    Rb = rotation_to(nb, up)
    level = m.transform(np.column_stack([Rb, np.zeros(3)]))

    def centres(depth):
        out = []
        for poly in level.slice(base_d - depth).to_polygons():
            poly = np.asarray(poly); span = np.ptp(poly, axis=0)
            if 6 < span[0] < 12 and 6 < span[1] < 12:
                out.append((Rb.T @ np.append(poly.mean(0), base_d - depth), float(span.max() / 2)))
        return out
    near, deep = centres(0.6), centres(4.0)
    cuts = []
    for c0, r in near:
        if not deep:
            continue
        c1 = min(deep, key=lambda d: np.linalg.norm(d[0] - c0))[0]
        if np.linalg.norm(c1 - c0) > 6:
            continue
        axis = c0 - c1; axis /= np.linalg.norm(axis)           # out of the pocket, through its mouth
        upp = up - (up @ axis) * axis; upp /= np.linalg.norm(upp)   # "up", across the pocket
        side = np.cross(axis, upp)
        # the cap above the circle: from the two 45 degree tangent points up to the point at r * sqrt(2)
        k = r / np.sqrt(2)
        h = r + ROOF_LIFT                                           # the roof, a little above the circle's top
        xt = r * np.sqrt(2) - h                                     # where the 45 degree sides reach it
        tri = CrossSection([[(-k, k), (k, k), (xt, h), (-xt, h)]])
        # the pocket's roof: the deepest slice (below the base) where this hole still shows
        roof = 4.0
        for dd in np.arange(4.25, 14.0, 0.25):
            if any(np.linalg.norm(c[0] - (c0 - nb * (dd - 0.6))) < 3.0 for c in centres(dd)):
                roof = dd
            else:
                break
        prism = Manifold.extrude(tri, 20.0).translate([0, 0, -19.0])
        M = np.column_stack([side, upp, axis, c0 + axis * 0.7])
        cut = prism.transform(M).trim_by_plane(nb.tolist(), base_d - roof)   # stop at the roof, never deeper
        cuts.append(cut)
    if not cuts:
        return m
    # only take material out where the round pocket already is, between its mouth and its roof
    return m - Manifold.batch_boolean(cuts, OpType.Add)


def hex_pockets(m: Manifold, R: np.ndarray) -> Manifold:
    """Re-cut each pin pocket of a standing tile as a press fit: a hexagon POCKET_HEX across the flats, one corner
    up (its top faces lean 60 degrees, so it prints with no bridge), running along the pin, with a flat roof square
    to the pin POCKET_DEPTH in from the base. The six flats grip and centre the pin; the corners take the plastic it
    pushes aside. The old round pocket is filled first, so its slanted roof and its mouth leave no trace."""
    up = np.array([0.0, 0.0, 1.0])
    nb = R @ np.array([0.0, 0.0, -1.0])                         # the base's outward normal
    v, _ = arrays(m)
    base_d = float((v @ nb).max())
    Rb = rotation_to(nb, up)
    level = m.transform(np.column_stack([Rb, np.zeros(3)]))

    def centres(depth):
        out = []
        for poly in level.slice(base_d - depth).to_polygons():
            poly = np.asarray(poly); span = np.ptp(poly, axis=0)
            if 6 < span[0] < 12 and 6 < span[1] < 12:
                out.append(Rb.T @ np.append(poly.mean(0), base_d - depth))
        return out
    near, deep = centres(0.6), centres(3.6)
    inside = Manifold.cube([4000.0, 4000.0, 4000.0], True).trim_by_plane((-nb).tolist(), -base_d)    # the tile's side of its base
    fills, cuts = [], []
    R_hex = POCKET_HEX / np.sqrt(3)
    hexagon = CrossSection([[(R_hex * np.cos(np.radians(90 + 60 * k)), R_hex * np.sin(np.radians(90 + 60 * k))) for k in range(6)]])
    for c0 in near:
        if not deep:
            continue
        c1 = min(deep, key=lambda d: np.linalg.norm(d - c0))
        if np.linalg.norm(c1 - c0) > 6:
            continue
        ax = c1 - c0; ax /= np.linalg.norm(ax)                   # into the tile, along the pin
        mouth = c0 + ax * ((base_d - c0 @ nb) / (ax @ nb))        # where the pin's axis crosses the base
        upp = up - (up @ ax) * ax; upp /= np.linalg.norm(upp)
        side = np.cross(upp, ax)
        F = np.column_stack([side, upp, ax, mouth])
        fills.append(Manifold.cylinder(POCKET_DEPTH + 5.0, 5.2, 5.2, 64).translate([0, 0, -2.0]).transform(F))
        cuts.append(Manifold.extrude(hexagon, POCKET_DEPTH + 2.0).translate([0, 0, -2.0]).transform(F))
    if not cuts:
        return m
    m = m + (Manifold.batch_boolean(fills, OpType.Add) ^ inside)
    return m - Manifold.batch_boolean(cuts, OpType.Add)


def overhang_score(m: Manifold, Rs) -> list:
    """Steep terrain undersides once stood up by each rotation in Rs: area x degrees past OVERHANG_FROM (mm2 deg).

    Terrain is what faced up in the flat print frame. Steep undersides print rough standing up; the sphere's
    curvature tilts the tile back more the higher up it goes, so the wall that puts the steep features higher
    up scores better."""
    v, f = arrays(m)
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = 0.5 * np.linalg.norm(n, axis=1)
    del v, f, t
    n = n / (2 * a[:, None] + 1e-12)
    terrain = n[:, 2] > 0.05
    n, a = n[terrain], a[terrain]
    out = []
    for R in Rs:
        ang = np.degrees(np.arcsin(np.clip(-(n @ R.T)[:, 2], 0, 1)))
        out.append(float((a * np.clip(ang - OVERHANG_FROM, 0, None)).sum()))
    return out


def standing(tile: Manifold, globe_from_print: np.ndarray, cfg: G.Config, tid: str, wall=None):
    """The tile stood on the side wall that leaves the least steep underside (among walls with a decent
    footprint), that wall's relief filled flush, pockets reshaped. Returns the solid, the rotation from the
    print frame, and which wall. wall: stand it on that one instead (a light copy follows its full tile)."""
    lay = G.Layout(cfg)
    corners = lay.by_id[tid].corners
    Rg, tg = globe_from_print[:3, :3], globe_from_print[:3, 3]
    origin = Rg.T @ (-tg)                                   # the globe's centre, in the tile's print frame
    up_on = lambda R: tile.transform(np.column_stack([R, np.zeros(3)])).translate([0, 0, -float((R @ origin)[2])])
    cands = []                                              # (the wall's plane passes through the globe's centre)
    for k in range(3) if wall is None else (wall,):
        a, b, c = corners[k], corners[(k + 1) % 3], corners[(k + 2) % 3]
        n = np.cross(a, b); n /= np.linalg.norm(n)
        if n @ c > 0:
            n = -n                                          # outward, away from the tile
        R = rotation_to(Rg.T @ n, np.array([0.0, 0.0, -1.0]))   # that wall face down
        cands.append((up_on(R).slice(FILL).area(), k, R))   # a stood tile is big: keep none but the winner
    biggest = max(c[0] for c in cands)
    cands = [c for c in cands if c[0] >= FOOT_MIN * biggest]
    scores = overhang_score(tile, [c[2] for c in cands]) if len(cands) > 1 else [0.0]
    area, k, R = cands[int(np.argmin(scores))]
    m = up_on(R)
    m = m + Manifold.extrude(m.slice(FILL), FILL + 0.01).translate([0, 0, -0.005])   # fill the relief flush
    m = hex_pockets(m, R) if POCKET_HEX else teardrop_pockets(m, R)
    return m, R, dict(wall=k, footprint_mm2=round(area, 1))


def _aligned(m: Manifold, R: np.ndarray, flip: bool):
    """Turn a standing tile about the vertical so its base faces +y (or -y if flip): along the plate = x.
    Returns the turned solid, the base's normal and offset (n . p = d), its vertices, and the turn Rz."""
    up = np.array([0.0, 0.0, 1.0])
    nb = R @ np.array([0.0, 0.0, -1.0])
    wb = np.cross(nb, up); wb /= np.linalg.norm(wb)
    a = -np.arctan2(wb[1], wb[0])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    if (Rz @ nb)[1] < 0:
        Rz = np.diag([-1.0, -1.0, 1.0]) @ Rz
    if flip:
        Rz = np.diag([-1.0, -1.0, 1.0]) @ Rz
    m = m.transform(np.column_stack([Rz, np.zeros(3)]))
    n = Rz @ nb
    v, _ = arrays(m)
    d = float((v @ n).max())
    return m, n, d, v, Rz


def _base_face(v, n, d):
    on = v[np.abs(v @ n - d) < 0.5]
    return on, on[:, 0]
