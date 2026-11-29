"""Configuration, the geodesic tile layout, elevation data, and each tile's solid mesh.

The globe is an icosahedron subdivided `frequency` times per edge (4 -> 320 tiles). Each tile is first built
as a closed solid: the terrain on top (heights exaggerated `exaggeration` times), walls on the seam planes
through the globe's centre, and a flat base with three pin pockets. shell.py then cuts a thin shell from it.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np


A_EARTH_M = 6378137.0              # WGS84 equatorial radius
F_WGS84 = 1.0 / 298.257223563      # WGS84 flattening
EVEREST_M = 8848.0                 # reference height for `gamma`


@dataclass
class Config:
    diameter_mm: float = 1500.0     # equatorial diameter
    frequency: int = 4              # tiles per icosahedron edge (4 -> 320 tiles)
    exaggeration: float = 5.0       # vertical exaggeration
    gamma: float = 1.0              # 1 = linear; < 1 lifts low relief
    flattening: float = F_WGS84     # 0 for a perfect sphere
    rotate_deg: float = 1.0         # spin of the layout about the polar axis (1.0 keeps seams off most coastlines)
    spacing_mm: float = 0.3         # mesh spacing on the surface (the joint plan's; tiles are built finer, shell.SPACING_MM)
    base_mm: float = 2.0            # least material between the terrain and the base
    # seam walls: only a lip at the surface touches the neighbour
    contact_lip: float = 2.0        # lip height, on the true seam plane
    relief: float = 0.3             # walls pulled back this far below the lip
    relief_run: float = 3.0         # ... over this height, so the overhang stays gentle
    # joints (joints.py): 8 x 8 mm steel pins, half in the tile, half out, onto proud magnets
    pin_out: float = 4.0            # pin sticking out of the base
    pocket_d: float = 8.4           # pin pocket: room for the glue, and for the lean
    pocket_ceiling: float = 4.8     # pocket roof above the base, parallel to the base
    pocket_skin: float = 1.2        # terrain must clear the pocket roof by this
    solve_margin: float = 0.3       # extra clearance while solving on a coarse mesh
    magnet_t: float = 3.0           # 10 x 3 mm magnets
    magnet_recess_d: float = 10.3
    magnet_proud: float = 1.0       # magnet top above the plate (with its 0.5 mm shim under it)
    plate_t: float = 6.0
    axle_hole_d: float = 32.0       # clearance hole round the axle at both poles
    frame_frequency: int = 2        # the internal frame's geodesic frequency (hubs = its corners)
    pin_from_corner: float = 24.0   # pin this far in from its corner of the tile, along the base
    seam_band_mm: float = 9.0       # the back along a seam clears the terrain this far either side of it

    @property
    def a(self) -> float:           # equatorial radius, mm
        return self.diameter_mm / 2.0

    @property
    def b(self) -> float:           # polar radius, mm
        return self.a * (1.0 - self.flattening)

    @property
    def mm_per_m(self) -> float:
        return self.a / A_EARTH_M


def icosahedron(rotate_deg: float):
    """Unit icosahedron with vertices at both poles. Faces wound CCW (outward)."""
    lat = math.atan(0.5)
    rot = math.radians(rotate_deg)
    v = [(0.0, 0.0, 1.0)]
    for i in range(5):
        lon = rot + math.radians(72 * i)
        v.append((math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)))
    for i in range(5):
        lon = rot + math.radians(72 * i + 36)
        v.append((math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), -math.sin(lat)))
    v.append((0.0, 0.0, -1.0))
    V = np.array(v)
    F = []
    for i in range(5):
        j = (i + 1) % 5
        F.append((0, 1 + i, 1 + j))          # north cap
        F.append((1 + i, 6 + i, 1 + j))      # upper band
        F.append((1 + j, 6 + i, 6 + j))      # lower band
        F.append((11, 6 + j, 6 + i))         # south cap
    F2 = []
    for a, b, c in F:
        n = np.cross(V[b] - V[a], V[c] - V[a])
        F2.append((a, b, c) if np.dot(n, V[a] + V[b] + V[c]) > 0 else (a, c, b))
    return V, F2


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 1:
        return v / math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    n = np.sqrt(v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1] + v[:, 2] * v[:, 2])
    return v / n[:, None]


@dataclass
class Tile:
    id: str
    face: int
    index: int
    corners: np.ndarray        # (3,3) unit vectors, CCW from outside
    gids: tuple                # global ids of the three corner points


class Layout:
    """Frequency-f geodesic subdivision of the icosahedron into tiles."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        f = cfg.frequency
        V, F = icosahedron(cfg.rotate_deg)
        self.ico_V, self.ico_F = V, F
        points: dict = {}           # canonical key -> gid
        coords: list = []

        def gid(face, i, j):
            a, b, c = face
            terms = {}
            for vid, w in ((a, f - i - j), (b, i), (c, j)):
                if w:
                    terms[vid] = terms.get(vid, 0) + w
            key = tuple(sorted(terms.items()))
            if key not in points:
                # canonical evaluation order -> identical bits for shared points
                p = np.zeros(3)
                for vid, w in key:
                    p = p + float(w) * V[vid]
                points[key] = len(coords)
                coords.append(_unit(p))
            return points[key]

        self.tiles: list[Tile] = []
        for fi, face in enumerate(F):
            k = 0
            for i in range(f):
                for j in range(f - i):
                    g = (gid(face, i, j), gid(face, i + 1, j), gid(face, i, j + 1))
                    self.tiles.append(Tile(f"{fi:02d}-{k:02d}", fi, k, None, g))
                    k += 1
                    if i + j < f - 1:
                        g = (gid(face, i + 1, j), gid(face, i + 1, j + 1), gid(face, i, j + 1))
                        self.tiles.append(Tile(f"{fi:02d}-{k:02d}", fi, k, None, g))
                        k += 1
        self.points = np.array(coords)
        for t in self.tiles:
            t.corners = self.points[list(t.gids)]
        self.by_id = {t.id: t for t in self.tiles}

    def find(self, lat: float, lon: float) -> Tile:
        p = latlon_to_unit(lat, lon)
        for t in self.tiles:
            c = t.corners
            if all(np.dot(np.cross(c[i], c[(i + 1) % 3]), p) >= -1e-12 for i in range(3)):
                return t
        raise ValueError("point not found in any tile")

    def neighbours(self, t: Tile) -> list:
        mine = set(t.gids)
        return [o.id for o in self.tiles if o is not t and len(mine & set(o.gids)) == 2]


def latlon_to_unit(lat, lon):
    la, lo = math.radians(lat), math.radians(lon)
    return np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])


def unit_to_geodetic(u: np.ndarray, cfg: Config):
    """Direction (geocentric) -> geodetic lat/lon in degrees, and ellipsoid radius in mm."""
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    rho = np.sqrt(x * x + y * y)
    a, b = cfg.a, cfg.b
    r = a * b / np.sqrt((b * rho) ** 2 + (a * z) ** 2)
    lat = np.degrees(np.arctan2(z * a * a, rho * b * b))
    lon = np.degrees(np.arctan2(y, x))
    return lat, lon, r


class Elevation:
    """Global lat/lon grid of elevations in metres, sampled bilinearly."""

    def __init__(self, z, lat0, dlat, lon0, dlon, source=""):
        # z[row, col]; row r centre = lat0 + r*dlat ; col c centre = lon0 + c*dlon
        self.z = np.asarray(z, dtype=np.float32)
        self.lat0, self.dlat, self.lon0, self.dlon = lat0, dlat, lon0, dlon
        self.source = source
        ncol = self.z.shape[1]
        # if the grid repeats the +/-180 meridian, drop the duplicate column
        if abs(abs(dlon) * (ncol - 1) - 360.0) < 1e-6 * 360:
            self.z = self.z[:, :-1]

    @classmethod
    def lazy(cls, stem):
        """A grid saved as stem.npy (row 0 northmost) with stem.json describing it, read from disk as needed:
        only the pages a tile touches are loaded. Kept as stored (int16 metres)."""
        meta = json.load(open(stem + ".json"))
        e = cls.__new__(cls)
        e.z = np.load(stem + ".npy", mmap_mode="r")
        e.lat0, e.dlat = meta["lat_first_row_centre"], meta["dlat"]
        e.lon0, e.dlon = meta["lon_first_col_centre"], meta["dlon"]
        e.source = meta.get("source", stem)
        return e

    @property
    def pixel_deg(self):
        return abs(self.dlon)

    def sample(self, lat, lon):
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        nr, nc = self.z.shape
        fr = (lat - self.lat0) / self.dlat
        fc = ((lon - self.lon0) / self.dlon) % nc
        fr = np.clip(fr, 0, nr - 1)
        r0 = np.floor(fr).astype(np.int64)
        c0 = np.floor(fc).astype(np.int64)
        r1 = np.minimum(r0 + 1, nr - 1)
        c1 = (c0 + 1) % nc
        tr = fr - r0
        tc = fc - c0
        z = self.z
        top = z[r0, c0] * (1 - tc) + z[r0, c1] * tc
        bot = z[r1, c0] * (1 - tc) + z[r1, c1] * tc
        return top * (1 - tr) + bot * tr

    def smooth(self, sigma_px: float):
        if sigma_px < 0.5:
            return
        try:
            from scipy.ndimage import gaussian_filter
        except ImportError:
            print("  (scipy missing; skipping smoothing)")
            return
        self.z = gaussian_filter(self.z, sigma=sigma_px, mode=("nearest", "wrap")).astype(np.float32)



def load_geotiff(path):
    try:
        import tifffile
    except ImportError:
        raise SystemExit("Reading GeoTIFF needs tifffile:  pip install tifffile")
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        z = page.asarray()
        tags = {t.name: t.value for t in page.tags.values()}
    scale = tags.get("ModelPixelScaleTag")
    tie = tags.get("ModelTiepointTag")
    nr, nc = z.shape[:2]
    if z.ndim == 3:
        z = z[..., 0]
    if scale is None or tie is None:
        print("  ! no georeferencing tags; assuming global north-up grid")
        sx, sy = 360.0 / nc, 180.0 / nr
        x0, y0, is_area = -180.0, 90.0, True
    else:
        sx, sy = float(scale[0]), float(scale[1])
        i0, j0, _, x0, y0, _ = [float(v) for v in tie[:6]]
        x0 -= i0 * sx
        y0 += j0 * sy
        is_area = True
        gk = tags.get("GeoKeyDirectoryTag")
        if gk is not None:
            gk = list(gk)
            for k in range(4, len(gk), 4):
                if gk[k] == 1025:                       # GTRasterTypeGeoKey
                    is_area = gk[k + 3] != 2            # 2 = PixelIsPoint
    off = 0.5 if is_area else 0.0
    nodata = tags.get("GDAL_NODATA")
    z = z.astype(np.float32)
    if nodata not in (None, ""):
        try:
            z[z == float(str(nodata).strip("\x00 "))] = 0.0
        except ValueError:
            pass
    return Elevation(z, y0 - off * sy, -sy, x0 + off * sx, sx, path)


def relief_mm(h_m, cfg: Config):
    """Elevation in metres -> radial offset in mm (exaggerated)."""
    h = np.asarray(h_m, dtype=np.float64)
    if cfg.gamma != 1.0:
        h = np.sign(h) * EVEREST_M * (np.abs(h) / EVEREST_M) ** cfg.gamma
    return h * cfg.mm_per_m * cfg.exaggeration


def grid_counts(cfg: Config, layout: Layout) -> int:
    """One subdivision count n for every tile so shared edges match exactly."""
    longest = max(np.linalg.norm(t.corners[i] - t.corners[(i + 1) % 3])
                  for t in layout.tiles for i in range(3)) * cfg.a
    return max(40, int(math.ceil(longest / cfg.spacing_mm)))


def tile_mesh(t: Tile, n: int, cfg: Config, elev: Elevation | None, plan=None):
    """Closed solid for one tile in globe coordinates (mm).

    plan is the tile's entry from joints.solve(): its base plane and pins. Without it the base is square to
    the tile, with no pockets (as the joint plan itself needs). The first len(top) vertices are the terrain.
    """
    # local corner order: a polar tile is rotated so the pole is local corner 0
    rot = 0
    for i in range(3):
        if abs(abs(t.corners[i][2]) - 1.0) < 1e-12:
            rot = i
    c = t.corners[[rot, (rot + 1) % 3, (rot + 2) % 3]]
    gids = [t.gids[(rot + i) % 3] for i in range(3)]
    polar = abs(abs(c[0][2]) - 1.0) < 1e-12
    m_cut = axle_cut(cfg, n) if (polar and cfg.axle_hole_d > 0) else 0

    # integer barycentric grid (a toward local corner1, b toward corner2), minus the
    # corner region a+b < m_cut that is cut away for the axle
    A, B = [], []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            if a + b >= m_cut:
                A.append(a)
                B.append(b)
    A = np.array(A)
    B = np.array(B)
    W = np.stack([n - A - B, A, B]).astype(np.float64)          # (3, P)
    order = np.argsort(gids)                                       # canonical sum order
    p = W[order[0], :, None] * c[order[0]]
    p = p + W[order[1], :, None] * c[order[1]]
    p = p + W[order[2], :, None] * c[order[2]]
    u = _unit(p)

    lat, lon, r = unit_to_geodetic(u, cfg)
    h = relief_mm(elev.sample(lat, lon), cfg) if elev is not None else np.zeros(len(u))
    top = (r + h)[:, None] * u

    idx = -np.ones((n + 1, n + 1), dtype=np.int64)
    idx[A, B] = np.arange(len(A))
    tris = []
    aa, bb = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    k_ = (aa + bb < n) & (aa + bb >= m_cut)
    a0, b0 = aa[k_], bb[k_]
    tris.append(np.stack([idx[a0, b0], idx[a0 + 1, b0], idx[a0, b0 + 1]], 1))
    k_ = (aa + bb < n - 1) & (aa + bb >= m_cut - 1)
    a0, b0 = aa[k_], bb[k_]
    tris.append(np.stack([idx[a0 + 1, b0], idx[a0 + 1, b0 + 1], idx[a0, b0 + 1]], 1))
    top_tris = np.concatenate(tris)

    # boundary loop, CCW seen from outside, split into sides
    m = m_cut
    side_pts = [[(a, 0) for a in range(m, n)],                # edge 0: corner0 -> corner1
                [(n - k, k) for k in range(n)],               # edge 1: corner1 -> corner2
                [(0, n - k) for k in range(n - m)]]           # edge 2: corner2 -> corner0
    side_kind = [0, 1, 2]                                     # local edge index, or -1 = axle cut
    if m:
        side_pts.append([(k, m - k) for k in range(m)])       # cut: (0,m) -> (m,0)
        side_kind.append(-1)
    loop = np.array([idx[a, b] for pts in side_pts for a, b in pts])
    L = len(loop)
    starts = np.cumsum([0] + [len(pts) for pts in side_pts])[:-1]
    sides = []
    for s_i, (pts, kind) in enumerate(zip(side_pts, side_kind)):
        cols = (starts[s_i] + np.arange(len(pts) + 1)) % L
        sides.append(dict(cols=cols, kind=kind, e=kind))

    nrm = _unit(np.cross(c[1] - c[0], c[2] - c[0]))
    if np.dot(nrm, c.sum(0)) < 0:
        nrm = -nrm
    ub = u[loop]
    inward = _unit(c.sum(0))
    for s in sides:
        ua, ub_ = ub[s["cols"][0]], ub[s["cols"][-1]]
        if s["kind"] >= 0:
            e = s["kind"]
            w = _unit(np.cross(c[e], c[(e + 1) % 3]))
        else:
            w = _unit(np.cross(ua, ub_))
        s["w"] = w if np.dot(w, inward) < 0 else -w
        s["corner"] = ua

    return _wedge_tile(t, cfg, top, u, loop, nrm, top_tris, h, sides, plan)

_HUB_CACHE: dict = {}


def frame_hubs(cfg: Config) -> np.ndarray:
    """Unit directions of the frame's hubs (the corners of the frequency-2 layout)."""
    key = (cfg.frame_frequency, cfg.rotate_deg)
    if key not in _HUB_CACHE:
        _HUB_CACHE[key] = Layout(Config(frequency=cfg.frame_frequency, rotate_deg=cfg.rotate_deg)).points
    return _HUB_CACHE[key]


def inset_dirs(sides, L, dist, R_ref):
    """Directions of the tile's boundary loop moved inward by dist, measured at radius R_ref."""
    th = math.sin(dist / R_ref)
    K = len(sides)
    cs = []
    for i in range(K):
        wa, wb = sides[(i - 1) % K]["w"], sides[i]["w"]
        x = th / (1.0 + float(np.dot(wa, wb)))
        cs.append(_unit(sides[i]["corner"] - x * (wa + wb)))
    d = np.empty((L, 3))
    for i, s in enumerate(sides):
        cnt = len(s["cols"]) - 1
        k = np.arange(cnt)
        d[s["cols"][:-1]] = _unit(np.outer(cnt - k, cs[i]) + np.outer(k, cs[(i + 1) % K]))
    return d


def _min_clear(outline2, ring2):
    """Smallest distance from any ring point to the (convex) outline's edges."""
    q = np.roll(outline2, -1, 0)
    best = np.inf
    for a, b in zip(outline2, q):
        e = b - a
        L2 = float(e @ e)
        if L2 < 1e-12:
            continue
        t = np.clip(((ring2 - a) @ e) / L2, 0, 1)
        d = np.linalg.norm(ring2 - (a + np.outer(t, e)), axis=1)
        best = min(best, float(d.min()))
    return best


def axle_cut(cfg: Config, n: int) -> int:
    """Grid rows removed at a pole corner so the axle hole has the requested diameter.

    The five cut lines form a pentagon round the pole; its inscribed radius is
    (m/n) x the altitude of a polar tile, measured from the pole."""
    V, F = icosahedron(0.0)
    a, b, c = V[0], V[1], V[2]                                # a polar face
    f = cfg.frequency
    p1 = _unit(a * (f - 1) + b)
    p2 = _unit(a * (f - 1) + c)
    mid = _unit(p1 + p2)
    alt = math.acos(min(1.0, float(a @ mid))) * cfg.a          # pole to opposite side of a polar tile
    need = (cfg.axle_hole_d / 2) / alt * n
    return int(math.ceil(need - 1e-9))


def _strip(ra, rb):
    """Triangles joining two index rings of the same length, facing away from the tile."""
    ra2, rb2 = np.roll(ra, -1), np.roll(rb, -1)
    return np.concatenate([np.stack([ra, rb, rb2], 1), np.stack([ra, rb2, ra2], 1)])


def _wedge_tile(t, cfg, top, u, loop, nrm, top_tris, h, sides, plan=None):
    """Closed solid: walls on the seam planes down a contact lip, then eased back, to a flat base."""
    if plan is None:
        d_base, pins = float((top @ nrm).min() - cfg.base_mm), []
    else:
        nrm, d_base, pins = plan["nrm"], plan["d"], plan["pins"]
    P, L = len(top), len(loop)
    ub = u[loop]
    u2 = inset_dirs(sides, L, cfg.relief, cfg.a * 0.99)
    rT = np.linalg.norm(top[loop], axis=1)
    room = rT - d_base / (ub @ nrm)
    if room.min() <= 0:
        raise RuntimeError(f"tile {t.id}: base is above the terrain at a seam")
    lip = np.minimum(cfg.contact_lip, 0.4 * room)
    run = np.minimum(cfg.relief_run, 0.4 * room)
    u2 = _unit(ub + (u2 - ub) * (run / cfg.relief_run)[:, None])      # less pull-back where the wall is short
    v_lip = ub * (rT - lip)[:, None]
    v_back = u2 * (rT - lip - run)[:, None]
    v_base = u2 * (d_base / (u2 @ nrm))[:, None]
    r_lip, r_back, r_base = P + np.arange(L), P + L + np.arange(L), P + 2 * L + np.arange(L)
    walls = np.concatenate([_strip(loop, r_lip), _strip(r_lip, r_back), _strip(r_back, r_base)])
    V = [top, v_lip, v_back, v_base]
    count = P + 3 * L

    def add(pts):
        nonlocal count
        V.append(pts)
        i = count + np.arange(len(pts))
        count += len(pts)
        return i

    centre = v_base.mean(0)
    i_mid = add(centre[None])[0]
    if not pins:
        base = [np.stack([np.full(L, i_mid), np.roll(r_base, -1), r_base], 1)]
        holes = []
    else:
        # one kite of the base per corner, split at the edge middles; each holds one pocket
        ex = _unit(v_base[sides[0]["cols"][-1]] - v_base[sides[0]["cols"][0]])
        ey = np.cross(nrm, ex)
        cuts = sorted(int(s["cols"][len(s["cols"]) // 2]) for s in sides if s["kind"] >= 0)
        base, holes = [], []
        for c0, c1 in zip(cuts, cuts[1:] + [cuts[0] + L]):
            cols = np.arange(c0, c1 + 1) % L
            x = next(p for p in pins if min(np.linalg.norm(v_base[cols] - p["x"], axis=1)) ==
                     min(np.linalg.norm(v_base - p["x"], axis=1)))
            q0, axis = x["x"], x["axis"]
            f1 = _unit(np.cross(axis, ex))
            f2 = np.cross(axis, f1)
            circle = _circle(q0, f1, f2, cfg.pocket_d / 2, m=32)
            ca = float(axis @ nrm)
            ring = circle + np.outer((d_base - circle @ nrm) / ca, axis)
            roof = circle + np.outer((d_base + cfg.pocket_ceiling - circle @ nrm) / ca, axis)
            outline = np.concatenate([r_base[cols], [i_mid]])
            all_v = np.vstack(V)
            o2 = np.stack([(all_v[outline] - q0) @ ex, (all_v[outline] - q0) @ ey], 1)
            r2 = np.stack([(ring - q0) @ ex, (ring - q0) @ ey], 1)
            if _min_clear(o2, r2) < 2.0:
                raise RuntimeError(f"tile {t.id}: pin pocket too close to the wall")
            i_ring, i_roof = add(ring), add(roof)
            i_cap = add((q0 + axis * (cfg.pocket_ceiling / ca))[None])[0]
            all_v = np.vstack(V)
            base.append(_ring_tris(outline, o2, i_ring, ring, q0, ex, ey))
            side, cap = _tube(i_ring, i_roof, i_cap)
            holes.append((side, ("axis", q0, axis)))
            holes.append((cap, ("dir", -nrm)))
    verts = np.vstack(V)
    base = _orient(verts, np.concatenate(base).astype(np.int64), ("dir", -nrm))
    hole_tris = [_orient(verts, g, rule) for g, rule in holes]
    tris = np.concatenate([top_tris, walls, base] + hole_tris)
    return dict(verts=verts, tris=tris, nrm=nrm, d_base=d_base, top=top, loop=loop)


def surface_radius(u, cfg: Config, elev):
    lat, lon, r = unit_to_geodetic(u, cfg)
    if elev is None:
        return r
    return r + relief_mm(elev.sample(lat, lon), cfg)


def _circle(ctr, ex, ey, r, m=28):
    th = np.linspace(0, 2 * math.pi, m, endpoint=False)
    return ctr + r * (np.outer(np.cos(th), ex) + np.outer(np.sin(th), ey))


def _area2(p):
    q = np.roll(p, -1, 0)
    return float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]))


def _ring_tris(outline_idx, outline_2d, ring_idx, ring_3d, ctr, ex, ey):
    """Triangulate the ring between a convex outer loop and a circle inside it.

    Greedy zipper: at each step add whichever of the two candidate triangles is
    valid (correct winding), preferring the shorter new diagonal."""
    O, o2 = np.asarray(outline_idx), np.asarray(outline_2d, dtype=np.float64)
    if _area2(o2) < 0:
        O, o2 = O[::-1], o2[::-1]
    I = np.asarray(ring_idx)
    r2 = np.stack([(ring_3d - ctr) @ ex, (ring_3d - ctr) @ ey], 1)
    if _area2(r2) < 0:
        I, r2 = I[::-1], r2[::-1]
    # angles measured from the first ring point; outline starts at its first vertex past it
    a0 = math.atan2(r2[0, 1], r2[0, 0])
    oa = (np.arctan2(o2[:, 1], o2[:, 0]) - a0) % (2 * math.pi)
    s = int(np.argmin(oa))
    O, o2, oa = np.roll(O, -s), np.roll(o2, -s, 0), np.roll(oa, -s)
    ia = (np.arctan2(r2[:, 1], r2[:, 0]) - a0) % (2 * math.pi)
    No, Ni = len(O), len(I)

    def cw(p, q, r):          # zipper triangles (outer, inner, ...) wind clockwise here
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]) < 0

    tris, o, i = [], 0, 0
    while o < No or i < Ni:
        po, pi_ = o2[o % No], r2[i % Ni]
        can_i = i < Ni and cw(po, pi_, r2[(i + 1) % Ni])
        can_o = o < No and cw(po, pi_, o2[(o + 1) % No])
        if can_i and can_o:     # both valid: follow the angular order
            next_i = ia[i + 1] if i + 1 < Ni else 2 * math.pi
            next_o = oa[o + 1] if o + 1 < No else oa[0] + 2 * math.pi
            can_o = next_o < next_i
            can_i = not can_o
        if can_i:
            tris.append([O[o % No], I[i % Ni], I[(i + 1) % Ni]])
            i += 1
        elif can_o:
            tris.append([O[o % No], I[i % Ni], O[(o + 1) % No]])
            o += 1
        else:
            raise RuntimeError("ring triangulation failed (hole too close to an edge)")
    return np.array(tris)


def _cross_any(a, b, p, q):
    """Does segment a-b properly cross any of the segments p[i]-q[i]?"""
    def side(u, v, w):
        return (v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])
    s1, s2 = side(a, b, p), side(a, b, q)
    s3, s4 = side(p, q, a), side(p, q, b)
    return bool(np.any((s1 * s2 <= 0) & (s3 * s4 <= 0) & (np.minimum(np.abs(s3), np.abs(s4)) > 1e-9)
                       & (np.minimum(np.abs(s1), np.abs(s2)) > 1e-9)))


def _earclip(outline_idx, outline_2d, holes):
    """Triangulate a polygon with several holes: bridge each hole to the outline, then clip ears."""
    idx, pts = np.asarray(outline_idx), np.asarray(outline_2d, dtype=np.float64)
    if _area2(pts) < 0:
        idx, pts = idx[::-1], pts[::-1]
    loops = []
    for h, p in holes:
        h, p = np.asarray(h), np.asarray(p, dtype=np.float64)
        loops.append((h[::-1], p[::-1]) if _area2(p) > 0 else (h, p))
    walls = [pts] + [p for _, p in loops]
    a0 = np.vstack(walls)
    b0 = np.vstack([np.roll(w, -1, 0) for w in walls])
    for h, p in loops:
        m = int(np.argmax(p[:, 0]))
        order = np.argsort(np.linalg.norm(pts - p[m], axis=1))
        for i in order:
            if not _cross_any(p[m], pts[i], a0, b0):
                break
        else:
            raise RuntimeError("could not bridge a hole in the tile base")
        i = int(i)
        idx = np.concatenate([idx[:i + 1], np.roll(h, -m), h[m:m + 1], idx[i:]])
        pts = np.vstack([pts[:i + 1], np.roll(p, -m, 0), p[m:m + 1], pts[i:]])
        # the bridge is now a wall for the next hole
        a0, b0 = np.vstack([a0, p[m][None]]), np.vstack([b0, pts[i][None]])
    tris = []
    start = 0
    while len(idx) > 3:
        n = len(idx)
        for s in range(n):
            k = (start + s) % n
            a, b, c = pts[k - 1], pts[k], pts[(k + 1) % n]
            ab, bc, ca = b - a, c - b, a - c
            if ab[0] * bc[1] - ab[1] * bc[0] <= 1e-9:
                continue
            d1 = ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])
            d2 = bc[0] * (pts[:, 1] - b[1]) - bc[1] * (pts[:, 0] - b[0])
            d3 = ca[0] * (pts[:, 1] - c[1]) - ca[1] * (pts[:, 0] - c[0])
            inside = (d1 >= -1e-9) & (d2 >= -1e-9) & (d3 >= -1e-9)
            same = (np.abs(pts - a).sum(1) < 1e-9) | (np.abs(pts - b).sum(1) < 1e-9) | (np.abs(pts - c).sum(1) < 1e-9)
            if not np.any(inside & ~same):
                tris.append([idx[k - 1], idx[k], idx[(k + 1) % n]])
                idx, pts = np.delete(idx, k), np.delete(pts, k, 0)
                start = k + 1
                break
        else:
            raise RuntimeError("base triangulation failed")
    tris.append(list(idx))
    return np.array(tris)


def _tube(i_ring, i_in, i_cap):
    m = len(i_ring)
    k = np.arange(m)
    k1 = (k + 1) % m
    side = np.concatenate([np.stack([i_ring[k], i_ring[k1], i_in[k1]], 1),
                           np.stack([i_ring[k], i_in[k1], i_in[k]], 1)])
    cap = np.stack([np.full(m, i_cap), i_in[k1], i_in[k]], 1)
    return side, cap


def _orient(verts, tris, rule):
    """Flip triangles so they face the right way.
    ("dir", v): normal along v.   ("axis", ctr, ax): hole side wall, normal toward the axis."""
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    nr = np.cross(b - a, c - a)
    if rule[0] == "dir":
        want = np.broadcast_to(rule[1], nr.shape)
    else:
        _, ctr, ax = rule
        rel = (a + b + c) / 3 - ctr
        want = -(rel - np.outer(rel @ ax, ax))
    flip = np.einsum("ij,ij->i", nr, want) < 0
    tris = tris.copy()
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris


def print_frame(mesh, t: Tile, cfg: Config):
    """Rotate/translate a tile so its base sits on z=0 and it fits the bed best."""
    nrm = mesh["nrm"]
    c = t.corners
    x = c[1] - c[0]
    x = _unit(x - np.dot(x, nrm) * nrm)
    y = np.cross(nrm, x)
    R = np.stack([x, y, nrm])
    v = mesh["verts"] @ R.T
    v[:, 2] -= mesh["d_base"]
    ring = v[mesh["loop"], :2]
    best = None
    for deg in np.arange(0, 120, 0.5):
        th = math.radians(deg)
        rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        q = ring @ rot.T
        w, hgt = q.max(0) - q.min(0)
        key = max(w, hgt)
        if best is None or key < best[0]:
            best = (key, th, w, hgt)
    _, th, w, hgt = best
    rz = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    R2 = rz @ R
    v = mesh["verts"] @ R2.T
    v[:, 2] -= mesh["d_base"]
    ctr = (v[:, :2].max(0) + v[:, :2].min(0)) / 2
    v[:, :2] -= ctr
    T = np.eye(4)
    T[:3, :3] = R2
    T[:3, 3] = [-ctr[0], -ctr[1], -mesh["d_base"]]
    return v, T


def write_stl(path, verts, tris, name="tile"):
    v = verts.astype(np.float32)
    a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
    nrm = np.cross(b - a, c - a)
    ln = np.linalg.norm(nrm, axis=1)
    ln[ln == 0] = 1
    nrm /= ln[:, None]
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("a", "<f4", 3), ("b", "<f4", 3),
                                      ("c", "<f4", 3), ("attr", "<u2")])
    rec["n"], rec["a"], rec["b"], rec["c"] = nrm, a, b, c
    with open(path, "wb") as fh:
        fh.write(name.encode()[:80].ljust(80, b"\0"))
        fh.write(np.uint32(len(tris)).tobytes())
        rec.tofile(fh)
