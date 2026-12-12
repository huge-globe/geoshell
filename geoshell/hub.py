"""The printed frame hubs: a body with open channels and a cap that clamps the strut ends, a lid, and pin plugs.

A 4 x 30 steel pin through each strut's end hole sets its position: it goes through the cap, the strut and into
the floor, centred so about 6.7 mm of it bears on each side. A loose printed plug on top of each pin, under the
lid, keeps it there. M3 x 35 bolts with nuts clamp the cap to the body; an M5 screw into the top holds the
lid and the joint's spacer. The two polar hubs have a bore for the axle instead.
"""
from __future__ import annotations

import math
import os

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold, OpType

from . import geometry as G
from . import joints as J


PIPE_D = 16.0
SLOT_W = 16.3           # channel width: the pin sets the position, so the pipe stays a little loose
TONGUE_W = 16.0
SLOT_START = 17.0       # channel starts this far along the pipe's axis from the hub centre
PIPE_END = 20.0         # where a pipe should end
PIN_AT = 32.0           # pin, measured along the pipe's axis from the hub centre
PIN_D = 4.4             # hole for a 4 mm pin: printed, 4.2 jams and 4.3 slides; 4.4 for margin
PIN_UP = 8.0            # how far the pin's hole runs into the tongue above the pipe
PIN_DOWN = 6.7          # into the floor below the pipe: (29.5 pin - 16.1 pipe) / 2, so a pin resting on the bottom
                        # is centred, bearing on 6.7 mm of plastic each side
PIN_LEN = 29.5          # the 4 x 30 dowels measure 29.5
PLUG_D = 4.0            # pin plugs: a loose printed plug on top of each pin, under the flat lid, keeps it centred
PLUG_BELOW_LID = 0.2    # its 45 degree point stops this far under the lid (on the hole's axis)
PLUG_ABOVE_PIN = 0.3    # and its flat end this far above the pin
                        # (pegs on the lid itself could not go in: the holes lean 16-18 degrees, each its own way)
TONGUE_START = 24.0     # far enough along that the cap lifts straight off
ARM_TIP = 46.0
ARM_W = 26.0
DISC_R = 33.0
FILLET = 6.0
FLOOR_Z = -26.5
SPLIT_Z = 5.0           # top of the body
CAP_GAP = 0.5           # left between body and cap, so the bolts squeeze the pipes
GRIP = 0.2              # the tongue would reach this far into the pipe, taken up by the gap
TOP_Z = float(J.HUB_TOP)
BOLT_R = 27.0
KEY_R = BOLT_R          # every hub is rotationally symmetric, so the cap needs no key
BOLT_HOLE = 3.4
HEAD_D = 6.0
HEAD_DEPTH = 3.2
NUT_AF = 5.8            # M3 nut, across flats, with clearance
NUT_DEPTH = 2.6
BRIDGE_STEP = 0.4       # two 0.2 mm layers each for the slot and the square over a recess
PILOT_D = 4.6           # M5 thread-forming hole for the spacer's screw (printed upright; 4.4 is very hard to drive)
PILOT_DEPTH = 18.0      # for the M5 x 35 spacer screws, or an M5 x 20 holding the lid on its own
LID_R = 41.0            # covers every pin hole
LID_T = J.HUB_LID_T
SCREW_HOLE = 5.5
AXLE_BORE = 25.3        # polar hubs: a sliding fit on the 25 h9 axle, once printed a little undersize
POLAR_SLOT_START = 18.0 # polar hubs: leaves a wall between the bore and the channels (pipe ends land 18-22)
SEG = 96


def hub_arms(hub: int, cfg: G.Config):
    """(far hub, unit direction in the hub frame), by angle round the hub, x, y along _frame(axis)."""
    hubs = G.frame_hubs(cfg)
    a = hubs[hub]
    e1, e2 = J._frame(a)
    arms = []
    for x, y in J.frame_struts(cfg):
        if hub in (x, y):
            far = y if x == hub else x
            d = G._unit(hubs[far] - a)
            arms.append((far, np.array([d @ e1, d @ e2, d @ a])))
    return sorted(arms, key=lambda t: math.atan2(t[1][1], t[1][0]))


def _along(m: Manifold, d, s0: float = 0.0) -> Manifold:
    """Take a part built along +z (its width along x) and lay it along d, starting s0 from the origin."""
    n = _up(d)
    w = np.cross(n, d)
    return m.transform(np.column_stack([w, n, d, d * s0]))


def _up(d):
    """Perpendicular to the pipe, in the plane with z: the way a pipe drops in, and the way its pin runs."""
    return G._unit(np.array([0.0, 0.0, 1.0]) - d[2] * d)


def _rod(d, s0, s1, r):
    return _along(Manifold.cylinder(s1 - s0, r, r, SEG), d, s0)


def _bar(d, s0, s1, width, n0, n1):
    """A block along the pipe, width across it, from n0 to n1 along _up(d)."""
    box = Manifold.cube([width, n1 - n0, s1 - s0]).translate([-width / 2, n0, 0.0])
    return _along(box, d, s0)


def _outline(arms):
    disc = CrossSection.circle(DISC_R, SEG)
    shape = disc
    for _, d in arms:
        h = G._unit(np.array([d[0], d[1], 0.0]))
        r = ARM_W / 2
        tip = CrossSection.circle(r, SEG).translate(tuple(h[:2] * (ARM_TIP - r)))
        shape = shape + CrossSection.batch_hull([CrossSection.circle(r, SEG), tip])
    return shape.offset(FILLET, JoinType.Round, circular_segments=SEG).offset(-FILLET, JoinType.Round, circular_segments=SEG)


def _bolts(arms):
    """x, y of each bolt, in the wedges between arms."""
    ang = [math.atan2(d[1], d[0]) for _, d in arms]
    out = []
    for i, a in enumerate(ang):
        b = ang[(i + 1) % len(ang)]
        mid = a + ((b - a) % (2 * math.pi)) / 2
        r = KEY_R if i == 0 else BOLT_R
        out.append((r * math.cos(mid), r * math.sin(mid)))
    return out


def _pin(d, n0, n1):
    n = _up(d)
    c = d * PIN_AT
    m = np.column_stack([np.cross(n, d), d, n, c])     # local z along n
    return Manifold.cylinder(n1 - n0, PIN_D / 2, PIN_D / 2, 48).translate([0, 0, n0]).transform(m)


def is_polar(hub: int, cfg: G.Config) -> bool:
    return bool(abs(G.frame_hubs(cfg)[hub][2]) > 1 - 1e-9)


def hub_parts(hub: int, cfg: G.Config):
    """Returns body and cap, both in the hub frame."""
    arms = hub_arms(hub, cfg)
    polar = is_polar(hub, cfg)
    slot_start = POLAR_SLOT_START if polar else SLOT_START
    outline = _outline(arms)
    body = outline.extrude(SPLIT_Z - FLOOR_Z).translate([0, 0, FLOOR_Z])
    cap = outline.extrude(TOP_Z - SPLIT_Z - CAP_GAP).translate([0, 0, SPLIT_Z + CAP_GAP])
    lots = 80.0
    tongue_top = SPLIT_Z + CAP_GAP + 0.5
    for _, d in arms:
        n = _up(d)
        r = SLOT_W / 2
        body -= _rod(d, slot_start, lots, r) + _bar(d, slot_start, lots, SLOT_W, 0.0, lots)
        # The pipe rests on the channel floor, so its axis sits this far below the channel's
        seat = r - PIPE_D / 2
        tongue = _bar(d, TONGUE_START, lots, TONGUE_W, 0.0, lots)
        tongue -= _rod(d, TONGUE_START - 1, lots + 1, PIPE_D / 2).translate(n * -(seat + GRIP))
        cap_side = Manifold.cube([300, 300, 300]).translate([-150, -150, tongue_top - 300])     # below the plate
        cap += tongue ^ cap_side ^ outline.extrude(300).translate([0, 0, -150])
        body -= _pin(d, -(SLOT_W / 2 + PIN_DOWN), 0.0)
        cap -= _pin(d, 0.0, lots)                           # through the top: the pin goes in last
    for x, y in _bolts(arms):
        # The nut and head recesses face the bed, so their floors print as ceilings over air, and loose
        # strands would clog the bolt hole. Above each recess the hole opens as a slot, then a square, then
        # the round hole: each layer bridges across the one before.
        nut_top = FLOOR_Z + NUT_DEPTH
        head_floor = TOP_Z - HEAD_DEPTH
        hole = Manifold.cylinder(200, BOLT_HOLE / 2, BOLT_HOLE / 2, 32)
        body -= hole.translate([x, y, nut_top + 2 * BRIDGE_STEP])
        cap -= hole.translate([x, y, head_floor - 2 * BRIDGE_STEP - 200])
        for z0, across in ((nut_top, NUT_AF / math.cos(math.pi / 6)), (head_floor - BRIDGE_STEP, HEAD_D)):
            slot = Manifold.cube([across + 0.2, BOLT_HOLE, BRIDGE_STEP + 0.01], center=True)
            square = Manifold.cube([BOLT_HOLE, BOLT_HOLE, BRIDGE_STEP + 0.01], center=True)
            if z0 == nut_top:
                body -= slot.translate([x, y, z0 + BRIDGE_STEP / 2])
                body -= square.translate([x, y, z0 + 1.5 * BRIDGE_STEP])
            else:
                cap -= slot.translate([x, y, z0 + BRIDGE_STEP / 2])
                cap -= square.translate([x, y, z0 - BRIDGE_STEP / 2])
        cap -= Manifold.cylinder(HEAD_DEPTH + 1, HEAD_D / 2, HEAD_D / 2, 48).translate([x, y, head_floor])
        nut = CrossSection.circle(NUT_AF / 2 / math.cos(math.pi / 6), 6).extrude(NUT_DEPTH + 1)
        body -= nut.translate([x, y, FLOOR_Z - 1])
    if polar:
        centre = Manifold.cylinder(200, AXLE_BORE / 2, AXLE_BORE / 2, 192).translate([0, 0, -100])
    else:
        centre = Manifold.cylinder(PILOT_DEPTH + 1, PILOT_D / 2, PILOT_D / 2, 48).translate([0, 0, TOP_Z - PILOT_DEPTH])
    return body - centre, cap - centre


def lid_part(hub: int, cfg: G.Config):
    """A disc on the cap's top face, over the pin holes. Held by the spacer's M5 screw, or for the
    polar hubs by the cap's own M3 bolts (45 mm long there instead of 35)."""
    lid = Manifold.cylinder(LID_T, LID_R, LID_R, SEG * 2).translate([0, 0, TOP_Z])
    if is_polar(hub, cfg):
        lid -= Manifold.cylinder(200, AXLE_BORE / 2, AXLE_BORE / 2, 192).translate([0, 0, -100])
        for x, y in _bolts(hub_arms(hub, cfg)):
            lid -= Manifold.cylinder(200, BOLT_HOLE / 2, BOLT_HOLE / 2, 32).translate([x, y, -100])
    else:
        lid -= Manifold.cylinder(200, SCREW_HOLE / 2, SCREW_HOLE / 2, 48).translate([0, 0, -100])
    return lid


def plug_lengths(hub: int, cfg: G.Config):
    """Length of the plug for each arm: from just above a centred pin to just under the lid, along the hole."""
    out = []
    for _, d in hub_arms(hub, cfg):
        n = _up(d); c = d * PIN_AT
        s_top = (TOP_Z - c[2]) / n[2]
        pin_top = -(SLOT_W / 2 + PIN_DOWN) + PIN_LEN
        out.append(round(float(s_top - pin_top - PLUG_ABOVE_PIN - PLUG_BELOW_LID), 2))
    return out


def plug(length):
    """Upright on the bed: a 4 mm rod with a 45 degree point, which touches the lid on the hole's axis however the
    plug turns (a flat end would stand 0.65 mm proud on the high side of the slanted hole mouth)."""
    r = PLUG_D / 2
    rod = Manifold.cylinder(length - r, r, r, 32)
    return rod + Manifold.cylinder(r, r, 0.0, 32).translate([0, 0, length - r])


def to_arrays(m: Manifold):
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3].astype(float), np.asarray(mesh.tri_verts).astype(np.int64)


def print_pose(body: Manifold, cap: Manifold):
    """Body on its flat bottom. Cap upside down, on its flat top, tongues up."""
    capv = cap.rotate([180.0, 0.0, 0.0])
    return body.translate([0, 0, -FLOOR_Z]), capv.translate([0, 0, TOP_Z])


SIX_WAY = 36            # the six-way hub written out (all 30 are the same shape)


def write_hubs(cfg: G.Config, out_dir: str, say=print):
    """One of each hub shape (six-way, five-way, north and south polar): body, cap, lid (one hub_lid for the six- and
    five-way hubs, which share it). Then the pin plugs:
    one STL per length, and a plate of a hub's worth twice over."""
    hubs = G.frame_hubs(cfg)
    polar = [h for h in range(len(hubs)) if is_polar(h, cfg)]
    five = [h for h in range(len(hubs)) if len(hub_arms(h, cfg)) == 5 and h not in polar]
    six = SIX_WAY                                     # all 30 six-way hubs are the same shape
    names = {six: "hub_six_way", five[0]: "hub_five_way"}
    for h in polar:
        names[h] = "hub_north_polar" if hubs[h][2] > 0 else "hub_south_polar"
    os.makedirs(out_dir, exist_ok=True)
    for h, stem in names.items():
        body, cap = hub_parts(h, cfg)
        pb, pc = print_pose(body, cap)
        # the six-way and five-way lids are the same plain disc: one file, hub_lid. The polar lids have the axle bore.
        lid_name = stem + "_lid" if h in polar else "hub_lid"
        for name, m in ((stem + "_body", pb), (stem + "_cap", pc), (lid_name, lid_part(h, cfg).translate([0, 0, -TOP_Z]))):
            v, f = to_arrays(m)
            G.write_stl(os.path.join(out_dir, name + ".stl"), v, f, f"globe {name}")
        pl = sorted(plug_lengths(h, cfg))
        if h not in polar:
            # one hub's plugs as a single object (a row, 8 mm apart), so a print by object takes them in one go.
            # The polar hubs, like every five-way hub, hold five short struts: they use the five-way set.
            v, f = to_arrays(Manifold.batch_boolean([plug(L).translate([k * 8.0, 0, 0]) for k, L in enumerate(pl)], OpType.Add))
            G.write_stl(os.path.join(out_dir, stem + "_plugs.stl"), v, f, f"globe {stem} plugs")
        say(f"{stem} (hub {h:02d}): plugs {pl}")
    lengths = plug_lengths(six, cfg)
    for L in sorted(set(lengths)):
        nm = f"hub_pin_plug_{L:.2f}mm"
        v, f = to_arrays(plug(L))
        G.write_stl(os.path.join(out_dir, nm + ".stl"), v, f, f"globe {nm}")
    parts = [plug(L).translate([(k % 6) * 8.0, (k // 6) * 8.0, 0]) for k, L in enumerate(sorted(lengths) + sorted(lengths))]
    v, f = to_arrays(Manifold.batch_boolean(parts, OpType.Add))
    G.write_stl(os.path.join(out_dir, "hub_pin_plugs_test_plate.stl"), v, f, "globe hub pin plugs")
