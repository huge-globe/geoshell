"""Gluing guide for the tile pins.

The tile lies back up. A magnet in the guide's roof holds a steel pin in a bore that leans like the pin pocket;
put epoxy in the pocket, press the guide's foot flat on the end of the pin's post, its arrow pointing at the
tile's centre, and leave it while the glue cures. The bore stops the pin exactly `pin_out` above the post's end,
and leans by the median pocket lean (8.8-10.8 degrees over all 320 tiles), so every pin comes out within about
1 degree. A 45 degree chamfer round the bore's mouth takes the squeeze-out.
Print foot down, no supports; glue a 10 x 3 mm magnet into the top.
"""
from __future__ import annotations

import math
import os

import numpy as np
from manifold3d import CrossSection, Manifold, OpType

from . import geometry as G

SEG = 96
LEAN = 10.0          # degrees from the base normal, toward the tile's centre
BORE_R = 8.4 / 2     # 8 mm pin: the guides printed at 8.15 were too tight to slide
SLEEVE_R = 7.5
FOOT_R = 11.0
FOOT_T = 2.4
CHAMFER = 1.2        # squeeze-out room round the bore's mouth, at 45 degrees so it prints
ARROW_TIP = 19.0     # the foot points at the tile's centre


def guide(cfg: G.Config) -> Manifold:
    u = np.array([math.sin(math.radians(LEAN)), 0.0, math.cos(math.radians(LEAN))])
    w = np.array([0.0, 1.0, 0.0])
    v = np.cross(w, u)

    def rod(s0, s1, r):
        return Manifold.cylinder(s1 - s0, r, r, SEG).translate([0, 0, s0]).transform(
            np.column_stack([v, w, u, np.zeros(3)]))

    roof = cfg.pin_out                      # pin end, along the axis from the base plane
    top = roof + cfg.magnet_t               # magnet flush with the top
    sleeve = rod(-10.0, top, SLEEVE_R) ^ Manifold.cube([60, 60, 60], center=True).translate([0, 0, 30])
    foot = Manifold.cylinder(FOOT_T, FOOT_R, FOOT_R, SEG) + Manifold.extrude(
        CrossSection([[(0.0, -7.0), (ARROW_TIP, 0.0), (0.0, 7.0)]]), FOOT_T)
    body = sleeve + foot
    body -= rod(-10.0, roof + 0.5, BORE_R)            # into the magnet pocket: no shared face, no crack
    body -= rod(roof, top + 5.0, cfg.magnet_recess_d / 2)
    body -= Manifold.cylinder(CHAMFER + 1.0, BORE_R + CHAMFER + 1.0, BORE_R, SEG).translate([0, 0, -1.0])
    return body


def write_guides(cfg: G.Config, out_dir: str, count: int = 18, say=print):
    """One guide, and a plate of `count` (three per tile: 18 does six tiles), 6 to a row."""
    os.makedirs(out_dir, exist_ok=True)
    g = guide(cfg)
    bb = np.asarray(g.bounding_box()).reshape(2, 3)
    pitch = bb[1, :2] - bb[0, :2] + 6.0
    copies = [g.translate([(k % 6) * pitch[0], (k // 6) * pitch[1], 0.0]) for k in range(count)]
    for name, m in (("pin_guide", g), (f"pin_guides_x{count}", Manifold.batch_boolean(copies, OpType.Add))):
        mesh = m.to_mesh()
        v = np.asarray(mesh.vert_properties)[:, :3].astype(float); f = np.asarray(mesh.tri_verts).astype(np.int64)
        G.write_stl(os.path.join(out_dir, name + ".stl"), v, f, f"globe {name}")
        size = v.max(0) - v.min(0)
        say(f"{name}.stl: {size[0]:.0f} x {size[1]:.0f} x {size[2]:.1f} mm")
