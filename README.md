# geoshell

A 1.5 m 3D-printed relief globe: 320 tiles of real land and sea-floor terrain, printed standing up as thin
shells, held on a geodesic frame by steel pins and magnets.

<p align="center"><img src="docs/scandinavia_pair.jpg" width="440"
  alt="Two white relief tiles standing on a printer's build plate: Norway's coast in front, the back of the second tile behind"><br>
<sub>Tiles 00-07 (Norway's coast and Lofoten) and 00-08, just off the printer, still standing as they were printed.
The round posts on the far tile's back take its steel pins.</sub></p>

## Where are the .3mf / .stl files?

There aren't any here, on purpose. Each pair of tiles is a 70-120 MB `.3mf` (millions of triangles), and
the whole globe is 160 pairs: roughly 15 GB, which is too big for GitHub (a single file can't exceed 100 MB).
And most people want a different size anyway. So this repo has the code that makes them, and you build the
tiles you want, at the size you want. Your first tile, from nothing:

    git clone https://github.com/huge-globe/geoshell && cd geoshell
    pip install -r requirements.txt
    python -m geoshell data                  # one time: downloads ~2.4 GB of elevation data (takes hours, resumable)
    python -m geoshell find 46.5 10          # which tile covers a place -> 00-12 (the Alps)
    python -m geoshell tiles 00-12 00-13     # -> build/tiles/shellpair_00-12_00-13_offset..._1fins.3mf

Open the `.3mf` in Bambu Studio (or any slicer), set **Seam position: Nearest** and supports off, and print
(the full settings are under [Printing](#printing)). For a half-size globe, add `--diameter-mm 750` before `tiles`.

`geoshell` turns NOAA's ETOPO 2022 elevation data into printable files: the tiles (as `.3mf`, two per plate)
and the printed hardware that holds them (frame hubs, joint plates, strut clamps).

| | |
|---|---|
| Size | 1500 mm across the equator, WGS84 flattening (`--diameter-mm` to change) |
| Relief | 5x vertical exaggeration: Everest stands 5.2 mm proud (`--exaggeration`) |
| Layout | icosahedron, each face split into 16 tiles: 320 tiles, about 220 mm on a side |
| Data | ETOPO 2022: 30 arc-second terrain (about 0.12 mm on the globe), 0.1 mm mesh |
| Printer | made for a 256 x 256 mm bed (Bambu Lab P2S), PETG |

## How the tiles work

* **Shells.** Each tile is the terrain over a thin, smooth back (at least 4 mm thick), not a solid wedge. The
  back is fitted to the terrain, and neighbouring tiles share exactly the same back along their common edge,
  so the seam walls meet face to face.

  <p align="center"><img src="docs/scandinavia_seam.jpg" width="360"
    alt="The same two tiles laid edge to edge, with the Scandinavian mountains running across the seam"><br>
  <sub>The same two tiles edge to edge: the mountains of Norway and Sweden run straight across the seam.</sub></p>

* **Printed standing.** Each tile stands on one of its side walls, so the terrain is drawn by the outer walls
  of thin layers: no contour steps on gentle slopes. The wall it stands on is chosen to put steep undersides
  where the curvature leans them back.
* **Pairs.** Two tiles stand back to back on one plate, offset so their tops pass each other, braced by one
  fin that snaps off. The generator tries 14 offsets, sliding the tiles both ways, and keeps the one whose fin
  braces them highest (which way is better depends on how lopsided the two tiles stand). Everything that touches
  the print (fins, tabs, pads, seams) is on the hidden backs.
* **Mounting.** Each tile has three 8 x 8 mm steel pins pressed into pockets on its back. The pins land on
  magnets in printed plates at the frame's joints, so a tile pulls straight off and pushes straight back on.
  The pin pockets and the posts around them are shaped to print without supports (45 degree roofs and sides).
* **Labels.** Each tile's number and a north arrow are V-carved into its back; each joint plate and strut
  stalk carries its joint's number.

## Setup

Python 3.10 or newer:

    pip install -r requirements.txt
    python -m geoshell data

`data` downloads ETOPO 2022 into `./data`: the 1 arc-minute GeoTIFF (466 MB), and the 15 arc-second release,
tile by tile, averaged into one 30 arc-second grid (1.9 GB). The 15" tiles are deleted as they are used, so
the disk never holds more than the grid plus one tile. It takes hours; if it stops, run it again and it picks
up where it left off. It needs `curl`.

Memory: a pair at full detail is about 7 million triangles and needs about 5.5 GB while it builds.

## Commands

    python -m geoshell find 46.5 10               # which tile covers a place (prints 00-12: the Alps)
    python -m geoshell tiles 00-12 00-13          # a pair -> build/tiles/shellpair_00-12_00-13_offset..._1fins.3mf
    python -m geoshell tiles 14-11                # one tile on its own, with its own fins
    python -m geoshell tiles 00-12 00-13 --spacing 0.3   # a quick, coarse look
    python -m geoshell tiles 00-12 00-13 --offset 0.2    # slide the tiles by a set amount (default: the best is searched for)
    python -m geoshell hubs                       # build/hubs: hub bodies, caps, lids, and each hub's set of pin plugs
    python -m geoshell joints --tile 00-12        # build/joints: the plates and stalks or spacers under a tile
    python -m geoshell joints --all               # every joint on the globe
    python -m geoshell pinguide                   # build/jigs: guides for gluing pins into older round pockets

Tile ids run from `00-00` to `19-15` (icosahedron face, then tile). Polar tiles (one corner on a pole) are
not supported yet. A pair takes about two minutes to build; the same inputs always give the same files.

Options for every command: `--data-dir` (default `./data`), `--diameter-mm`, `--exaggeration`.

## Printing

These are the settings every tile so far was printed with: Bambu Lab P2S, 0.4 mm nozzle, Textured PEI plate,
Bambu Studio 2.08, Bambu PETG Basic.

**Presets to import:** the [`presets/`](presets) folder has them ready-made for Bambu Studio: in Bambu Studio,
**File > Import > Import Configs...** and pick the three `.json` files. You get two process presets,
"geoshell 0.08mm Vertical Tiles" and "geoshell 0.16mm Vertical Tiles", and a filament preset, "geoshell PETG
Basic". They build on Bambu's own P2S presets, so for another printer, copy the settings from the tables below.

**Layer height:** 0.08 mm for tiles with mountains or rugged coast anywhere on them, even a mostly-sea tile (they
keep their detail); 0.16 mm for open ocean and very flat land (about 40% faster, and gentle slopes print smoother
and glossier).

**Process.** Start from Bambu's **"0.08mm High Quality @BBL P2S"** for both (for 0.16 mm, change only the
layer height and the top layers, so the slower high-quality speeds stay), then change:

| Setting | 0.08 mm | 0.16 mm |
|---|---|---|
| Layer height | 0.08 | 0.16 |
| Wall loops | 3 | 3 |
| Top shell layers | 16 | 8 (the same 1.28 mm) |
| Bottom shell layers | 4 | 4 |
| Sparse infill | 10%, Rectilinear | 10%, Rectilinear |
| Infill combination | on | on |
| Thick bridges | on | on |
| Top surface speed | 100 mm/s | 100 mm/s |
| **Seam position** | **Nearest** | **Nearest** |
| Brim | none | none |
| Supports | off | off |

**Filament:** Bambu PETG Basic, then change: nozzle 240 °C, max fan speed 80%, max volumetric speed
12 mm³/s, slow down for layers under 8 s, scarf seams on all walls. Bed at the PETG default (70 °C).

Notes:

* **Why Seam: Nearest:** the file paints the seams onto the backs, but Bambu Studio's desktop app ignores
  painting in files it didn't write, and the default seam lands on the terrain. Check the seam preview:
  nothing should be on the terrain.
* A land pair at 0.08 mm takes about 13-19 hours and 137-180 g; an ocean pair at 0.16 mm about 8-11 hours and
  170-200 g. Prints have run 5-15% longer than the slicer's estimate.
* The fin and tabs snap off by hand; the marks they leave are on the backs, inside the globe.

## The frame and hardware

* 42 printed hubs (30 six-way, 10 five-way, 2 polar) joined by 120 aluminium struts (16 mm tube). A 4 x 30 mm
  steel pin through each strut end sets its position in its hub; a printed plug on top of each pin, under the
  hub's lid, keeps it centred. M3 x 35 bolts and nuts clamp each hub's cap.
* Joint plates at every tile corner: on a spacer over a hub (M5 x 35 into the hub), or on a stalk clamped to the
  middle of a strut (two M3 x 20, a 4 x 30 locating pin through the strut), held by an M5 screw (x 20 into a
  stalk). Each plate holds 10 x 3 mm magnets on 0.5 mm shims.
* **Adjusting a joint:** every plate sits on an M5 flat washer (sold as 1 mm, about 0.9 mm measured); the stalks
  and spacers are made that much shorter. Take the washer out to lower a joint, add 0.1, 0.2 or 0.5 mm stainless
  shims to raise it, until the seams round it close.
* **Fitting the pins:** each pin pocket is a press fit, no glue: a hexagon 7.9 mm across the flats with a corner up
  (it prints standing without a bridge), running along the pin's own lean, with a flat roof square to the pin.
  Press each 8 mm pin in with a clamp or vice until it sits on the roof. The pocket is as deep as the measured pin
  length (7.85 mm) less 4 mm, so every pin stands out exactly 4 mm. Sizes came from test pieces cut from a real
  tile at its print angle (`standing.POCKET_HEX`, `PIN_LENGTH`). Glued pins drifted out of line too easily;
  `pinguide` still makes the old gluing guides, for tiles with the earlier round 8.4 mm pockets.
* Hole sizes for screws that cut their own thread in PETG and for sliding pins were set with printed test pieces:
  M5 4.6 mm in the hubs, 4.7 mm in the stalks (an M5 x 20's full 13 mm of thread was very hard to drive at 4.6),
  M3 2.7 mm, pins 4.4 mm.
* The joint numbers are V-carved on every plate and up each stalk's stem, 0.7 mm deep, so they read easily.

## Status

What has been printed and works: tile pairs on land at 0.08 mm and on the ocean floor at 0.16 mm (the edges
of neighbouring tiles match in curvature and terrain), the volcano-shaped pin posts, the V-carved labels, the
hub, the screw and pin fits, and the strut clamp, stalk and plates (the first tiles are up on the frame).

The hub passed its load test: hung from one strut for 8 days, the last 4 at about 32 kg (320 N, about 1.5 times the
most any strut carries in the finished globe), with no creep, cracks or wear.

Not yet proven:

* The automatic offset for pairs: every pair printed so far used `--offset 0.2`.
* Polar tiles, the polar hubs' fixings to the axle, and the stand: not in this release.
* The strut specification (lengths and hole positions) is not in this release yet.
* Other sizes: `--diameter-mm 750` builds, but nobody has printed one. The pins, magnets, plates and shell
  thickness stay the same size, so small tiles are relatively thick and their fins short.

## Code

| Module | |
|---|---|
| `geometry.py` | configuration, the tile layout, elevation data, each tile's solid mesh |
| `joints.py` | the joint plan (every tile's base plane and pins) and the joint parts |
| `standing.py` | choosing the wall a tile stands on; pin pockets reshaped for printing standing |
| `shell.py` | the fitted back, posts, labels, cutting the shell, seam painting, 3MF writing |
| `pair.py` | pairs and single tiles: placement, the fin, cleanup |
| `hub.py` | frame hubs, lids, pin plugs |
| `jig.py` | the pin-gluing guide |
| `data.py` | downloading and building the elevation grids |

Elevation data: NOAA National Centers for Environmental Information, ETOPO 2022 15 Arc-Second Global Relief
Model, https://doi.org/10.25921/fd45-gt74

## License

MIT: see `LICENSE`. The ETOPO 2022 data is public domain (NOAA).
