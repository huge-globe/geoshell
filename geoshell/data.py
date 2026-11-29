"""Download the elevation data: NOAA's ETOPO 2022 (surface: land, ice tops and sea floor).

  * The global 1 arc-minute GeoTIFF (466 MB): the joint plan (base heights and pins) is solved on it.
  * The global 30 arc-second grid (1.9 GB): terrain and backs. Built from the 288 tiles of the 15" release,
    one at a time: each is downloaded, averaged 2 x 2 to 30", written into one int16 grid of whole metres,
    and deleted again, so the disk never holds more than the grid plus one tile (about 200 MB). Resumable:
    finished tiles are listed in the grid's .json, so running it again picks up where it stopped.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

import numpy as np

URL_60S = ("https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/60s_surface_elev_gtif/"
           "ETOPO_2022_v1_60s_N90W180_surface.tif")
URL_15S = "https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/15s/15s_surface_elev_netcdf/"
NR, NC = 180 * 120, 360 * 120


def _curl(url, dest):
    subprocess.run(["curl", "-L", "-s", "--fail", "--max-time", "3600", "-o", dest, url], check=False)
    return os.path.exists(dest) and os.path.getsize(dest) > 100_000


def fetch_60s(data_dir, say=print):
    from .pair import GLOBAL_60S
    path = os.path.join(data_dir, GLOBAL_60S)
    if os.path.exists(path) and os.path.getsize(path) > 400_000_000:
        say(f"{GLOBAL_60S}: already here")
        return path
    say(f"downloading {GLOBAL_60S} (466 MB) ...")
    tmp = path + ".part"
    if not _curl(URL_60S, tmp):
        raise SystemExit(f"download failed: {URL_60S}")
    os.replace(tmp, path)
    return path


def _names(top, left):
    lon = f"{'E' if left >= 0 else 'W'}{abs(left):03d}"
    if top > 0:
        return [f"ETOPO_2022_v1_15s_N{top:02d}{lon}_surface.nc"]
    if top < 0:
        return [f"ETOPO_2022_v1_15s_S{-top:02d}{lon}_surface.nc"]
    return [f"ETOPO_2022_v1_15s_N00{lon}_surface.nc", f"ETOPO_2022_v1_15s_S00{lon}_surface.nc"]


def _readable(path):
    """A complete download opens and reads its last value; a truncated one raises."""
    import h5py
    try:
        with h5py.File(path, "r") as f:
            k = next(k for k in f.keys() if k in ("z", "elevation", "Band1"))
            f[k][-1, -1]
        return True
    except Exception:
        return False


def _fetch_15s(top, left, tmp):
    for attempt in range(6):
        for n in _names(top, left):
            if _curl(URL_15S + n, tmp) and _readable(tmp):
                return tmp
            if os.path.exists(tmp):
                os.remove(tmp)
        time.sleep(min(600, 30 * 2 ** attempt))
    return None


def build_30s(data_dir, say=print):
    """Build (or finish building) the global 30" grid in data_dir."""
    import h5py
    from .pair import GRID_30S
    out, meta_path = os.path.join(data_dir, GRID_30S + ".npy"), os.path.join(data_dir, GRID_30S + ".json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else dict(
        shape=[NR, NC], dtype="int16", units="m", lat_first_row_centre=90 - 1 / 240, dlat=-1 / 120,
        lon_first_col_centre=-180 + 1 / 240, dlon=1 / 120, source="ETOPO 2022 v1 15s surface, averaged 2x2",
        done=[], missing=[])
    grid = np.lib.format.open_memmap(out, mode="r+" if os.path.exists(out) else "w+", dtype=np.int16, shape=(NR, NC))
    tmp = os.path.join(data_dir, "_tile_download.nc")
    todo = [(top, left) for top in range(90, -90, -15) for left in range(-180, 180, 15) if f"{top},{left}" not in meta["done"]]
    say(f"30\" grid: {len(todo)} of 288 tiles to go")
    for top, left in todo:
        path = _fetch_15s(top, left, tmp)
        if path is None:
            meta["missing"] = sorted(set(meta["missing"]) | {f"{top},{left}"})
            json.dump(meta, open(meta_path, "w"))
            say(f"  {top},{left}: not available, will retry next run")
            continue
        with h5py.File(path, "r") as f:
            k = next(k for k in f.keys() if k in ("z", "elevation", "Band1"))
            z = np.asarray(f[k][:], np.float32)
            if f["lat"][0] < f["lat"][-1]:
                z = z[::-1]
        z = z.reshape(z.shape[0] // 2, 2, z.shape[1] // 2, 2).mean(axis=(1, 3))
        r0, c0 = (90 - top) * 120, (left + 180) * 120
        grid[r0:r0 + z.shape[0], c0:c0 + z.shape[1]] = np.round(z).astype(np.int16)
        grid.flush()
        os.remove(path)
        meta["done"].append(f"{top},{left}")
        meta["missing"] = [m for m in meta["missing"] if m != f"{top},{left}"]
        json.dump(meta, open(meta_path, "w"))
        say(f"  {top},{left}: done ({len(meta['done'])}/288)")
    say(f"30\" grid: {len(meta['done'])}/288 tiles" + (f"; missing {meta['missing']}, run again" if meta["missing"] else ", complete"))


def fetch_all(data_dir, say=print):
    os.makedirs(data_dir, exist_ok=True)
    fetch_60s(data_dir, say)
    build_30s(data_dir, say)
