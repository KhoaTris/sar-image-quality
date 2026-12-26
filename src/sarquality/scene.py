"""Read the reflector field out of the complex image without downloading the whole file."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from .geometry import Camera

URL = ("https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/data/stripmap/"
       "ICEYE_9QHN18_20260425T222259Z_9575687_X75_SM/ICEYE_9QHN18_20260425T222259Z_9575687_X75_SM_SLC.tif")


def download(target: Path, corners: list[tuple[float, float, float]], url: str = URL, margin: int = 300) -> dict:
    """Save the part of the image around the given points (lon, lat, height), as stored: scaled integers."""
    path = f"/vsicurl/{url}" if url.startswith("http") else url
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(path) as src:
        meta = json.loads(src.tags()["ICEYE_PROPERTIES"])
        camera = Camera(meta)
        views = [camera.view(*p) for p in corners]
        rows, cols = [v.row for v in views], [v.col for v in views]
        r0, c0 = max(int(min(rows)) - margin, 0), max(int(min(cols)) - margin, 0)
        r1, c1 = min(int(max(rows)) + margin, src.height), min(int(max(cols)) + margin, src.width)
        dn = src.read(window=Window(c0, r0, c1 - c0, r1 - r0))
        info = dict(row0=r0, col0=c0, scales=src.scales, offsets=src.offsets, meta=meta)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, dn=dn, info=json.dumps(info))
    return info


def load(path: Path) -> tuple[np.ndarray, dict]:
    """Complex image part and its description. Band 1 is the amplitude, band 2 the phase."""
    with np.load(path) as f:
        dn, info = f["dn"], json.loads(str(f["info"]))
    amplitude, phase = (dn[k].astype(np.float32) * info["scales"][k] + info["offsets"][k] for k in (0, 1))
    return (amplitude * np.exp(1j * phase)).astype(np.complex64), info
