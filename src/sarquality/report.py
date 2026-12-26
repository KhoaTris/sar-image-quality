"""Compare what the image shows with what the survey says."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import point, reflectors, scene
from .geometry import LIGHT, Camera, dry_air_delay, moment

GOOD = 25.0  # dB above the background: below this the position is not precise
REFERENCE = ("CR08", "CR11")  # new in 2022 and by far the brightest; the others return less than the calculation says


def first_offset(image: np.ndarray, expected: list[tuple[float, float]], reach: int = 120) -> tuple[int, int]:
    """One shift for the whole field: stack the surroundings of all expected points, the common peak stands out."""
    total = np.zeros((2 * reach + 1, 2 * reach + 1))
    for r, c in expected:
        r, c = round(r), round(c)
        part = np.abs(image[r - reach : r + reach + 1, c - reach : c + reach + 1])
        if part.shape == total.shape:
            total += np.minimum(part / np.median(part), 20)  # no single target may decide alone
    k = np.unravel_index(total.argmax(), total.shape)
    return int(k[0]) - reach, int(k[1]) - reach


def db(value: float) -> float:
    return float(10 * np.log10(value))


def measure(part: Path, survey: Path, results: Path) -> dict:
    image, info = scene.load(part)
    meta = info["meta"]
    camera = Camera(meta)
    when = moment(meta["datetime"])
    wavelength = LIGHT / meta["sar:center_frequency"]
    field = []
    for ref in reflectors.load(survey, when):
        view = camera.view(ref.lon, ref.lat, ref.height)
        rcs = reflectors.expected_rcs(ref.side, ref.tilt, ref.facing, view.incidence, view.azimuth, wavelength)
        field.append((ref, view, rcs, (view.row - info["row0"], view.col - info["col0"])))
    seen = [f for f in field if f[2] > 0]
    shift = first_offset(image, [f[3] for f in seen])
    rows, echoes = [], {}
    for ref, view, rcs, (r, c) in seen:
        e = point.measure(image, r + shift[0], c + shift[1])
        echoes[ref.name] = e
        rows.append(dict(
            name=ref.name, contrast_db=round(e.contrast, 1),
            range_error_m=round((e.row - r) * camera.row_step, 3), azimuth_error_m=round((e.col - c) * camera.col_step, 3),
            range_width_m=round(e.width[0] * camera.row_step, 3), azimuth_width_m=round(e.width[1] * camera.col_step, 3),
            range_pslr_db=round(e.pslr[0], 1), azimuth_pslr_db=round(e.pslr[1], 1),
            range_islr_db=round(e.islr[0], 1), azimuth_islr_db=round(e.islr[1], 1),
            expected_rcs_dbsm=round(db(rcs), 1), energy=e.energy * camera.row_step * camera.col_step, rcs=rcs))
    # Radar brightness = K * amplitude^2, and brightness summed over the area of the echo is the cross-section
    k = {r["name"]: r["rcs"] / r["energy"] for r in rows}
    constant = float(np.exp(np.mean([np.log(k[n]) for n in REFERENCE])))
    for r in rows:
        r["measured_minus_expected_db"] = round(db(constant * r["energy"] / r["rcs"]), 1)
        del r["energy"], r["rcs"]
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "reflectors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader(), w.writerows(rows)
    good = [r for r in rows if r["contrast_db"] >= GOOD]
    sharp = [r for r in rows if r["name"] in REFERENCE]
    value = lambda key, rows=good: np.array([r[key] for r in rows])
    middle = seen[len(seen) // 2]
    across, along = value("range_error_m"), value("azimuth_error_m")
    ground = db(constant * float(np.median(np.abs(image) ** 2)) / np.log(2) * np.sin(np.radians(middle[1].incidence)))
    summary = dict(
        image=meta["iceye:filename"], reflectors_facing_the_radar=len(seen), used=len(good),
        incidence_deg=round(middle[1].incidence, 2),
        range_error_mean_m=round(float(across.mean()), 3), range_error_spread_m=round(float(across.std(ddof=1)), 3),
        azimuth_error_mean_m=round(float(along.mean()), 3), azimuth_error_spread_m=round(float(along.std(ddof=1)), 3),
        dry_air_delay_m=round(dry_air_delay(middle[0].height, middle[1].incidence), 2),
        range_width_m=round(float(value("range_width_m", sharp).mean()), 3),
        range_width_theory_m=round(0.8859 * LIGHT / 2 / meta["iceye:processing_bandwidth_range"], 3),
        azimuth_width_m=round(float(value("azimuth_width_m", sharp).mean()), 3),
        azimuth_width_theory_m=round(0.8859 * camera.col_step / camera.line_time / meta["iceye:processing_bandwidth_azimuth"], 3),
        range_pslr_db=round(float(value("range_pslr_db", sharp).mean()), 1),
        azimuth_pslr_db=round(float(value("azimuth_pslr_db", sharp).mean()), 1),
        range_islr_db=round(float(value("range_islr_db", sharp).mean()), 1),
        azimuth_islr_db=round(float(value("azimuth_islr_db", sharp).mean()), 1),
        calibration_constant_measured=constant, calibration_factor_in_file=meta["iceye:calibration_factor"],
        reference_reflectors_differ_db=round(abs(db(k[REFERENCE[0]] / k[REFERENCE[1]])), 2),
        typical_ground_sigma0_db=round(ground, 1))
    (results / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    np.savez_compressed(part.parent / "echoes.npz", **{f"{n}_{a}": e.profiles[i] for n, e in echoes.items()
                                                       for i, a in enumerate(("range", "azimuth"))})
    return summary
