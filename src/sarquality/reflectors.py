"""Surveyed corner reflectors: position on the day of the image and expected brightness."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EARTH = 6_378_137.0


@dataclass(frozen=True)
class Reflector:
    name: str
    lat: float
    lon: float
    height: float  # above the ellipsoid
    facing: float  # compass direction of the open side
    tilt: float  # how far the base plate leans back
    side: float  # inner edge in metres


def load(path: Path, when: datetime) -> list[Reflector]:
    """Read the survey and move every point with the ground (plate motion) to the day of the image."""
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        lat, lon = float(r["lat"]), float(r["lon"])
        age = (when - datetime.fromisoformat(r["surveyed"]).replace(tzinfo=timezone.utc)).total_seconds()
        lat += np.degrees(float(r["north_m_s"]) * age / EARTH)
        lon += np.degrees(float(r["east_m_s"]) * age / (EARTH * np.cos(np.radians(lat))))
        # The survey gives the heading of an aircraft that looks to its left; the open side faces the aircraft
        facing = (float(r["heading_deg"]) + 90) % 360
        out.append(Reflector(r["name"], float(lat), float(lon), float(r["height_m"]) + float(r["up_m_s"]) * age, facing,
                             float(r["tilt_deg"]), float(r["side_m"])))
    return out


def expected_rcs(side: float, tilt: float, facing: float, incidence: float, azimuth: float, wavelength: float) -> float:
    """Radar cross-section in m2 of a perfect triangular trihedral seen from the front; 0 from behind.

    Geometrical optics: c1 <= c2 <= c3 are the direction cosines of the line of sight along the three edges.
    """
    up = np.radians(90 - incidence)
    turn = np.radians((azimuth - facing + 180) % 360 - 180)
    if np.cos(turn) <= 0:
        return 0.0
    ahead, sideways, high = np.cos(up) * np.cos(turn), np.cos(up) * np.sin(turn), np.sin(up)
    lean = np.radians(tilt)  # the opening is raised, so seen from the reflector the radar is lower
    forward, normal = ahead * np.cos(lean) + high * np.sin(lean), -ahead * np.sin(lean) + high * np.cos(lean)
    c1, c2, c3 = np.sort([(forward + sideways) / np.sqrt(2), (forward - sideways) / np.sqrt(2), normal])
    if c1 <= 0:
        return 0.0
    total = c1 + c2 + c3
    area = 4 * c1 * c2 / total if c1 + c2 <= c3 else total - 2 / total
    return float(4 * np.pi * side**4 / wavelength**2 * area**2)
