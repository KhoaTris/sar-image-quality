"""Where should a point on the ground appear in the image? Answered with the satellite orbit."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from pyproj import Transformer
from scipy.interpolate import CubicHermiteSpline

LIGHT = 299_792_458.0
TO_ECEF = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)


def moment(text: str) -> datetime:
    """The files cut off zeros at the end of the seconds, which older Python versions do not accept."""
    micro = np.datetime64(text.removesuffix("Z").removesuffix("+00:00"), "us")
    return micro.astype(datetime).replace(tzinfo=timezone.utc)


def seconds(text: str) -> float:
    return moment(text).timestamp()


@dataclass(frozen=True)
class View:
    row: float  # across the track (slant range)
    col: float  # along the track (azimuth)
    slant_range: float
    incidence: float  # degrees from the vertical
    azimuth: float  # compass direction from the point to the radar, degrees


class Camera:
    """Orbit and timing of one single look complex image."""

    def __init__(self, meta: dict):
        states = meta["iceye:orbit_states"]
        self.start = seconds(meta["iceye:zero_doppler_start_datetime"])
        time = np.array([seconds(s["time"]) for s in states]) - self.start
        self.position = CubicHermiteSpline(time, [s["position"] for s in states], [s["velocity"] for s in states])
        self.velocity = self.position.derivative()
        self.columns = meta["proj:shape"][1]
        self.line_time = (seconds(meta["iceye:zero_doppler_end_datetime"]) - self.start) / (self.columns - 1)
        self.near = meta["iceye:range_near"]
        self.row_step = meta["sar:pixel_spacing_range"]
        self.col_step = meta["sar:pixel_spacing_azimuth"]

    def view(self, lon: float, lat: float, height: float) -> View:
        """The radar sees a point at the moment it is exactly at right angles to the flight path."""
        point = np.array(TO_ECEF.transform(lon, lat, height))
        t = self.line_time * self.columns / 2
        for _ in range(30):
            v = self.velocity(t)
            step = (point - self.position(t)) @ v / (v @ v)
            t += step
            if abs(step) < 1e-10:
                break
        sight = self.position(t) - point
        distance = float(np.linalg.norm(sight))
        a, b = np.radians([lon, lat])
        up = np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
        east = np.array([-np.sin(a), np.cos(a), 0])
        north = np.cross(up, east)
        return View((distance - self.near) / self.row_step, t / self.line_time, distance,
                    float(np.degrees(np.arccos(sight @ up / distance))),
                    float(np.degrees(np.arctan2(sight @ east, sight @ north)) % 360))


def dry_air_delay(height: float, incidence: float) -> float:
    """Extra path in metres because radar waves are slower in air (standard pressure, water vapour left out)."""
    pressure = 1013.25 * (1 - 2.25577e-5 * height) ** 5.25588
    return 0.0022768 * pressure / np.cos(np.radians(incidence))
