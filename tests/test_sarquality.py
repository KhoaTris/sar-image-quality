import csv
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from sarquality import point, reflectors, report, scene
from sarquality.geometry import TO_ECEF, Camera, dry_air_delay, moment

START = datetime(2026, 1, 1, tzinfo=timezone.utc)
RNG = np.random.default_rng(3)


def meta():
    """A satellite that passes 600 km above 15 E, flying north on a circle."""
    states = []
    radius, speed = 6_971_000.0, 7500.0
    for k in range(40):
        t = -1 + k * 0.3
        a = np.radians(20.0) + speed * t / radius
        lon = np.radians(15.0)
        where = radius * np.array([np.cos(a) * np.cos(lon), np.cos(a) * np.sin(lon), np.sin(a)])
        moves = speed * np.array([-np.sin(a) * np.cos(lon), -np.sin(a) * np.sin(lon), np.cos(a)])
        states.append(dict(time=(START + timedelta(seconds=t)).isoformat(), position=where.tolist(), velocity=moves.tolist()))
    return {"iceye:orbit_states": states, "iceye:zero_doppler_start_datetime": START.isoformat(),
            "iceye:zero_doppler_end_datetime": (START + timedelta(seconds=10)).isoformat(), "proj:shape": [4000, 50001],
            "iceye:range_near": 600_000.0, "sar:pixel_spacing_range": 0.6, "sar:pixel_spacing_azimuth": 1.4,
            "datetime": START.isoformat(), "sar:center_frequency": 9.65e9, "iceye:processing_bandwidth_range": 212e6,
            "iceye:processing_bandwidth_azimuth": 2500.0, "iceye:filename": "made_up.tif", "iceye:calibration_factor": 1.0}


def echo(shape, row, col, band=(0.8, 0.5), amplitude=1.0):
    """Ideal point target: a sinc in both directions, with a linear phase as in a real image."""
    r, c = np.arange(shape[0]) - row, np.arange(shape[1]) - col
    return amplitude * np.outer(np.sinc(band[0] * r), np.sinc(band[1] * c)) * np.exp(0.7j)


def test_ideal_point_target():
    e = point.measure(echo((160, 160), 80.3, 77.6), 80, 78)
    assert (e.row, e.col) == (pytest.approx(80.3, abs=0.04), pytest.approx(77.6, abs=0.04))
    assert e.width == (pytest.approx(0.8859 / 0.8, rel=0.02), pytest.approx(0.8859 / 0.5, rel=0.02))
    assert e.pslr == (pytest.approx(-13.3, abs=0.3), pytest.approx(-13.3, abs=0.3))
    assert e.energy == pytest.approx(1 / (0.8 * 0.5), rel=0.03)  # Parseval


def test_spectrum_that_is_not_centred_does_not_matter():
    image = echo((160, 160), 80, 80) * np.exp(2j * np.pi * 0.31 * np.arange(160))[None]
    e = point.measure(image, 80, 80)
    assert e.width[1] == pytest.approx(0.8859 / 0.5, rel=0.02)


def test_weak_target_in_noise_is_reported_as_weak():
    noise = (RNG.normal(size=(160, 160)) + 1j * RNG.normal(size=(160, 160))) / np.sqrt(2)
    assert point.measure(noise + echo((160, 160), 80, 80, amplitude=100), 80, 80).contrast == pytest.approx(40, abs=1)


def test_camera_finds_a_point_put_in_front_of_it():
    camera = Camera(meta())
    v = camera.view(18.0, 20.4, 100.0)
    t = v.col * camera.line_time
    sight = np.array(TO_ECEF.transform(18.0, 20.4, 100.0)) - camera.position(t)
    assert abs(sight @ camera.velocity(t)) < 1e-2
    assert np.linalg.norm(sight) == pytest.approx(v.slant_range, abs=1e-6)
    assert 250 < v.azimuth < 290  # the radar is west of the point
    assert camera.view(18.0, 20.4, 200.0).row < v.row  # higher ground is closer to the radar


def test_trihedral_seen_along_its_axis_is_the_textbook_value():
    straight = 90 - np.degrees(np.arctan(1 / np.sqrt(2)))
    rcs = reflectors.expected_rcs(2.4384, 0, 260, straight, 260, 0.0310666)
    assert rcs == pytest.approx(4 * np.pi * 2.4384**4 / (3 * 0.0310666**2), rel=1e-6)
    assert reflectors.expected_rcs(2.4384, 10, 260, straight - 10, 260, 0.0310666) == pytest.approx(rcs, rel=1e-6)
    assert reflectors.expected_rcs(2.4384, 0, 260, straight, 280, 0.0310666) < rcs
    assert reflectors.expected_rcs(2.4384, 0, 80, straight, 260, 0.0310666) == 0


def test_survey_moves_with_the_plate(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("name,lat,lon,height_m,heading_deg,tilt_deg,side_m,surveyed,east_m_s,north_m_s,up_m_s\n"
                 "CR01,34.8,-118.0,661,350,12,2.4384,2024-01-01,-1e-9,0,0\n")
    r = reflectors.load(f, datetime(2025, 1, 1, tzinfo=timezone.utc))[0]
    moved = np.radians(r.lon + 118.0) * reflectors.EARTH * np.cos(np.radians(34.8))
    assert moved == pytest.approx(-0.0316, abs=0.001)
    assert r.facing == 80


def test_times_with_any_number_of_digits():
    assert moment("2026-04-25T22:23:01.93835Z").microsecond == 938350
    assert moment("2026-04-25T22:23:01Z").timestamp() == moment("2026-04-25T22:23:01+00:00").timestamp()


def test_air_delay():
    assert dry_air_delay(0, 0) == pytest.approx(2.31, abs=0.01)
    assert dry_air_delay(661, 18.95) == pytest.approx(2.25, abs=0.02)


def test_whole_chain_finds_a_known_shift(tmp_path):
    m = meta()
    camera = Camera(m)
    names = ["CR08", "CR11", "CR12", "CR13"]
    places = [(18.0, 20.40, 100.0), (18.004, 20.401, 100.0), (18.008, 20.402, 100.0), (18.012, 20.403, 100.0)]
    views = [camera.view(*p) for p in places]
    r0, c0 = int(min(v.row for v in views)) - 300, int(min(v.col for v in views)) - 300
    shape = int(max(v.row for v in views)) + 300 - r0, int(max(v.col for v in views)) + 300 - c0
    image = (RNG.normal(size=shape) + 1j * RNG.normal(size=shape)) / np.sqrt(2)
    for v in views:
        r, c = v.row - r0 + 20 / 0.6, v.col - c0 - 7 / 1.4  # 20 m too far, 7 m too early
        i, j = round(r) - 60, round(c) - 60
        image[i : i + 120, j : j + 120] += echo((120, 120), r - i, c - j, amplitude=300)
    amplitude, phase = np.abs(image), np.angle(image)
    dn = np.stack([amplitude / 0.01, (phase + np.pi) / 1e-4]).round().astype(np.uint16)
    np.savez(tmp_path / "part.npz", dn=dn, info=json.dumps(dict(row0=r0, col0=c0, scales=[0.01, 1e-4],
                                                                offsets=[0.0, -np.pi], meta=m)))
    with open(tmp_path / "s.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("name,lat,lon,height_m,heading_deg,tilt_deg,side_m,surveyed,east_m_s,north_m_s,up_m_s".split(","))
        for n, (lon, lat, h) in zip(names, places):
            w.writerow([n, lat, lon, h, 180, 10, 2.4, "2026-01-01", 0, 0, 0])
    s = report.measure(tmp_path / "part.npz", tmp_path / "s.csv", tmp_path)
    assert s["used"] == 4
    assert s["range_error_mean_m"] == pytest.approx(20, abs=0.03)
    assert s["azimuth_error_mean_m"] == pytest.approx(-7, abs=0.05)
    assert s["range_error_spread_m"] < 0.03
    assert s["reference_reflectors_differ_db"] < 0.3


def test_load_turns_scaled_integers_into_complex(tmp_path):
    info = dict(row0=0, col0=0, scales=[0.5, 1e-4], offsets=[0.0, -np.pi], meta={})
    dn = np.stack([np.full((4, 4), 200), np.full((4, 4), round(1.5 * np.pi / 1e-4))]).astype(np.uint16)
    np.savez(tmp_path / "a.npz", dn=dn, info=json.dumps(info))
    assert scene.load(tmp_path / "a.npz")[0][0, 0] == pytest.approx(100j, abs=0.02)
