"""Shape of the echo of one point target: width, sidelobes, energy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ZOOM = 16
HALF = 32  # half size of the chip in pixels


@dataclass(frozen=True)
class Echo:
    row: float
    col: float
    peak: float  # amplitude
    contrast: float  # peak power over background power, dB
    width: tuple[float, float]  # 3 dB width in pixels (rows, cols)
    pslr: tuple[float, float]  # highest sidelobe against the peak, dB
    islr: tuple[float, float]  # energy in the sidelobes against the main lobe, dB
    energy: float  # sum of |amplitude|^2 of the echo without the background, in pixels
    profiles: tuple[np.ndarray, np.ndarray]  # power cuts through the peak, ZOOM samples per pixel


def zoom(chip: np.ndarray, factor: int = ZOOM) -> np.ndarray:
    """Exact interpolation of a band-limited complex image (zero padding of the spectrum)."""
    for axis in (0, 1):
        n = chip.shape[axis]
        spectrum = np.fft.fft(chip, axis=axis)
        # the middle of the spectrum need not be at zero: turn it there first
        power = (np.abs(spectrum) ** 2).sum(1 - axis)
        middle = np.angle((power * np.exp(2j * np.pi * np.arange(n) / n)).sum()) / (2 * np.pi)
        shape = [1, 1]
        shape[axis] = n
        chip = chip * np.exp(-2j * np.pi * middle * np.arange(n)).reshape(shape)
        spectrum = np.fft.fftshift(np.fft.fft(chip, axis=axis), axes=axis)
        before = (n * factor - n) // 2
        pad = [(0, 0), (0, 0)]
        pad[axis] = (before, n * factor - n - before)
        chip = np.fft.ifft(np.fft.ifftshift(np.pad(spectrum, pad), axes=axis), axis=axis) * factor
    return chip


def _width(power: np.ndarray, top: int) -> float:
    """Distance between the two half-power points, in samples."""
    half = power[top] / 2
    right = top + int(np.argmax(power[top:] < half))
    left = top - int(np.argmax(power[top::-1] < half))
    r = right - (half - power[right]) / (power[right - 1] - power[right])
    l = left + (half - power[left]) / (power[left + 1] - power[left])
    return float(r - l)


def _lobes(power: np.ndarray, top: int, reach: int) -> tuple[float, float]:
    """Peak and energy of the sidelobes; the main lobe ends at the first minimum on each side."""
    right = top + 1
    while right < len(power) - 1 and power[right + 1] < power[right]:
        right += 1
    left = top - 1
    while left > 0 and power[left - 1] < power[left]:
        left -= 1
    lo, hi = max(top - reach, 0), min(top + reach + 1, len(power))
    side = np.concatenate([power[lo:left], power[right:hi]])
    return 10 * np.log10(side.max() / power[top]), 10 * np.log10(side.sum() / power[left:right].sum())


def measure(image: np.ndarray, row: float, col: float, search: int = 8, reach: int = 20) -> Echo:
    """Measure the brightest point within ``search`` pixels of (row, col)."""
    r, c = round(row), round(col)
    near = np.abs(image[r - search : r + search + 1, c - search : c + search + 1])
    i, j = np.unravel_index(near.argmax(), near.shape)
    r, c = r - search + int(i), c - search + int(j)
    if r - HALF < 0 or c - HALF < 0 or r + HALF > image.shape[0] or c + HALF > image.shape[1]:
        raise ValueError("the target is too close to the edge of the image part")
    chip = image[r - HALF : r + HALF, c - HALF : c + HALF].astype(np.complex128)
    power = np.abs(zoom(chip)) ** 2
    around = np.s_[(HALF - 2) * ZOOM : (HALF + 3) * ZOOM]
    k = np.unravel_index(power[around, around].argmax(), (5 * ZOOM, 5 * ZOOM))
    top = [(HALF - 2) * ZOOM + int(v) for v in k]
    # Background: the four corners of the chip, away from the cross that the sidelobes draw
    raw = np.abs(chip) ** 2
    q = HALF // 2
    background = float(np.mean([raw[a, b].mean() for a in (np.s_[:q], np.s_[-q:]) for b in (np.s_[:q], np.s_[-q:])]))
    cuts = power[:, top[1]], power[top[0], :]
    lobes = [_lobes(p, t, reach * ZOOM) for p, t in zip(cuts, top)]
    peak = power[top[0], top[1]]
    return Echo(r - HALF + top[0] / ZOOM, c - HALF + top[1] / ZOOM, float(np.sqrt(peak)),
                float(10 * np.log10(peak / background)), (_width(cuts[0], top[0]) / ZOOM, _width(cuts[1], top[1]) / ZOOM),
                (lobes[0][0], lobes[1][0]), (lobes[0][1], lobes[1][1]),
                float((raw - background).sum()), cuts)
