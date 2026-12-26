"""Make the README figures. Needs: pip install -e ".[figures]" and the output of `sarquality measure`."""

import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from sarquality import point, reflectors, scene
from sarquality.geometry import Camera, moment

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("docs/images")
INK, QUIET, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": QUIET, "axes.labelcolor": INK,
                     "xtick.color": QUIET, "ytick.color": QUIET, "axes.spines.top": False, "axes.spines.right": False})
rows = list(csv.DictReader(open("results/reflectors.csv")))
summary = json.load(open("results/summary.json"))
image, info = scene.load(Path("data/rosamond.npz"))
camera = Camera(info["meta"])


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", color=INK)


def field():
    """Overview with the 13 reflectors, and one of them close up."""
    when = moment(info["meta"]["datetime"])
    survey = {r.name: r for r in reflectors.load(Path("survey/rosamond.csv"), when)}
    down, along = 5, 4  # about 9 m of ground and 6 m of flight path per pixel
    power = cv2.blur((np.abs(image) ** 2).astype(np.float32), (along, down))[down // 2 :: down, along // 2 :: along]
    level = 10 * np.log10(power)
    lo, hi = np.percentile(level, [1, 99.8])
    fig = plt.figure(figsize=(12, 2.9))
    grid = fig.add_gridspec(1, 2, width_ratios=[4.05, 1], wspace=0.1)
    ax = fig.add_subplot(grid[0])
    level = level[:, 30:-5]
    # Turned a quarter so that the row of reflectors runs from left to right
    turned = np.rot90(level, 1)
    height = level.shape[1] + 30
    aspect = (camera.col_step * along) / (camera.row_step * down / np.sin(np.radians(summary["incidence_deg"])))
    ax.imshow(turned, cmap="gray", vmin=lo, vmax=hi, aspect=aspect, interpolation="nearest")
    for r in rows:
        ref = survey[r["name"]]
        v = camera.view(ref.lon, ref.lat, ref.height)
        x = (v.row + float(r["range_error_m"]) / camera.row_step - info["row0"]) / down
        y = height - (v.col + float(r["azimuth_error_m"]) / camera.col_step - info["col0"]) / along
        ax.plot(x, y, "o", ms=15, mfc="none", mec=ORANGE, mew=1.3)
        ax.annotate(r["name"][2:], (x, y), (0, 10), textcoords="offset points", ha="center", color=ORANGE, fontsize=9, fontweight="bold")
    ax.set_xticks([]), ax.set_yticks([])
    title(ax, "13 reflectors on a dry lake bed, imaged from 595 km up")
    best = survey["CR08"]
    v = camera.view(best.lon, best.lat, best.height)
    r, c = round(v.row - info["row0"] + 61.9), round(v.col - info["col0"] + 1.6)
    n = point.HALF
    chip = 20 * np.log10(np.abs(point.zoom(image[r - n : r + n, c - n : c + n].astype(complex), 8)) + 1e-9)
    chip -= chip.max()
    ax = fig.add_subplot(grid[1])
    half_r, half_c = n * camera.row_step, n * camera.col_step
    shown = ax.imshow(np.rot90(chip), cmap="gray", vmin=-45, vmax=0, extent=(-half_r, half_r, -half_c, half_c), aspect="equal")
    ax.set(xlim=(-14, 14), ylim=(-14, 14), xlabel="Metres", xticks=(-10, 0, 10), yticks=(-10, 0, 10))
    title(ax, "CR08 close up")
    bar = fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.05)
    bar.set_label("dB below the peak", color=QUIET, fontsize=9), bar.outline.set_visible(False)
    fig.savefig(OUT / "field.png", dpi=130, bbox_inches="tight", facecolor="white")


def results():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), gridspec_kw={"wspace": 0.34, "width_ratios": [1.15, 1, 1.1]})
    ax = axes[0]
    cut = np.load("data/echoes.npz")["CR08_range"]
    x = (np.arange(len(cut)) - cut.argmax()) / point.ZOOM * camera.row_step
    width = 299_792_458 / 2 / info["meta"]["iceye:processing_bandwidth_range"]
    ideal = np.sinc(x / width) ** 2
    for y, colour, name, weight in ((ideal, ORANGE, "Theory", 1.2), (cut / cut.max(), BLUE, "Measured", 2)):
        ax.plot(x, 10 * np.log10(y + 1e-9), color=colour, lw=weight, label=name)
    ax.set(xlim=(-6, 6), ylim=(-42, 2), xlabel="Slant range from the peak (m)", ylabel="Power (dB)")
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], frameon=False, loc="upper right", fontsize=9, handlelength=1.2, borderaxespad=0)
    title(ax, "Echo of CR08")

    ax = axes[1]
    along = np.array([float(r["azimuth_error_m"]) for r in rows]) - summary["azimuth_error_mean_m"]
    across = np.array([float(r["range_error_m"]) for r in rows]) - summary["range_error_mean_m"]
    ax.axhline(0, color=GRID, lw=1, zorder=0), ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.plot(100 * along, 100 * across, "o", ms=8, color=BLUE, mec="white", mew=1.5)
    ax.set(xlim=(-40, 40), ylim=(-40, 40), xlabel="Along the flight path (cm)", ylabel="Slant range (cm)", aspect="equal")
    title(ax, "Position after one shift for all")

    ax = axes[2]
    order = sorted(rows, key=lambda r: float(r["measured_minus_expected_db"]))
    value = [float(r["measured_minus_expected_db"]) for r in order]
    new = [r["name"] in ("CR08", "CR11") for r in order]
    ax.hlines(range(len(order)), 0, value, color=GRID, lw=2, zorder=0)
    for flag, colour, name in ((True, BLUE, "New in 2022"), (False, ORANGE, "Others")):
        ax.plot([v for v, n in zip(value, new) if n == flag], [i for i, n in enumerate(new) if n == flag], "o", ms=8, color=colour, label=name)
    ax.axvline(0, color=QUIET, lw=1)
    ax.set_yticks(range(len(order)), [r["name"] for r in order], fontsize=8.5), ax.tick_params(axis="y", length=0)
    ax.set(xlabel="Measured minus calculated (dB)\n0 = mean of the two new ones", xlim=(-26, 4))
    ax.set_ylim(-1.9, len(order) - 0.4)
    ax.legend(frameon=False, ncols=2, columnspacing=1, loc="lower left", bbox_to_anchor=(0.0, -0.01), fontsize=9, handletextpad=0.2)
    title(ax, "Reflectors are not equally bright")
    fig.savefig(OUT / "results.png", dpi=130, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    field()
    results()
