"""Make survey/rosamond.csv from the reflector tables that JPL publishes.

Every reflector has several survey lines; the last one before the image is used.
"""

import csv
import re
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

PAGES = [f"https://uavsar.jpl.nasa.gov/calibration/NISAR_ANC_ROSA_{side}FACING_CORNER_REFLECTORS_002.html"
         for side in ("WEST", "EAST")]
DAY = datetime.fromisoformat(sys.argv[1] if len(sys.argv) > 1 else "2026-04-25")
FIELDS = ["name", "lat", "lon", "height_m", "heading_deg", "tilt_deg", "side_m", "surveyed", "validity", "east_m_s",
          "north_m_s", "up_m_s", "shape"]
latest = {}
for page in PAGES:
    text = re.sub(r"<[^>]*>", " ", urllib.request.urlopen(page, timeout=60).read().decode())
    for line in re.findall(r"N\d\d\w(?:\s*,\s*[-\w.:]+){12}", text):
        row = dict(zip(FIELDS, (v.strip() for v in line.split(","))))
        when = datetime.fromisoformat(row["surveyed"][:19])
        if when <= DAY and (row["name"] not in latest or when >= latest[row["name"]][0]):
            latest[row["name"]] = when, row
target = Path(__file__).parents[1] / "survey" / "rosamond.csv"
with open(target, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, [k for k in FIELDS if k not in ("validity", "shape")], extrasaction="ignore")
    writer.writeheader()
    for when, row in sorted(latest.values(), key=lambda v: v[1]["name"]):
        writer.writerow(row | {"name": f"CR{row['name'][1:3]}", "surveyed": when.date().isoformat()})
print(target, len(latest))
