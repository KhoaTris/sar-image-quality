"""Read the calibration factor of every stripmap image in the open archive (about 150 small files, one minute)."""

import csv
import json
import statistics
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = "https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/"


def read(url: str) -> dict:
    # The links in the catalogue leave out the region, which some networks do not follow
    with urllib.request.urlopen(ROOT + url.split(".amazonaws.com/")[1], timeout=60) as f:
        return json.load(f)


def factor(item_url: str) -> tuple | None:
    item = read(item_url)
    if "slc-json" not in item["assets"]:
        return None
    meta = read(item["assets"]["slc-json"]["href"])
    meta = meta.get("properties", meta)
    return item["id"], item["properties"]["platform"], item["properties"]["datetime"][:10], meta["iceye:calibration_factor"]


links = read(ROOT + "collections/iceye-sar.json")["links"]
urls = [v["href"] for v in links if v["rel"] == "item" and v["href"].endswith("_SM.json")]
with ThreadPoolExecutor(16) as pool:
    rows = sorted((r for r in pool.map(factor, urls) if r), key=lambda r: -r[3])
with open(Path(__file__).parents[1] / "results" / "calibration_factors.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "satellite", "date", "calibration_factor"])
    writer.writerows(rows)
print(f"{len(rows)} stripmap images, middle value {statistics.median(r[3] for r in rows):.3g}")
print("highest:", *rows[:5], sep="\n  ")
