"""Check LibMOON's fixed-step data without importing or extracting archive code."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / "results" / "morl"
TASKS = ("Ant", "HalfCheetah")
ARCHIVE_SHA256 = "3a87b97fcbb59bfb5c38a4c8be281c52231d57afa9a58e9785c88fc814048e27"


def hv(points):
    """Union area of rectangles from (0,0) to each positive return pair."""
    area = height = 0.0
    for x, y in sorted(points, reverse=True):
        if x > 0 and y > height:
            area += x * (y - height)
            height = y
    return area


def close(actual, expected):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError(f"{actual} differs from {expected}")


def read(name):
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def series(row):
    method = "pmgda" if row["sigma"] else row["method"].lower()
    return row["phase"], row["task"], method, float(row["sigma"] or 0)


def table(name, count):
    rows = read(name)
    subset = [r for r in rows if r["phase"] == "test" and r["sigma"] in ("", "0.1")]
    if len(rows) != count or subset != read("comparison/" + name):
        raise ValueError(f"Incomplete table or inconsistent main comparison in {name}")
    return rows


def policies():
    archive = ROOT / "reproduction.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("The pinned reproduction archive has changed")
    pairs = {}
    with ZipFile(archive) as z:
        for name in z.namelist():
            if not name.startswith("raw/"):
                continue
            row = json.loads(z.read(name))
            phase = "validation" if name.startswith("raw/tune/") else "test"
            task = row["environment"].removeprefix("MO-").removesuffix("-v2")
            key = (phase, task, row["method"], row.get("sigma", 0), row["ray"] + 1, row["seed"])
            if key in pairs or row["steps"] != 640 * 2048 or row["step_size"] != 0.0002:
                raise ValueError(f"Unexpected policy {key}")
            pairs[key] = row

    windows = defaultdict(dict)
    for r in table("episodes.csv", 6480):
        key = (*series(r), int(r["ray"]), int(r["seed"]))
        update = int(r["update"])
        if update in windows[key] or update not in range(631, 641):
            raise ValueError(f"Unexpected evaluation {key}, update {update}")
        record = pairs[key]
        obs = record["evaluations"][update - 631]
        close(obs["update"], update)
        close(obs["length"], r["length"])
        close(record["step_size"], r["step_size"])
        for i in (0, 1):
            close(record["weights"][i], r[f"w{i + 1}"])
            close(obs["returns"][i], r[f"L{i + 1}"])
        windows[key][update] = obs["returns"]
    if len(pairs) != 648 or windows.keys() != pairs.keys():
        raise ValueError("Policy grid differs from the raw archive")
    return {key: tuple(map(mean, zip(*window.values()))) for key, window in windows.items()}


def verify():
    values = policies()
    angles = {}
    for r in table("by-ray.csv", 204):
        k = (*series(r), int(r["ray"]))
        n = 6 if k[0] == "test" else 2
        close(n, r["n"])
        points = [values[(*k, s)] for s in (range(6) if n == 6 else (8, 9))]
        for i, axis in enumerate(zip(*points), 1):
            close(mean(axis), r[f"L{i}_mean"])
            close(stdev(axis), r[f"L{i}_std"])
        angle = math.degrees(math.atan2(float(r["w2"]), float(r["w1"])))
        close(angle, r["angle_deg"])
        angles[k] = angle

    scores = defaultdict(dict)
    for r in table("by-seed.csv", 108):
        k, seed = series(r), int(r["seed"])
        points = [values[(*k, ray, seed)] for ray in range(1, 7)]
        error = mean(
            abs(math.degrees(math.atan2(y, x)) - angles[(*k, i)])
            for i, (x, y) in enumerate(points, 1)
        )
        if seed in scores[k]:
            raise ValueError(f"Duplicate score {k} for seed {seed}")
        area = hv(points)
        close(area, r["HV"])
        close(error, r["MAE_deg"])
        baseline = hv([values[(k[0], k[1], "ls", 0, ray, seed)] for ray in range(1, 7)])
        close(baseline, r["LS_HV"])
        close(area / baseline, r["paired_HV_ratio"])
        scores[k][seed] = area, error

    ranking = {}
    for r in read("sigma-search.csv"):
        sigma = float(r["sigma"])
        ratios = []
        for task in TASKS:
            area, err = zip(*scores["validation", task, "pmgda", sigma].values())
            ref = mean(v[0] for v in scores["validation", task, "ls", 0].values())
            ratios.append(mean(area) / ref)
            close(ratios[-1], r[task + "_ratio"])
            close(mean(err), r[task + "_MAE_deg"])
        ranking[sigma] = mean(ratios)
        close(ranking[sigma], r["mean_ratio"])
        if r["selected"] != str(sigma == 0.1):
            raise ValueError("Inconsistent sigma selection")
    if len(ranking) != 11 or max(ranking, key=ranking.get) != 0.1:
        raise ValueError("Unexpected validation winner")
    return scores


if __name__ == "__main__":
    scores = verify()
    print("Checked 648 policies, 6480 evaluations and 11 validation settings. Selected sigma = 0.1")
    for task in TASKS:
        for method, sigma in (("ls", 0), ("mtche", 0), ("pmgda", 0.1)):
            areas, errors = zip(*scores["test", task, method, sigma].values())
            print(
                f"{task:12} {method:6} HV {mean(areas):,.0f} +/- {stdev(areas):,.0f}"
                f"   angle MAE {mean(errors):.2f} deg"
            )
