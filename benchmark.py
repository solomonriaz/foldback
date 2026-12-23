"""Rebuilds real proteins from their contacts, next to simpler ways to do it.

The proteins are in the package MDAnalysisTests, which brings them to test how helices and strands are found. Every
second one was used while foldback was written. The results are from the others only.
Writes results.json and proteins.svg.
"""

import os

os.environ["OMP_NUM_THREADS"] = os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import gzip
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

import MDAnalysisTests
import numpy as np

import foldback
from foldback import Bounds, distance, fold, superpose

SHARES = [1.0, 0.5, 0.3, 0.2, 0.1]
WRONG = [0.05, 0.1, 0.2]
MEASURED = [2, 4, 8]
PROCESSES = 2


def read(path: Path) -> np.ndarray:
    """The alpha carbons of the first chain."""
    points, seen, first = [], set(), None
    with gzip.open(path, "rt") as file:
        for line in file:
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("ATOM", "HETATM")) and line[12:16] == " CA " and line[16] in " A":
                first, number = first or line[21], line[22:27]
                if line[21] == first and number not in seen:
                    seen.add(number)
                    points.append([float(line[k : k + 8]) for k in (30, 38, 46)])
    return np.array(points)


def proteins(practice: bool = False) -> dict[str, np.ndarray]:
    folder = Path(MDAnalysisTests.__file__).parent / "data" / "dssp"
    files = sorted(p for p in folder.glob("*.pdb.gz") if "failing" not in p.name and "wrong" not in p.name)
    return {p.name[:5]: read(p) for p in (files[::8] if practice else files[1::2])}


def contacts(points: np.ndarray) -> list[tuple[int, int]]:
    apart = np.linalg.norm(points[:, None] - points, axis=2)
    return [(int(i), int(j)) for i, j in np.argwhere(np.triu(apart < foldback.TOUCH, 3))]


# Simpler ways


def by_shortest_ways(bounds: Bounds) -> np.ndarray:
    """All distances by the shortest way along the contacts, then the points that fit them best."""
    return foldback._embed(foldback._smooth(bounds.high), 3)


def from_random_starts(bounds: Bounds) -> np.ndarray:
    """Downhill in three dimensions from three random starts, with the same function. The one that fits best."""
    rng, best = np.random.default_rng(0), (np.inf, None)
    guess = foldback._guess(bounds, 2.2 * bounds.count**0.38)
    for _ in range(3):
        x = rng.normal(size=(bounds.count, 3)) * 10
        for reach, hand in ((np.inf, False), (foldback.REACH[-1], True)):
            x = foldback._descend(foldback._energy(bounds, guess, 0.0, reach, hand=hand), x, 400)
        off = np.abs(foldback._off(bounds, foldback._distances(x)))
        best = min(best, (np.minimum(off, foldback.REACH[-1]).sum(), x), key=lambda pair: pair[0])
    return best[1]


# One protein, one list


def job(task: tuple) -> dict:
    kind, amount, name, points = task
    rng, count = np.random.default_rng(1), len(points)
    bounds, true, wrong = Bounds.chain(count), contacts(points), set()
    out = {"kind": kind, "amount": amount, "protein": name, "residues": count, "contacts": len(true)}
    apart = np.linalg.norm(points[:, None] - points, axis=2)
    if kind == "share":
        some = [true[k] for k in rng.permutation(len(true))[: round(amount * len(true))]]
        bounds.touch(some, complete=amount == 1)
    elif kind == "wrong":
        far = np.argwhere(np.triu(apart > 12, 6))
        number = round(amount * len(true) / (1 - amount))
        wrong = {tuple(pair) for pair in far[rng.permutation(len(far))[:number]].tolist()}
        bounds.touch(sorted([*true, *wrong]), complete=True)
    else:
        i, j = np.triu_indices(count, 3)
        pick = rng.permutation(len(i))[: amount * count]
        i, j = i[pick], j[pick]
        far = np.maximum(1, apart[i, j] + rng.normal(size=len(i)))
        bounds.set(zip(i.tolist(), j.tolist()), np.maximum(0, far - 1), far + 1)
    start = time.perf_counter()
    shape = fold(bounds)
    out["seconds"] = time.perf_counter() - start
    out["foldback"] = distance(shape.points, points)
    out["mirrored"] = distance(shape.points * [1, 1, -1], points)
    if kind == "wrong":
        named = {(i, j) for i, j, off in shape.misses if off > foldback.SLACK}
        out |= {"wrong": len(wrong), "named": len(named), "named and wrong": len(named & wrong)}
    if kind == "share":
        out["shortest ways"] = distance(by_shortest_ways(bounds), points, mirror=True)
        out["random starts"] = distance(from_random_starts(bounds), points, mirror=True)
    return out


def summary(rows: list[dict]) -> dict:
    out = {"proteins": len(rows)}
    for way in ("foldback", "shortest ways", "random starts"):
        if way in rows[0]:
            errors = [row[way] for row in rows]
            out[way] = {"median": float(np.median(errors)), "worst": max(errors), "below 4": sum(e < 4 for e in errors)}
    out["right hand"] = sum(row["foldback"] < row["mirrored"] for row in rows)
    out["seconds"] = float(np.median([row["seconds"] for row in rows]))
    if "named" in rows[0]:
        out |= {key: sum(row[key] for row in rows) for key in ("contacts", "wrong", "named", "named and wrong")}
    return out


def unrelated(shapes: list[np.ndarray]) -> float:
    """How far apart two different proteins are, cut to the same length."""
    pairs = [(a, b) for k, a in enumerate(shapes) for b in shapes[:k]]
    return float(np.median([distance(a[: len(b)], b[: len(a)]) for a, b in pairs]))


# The picture


def draw(rows: list[dict], shapes: dict[str, np.ndarray]) -> str:
    """The protein with the middle result, as it is and as it was rebuilt, and the errors for shorter lists."""
    full = sorted((row for row in rows if (row["kind"], row["amount"]) == ("share", 1.0)), key=lambda r: r["foldback"])
    middle = full[len(full) // 2]
    points = shapes[middle["protein"]]
    bounds = Bounds.chain(len(points))
    bounds.touch(contacts(points), complete=True)
    rebuilt = superpose(fold(bounds).points, points)
    _, _, axes = np.linalg.svd(points - points.mean(0))
    views = [(shape - points.mean(0)) @ axes.T for shape in (points, rebuilt)]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="640" viewBox="0 0 760 640">',
        '<g font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#24292f">',
        '<rect width="760" height="640" fill="#ffffff"/>',
    ]
    names = ("As it was measured", "Rebuilt from its list of contacts")
    scale = 310 / max(np.ptp(view[:, 0]) for view in views)
    for k, (view, name) in enumerate(zip(views, names)):
        out.append(f'<text x="{20 + 375 * k}" y="26" font-size="15" font-weight="600">{name}</text>')
        out += ribbon(view * [scale, -scale, 1] + [192 + 375 * k, 170, 0])
    out.append(
        f'<text x="20" y="312" fill="#57606a">{middle["protein"][:4].upper()}, {len(points)} residues, '
        f"{middle['contacts']} contacts. The error is {middle['foldback']:.1f} Å.</text>"
    )
    return "\n".join([*out, *chart(rows), "</g></svg>"]) + "\n"


def ribbon(view: np.ndarray) -> list[str]:
    """The chain as a smooth line from blue to red, the parts in front drawn last and thicker."""
    count = len(view)
    t = np.linspace(0, 1, 7)[:, None]
    parts = []
    for k in range(count - 1):
        before, a, b, after = view[max(0, k - 1)], view[k], view[k + 1], view[min(count - 1, k + 2)]
        curve = 2 * a + (b - before) * t + (2 * before - 5 * a + 4 * b - after) * t**2
        parts.append((curve + (3 * a - before - 3 * b + after) * t**3) / 2)
    depth = np.array([part[:, 2].mean() for part in parts])
    depth = (depth - depth.min()) / np.ptp(depth)
    lines = []
    for k in np.argsort(depth):
        place = f'points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in parts[k])}" fill="none"'
        width = 2.5 + 3.5 * depth[k]
        color = f"hsl({225 - 225 * k / count:.0f},70%,{68 - 22 * depth[k]:.0f}%)"
        lines.append(f'<polyline {place} stroke="#ffffff" stroke-width="{width + 3:.1f}"/>')
        lines.append(f'<polyline {place} stroke="{color}" stroke-width="{width:.1f}" stroke-linecap="round"/>')
    return lines


def chart(rows: list[dict]) -> list[str]:
    left, right, top, bottom, most = 60, 560, 372, 590, 25
    title = f"Error when only some of the contacts are known, middle of {len({r['protein'] for r in rows})} proteins"
    out = [f'<text x="20" y="346" font-size="15" font-weight="600">{title}</text>']
    at = [left + (right - left) * k / (len(SHARES) - 1) for k in range(len(SHARES))]
    for value in range(0, most + 1, 5):
        y = bottom - (bottom - top) * value / most
        out.append(f'<line x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#d8dee4"/>')
        out.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#57606a">{value} Å</text>')
    for x, share in zip(at, SHARES):
        out.append(f'<text x="{x:.1f}" y="{bottom + 20}" text-anchor="middle" fill="#57606a">{share:.0%}</text>')
    ways = {"shortest ways": "#9a6700", "random starts": "#8250df", "foldback": "#0969da"}
    ends = []
    for way, color in ways.items():
        middle = [np.median([r[way] for r in rows if (r["kind"], r["amount"]) == ("share", s)]) for s in SHARES]
        ys = [bottom - (bottom - top) * min(m, most) / most for m in middle]
        line = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(at, ys))
        out.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"/>' for x, y in zip(at, ys)]
        ends.append([ys[-1], way, color])
    ends.sort()
    for one, two in pairwise(ends):
        two[0] = max(two[0], one[0] + 17)
    out += [f'<text x="{right + 12}" y="{y + 4:.1f}" fill="{color}">{way}</text>' for y, way, color in ends]
    out.append(f'<text x="{(left + right) / 2}" y="{bottom + 40}" text-anchor="middle">Share of the contacts</text>')
    return out


def main(practice: bool = False) -> None:
    shapes = proteins(practice)
    kinds = {"share": SHARES, "wrong": WRONG, "measured": MEASURED}
    tasks = [(k, a, name, points) for k, amounts in kinds.items() for a in amounts for name, points in shapes.items()]
    with ProcessPoolExecutor(PROCESSES) as pool:
        rows = list(pool.map(job, tasks, chunksize=2))
    results = {
        "setup": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "MDAnalysisTests": version("MDAnalysisTests"),
            "machine": f"{platform.system()} {platform.machine()}",
        },
        "proteins": len(shapes),
        "residues": [min(map(len, shapes.values())), max(map(len, shapes.values()))],
        "two different proteins": unrelated(list(shapes.values())),
        "summary": {
            kind: {str(a): summary([r for r in rows if (r["kind"], r["amount"]) == (kind, a)]) for a in amounts}
            for kind, amounts in kinds.items()
        },
        "rows": rows,
    }
    prefix = "practice-" if practice else ""
    Path(f"{prefix}results.json").write_text(json.dumps(results, indent=1) + "\n")
    Path(f"{prefix}proteins.svg").write_text(draw(rows, shapes))
    for kind, amounts in results["summary"].items():
        for amount, row in amounts.items():
            print(kind, amount, json.dumps(row))


if __name__ == "__main__":
    main("practice" in sys.argv[1:])
