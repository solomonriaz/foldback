"""Rebuilds a shape in space from distances between its points that are noisy, few, or only known to be short.

For each pair of points there is a shortest and a longest distance. The points are first placed by the shortest ways
from one to the other, in five dimensions, where parts can pass each other. Then the two extra dimensions are pressed
flat. Distances cannot tell a shape from its mirror image. For proteins, the direction in which the chain curls and in
which its strands twist can.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

STEP = 3.8  # Å from one residue to the next, between their alpha carbons
COMPANY = 1  # a contact counts for the start if this many others are near it
TOUCH = 8.0  # Å, residues closer than this are in contact
PULL = 0.5  # how much a given pair counts next to all others
SOFT = 1.0  # Å, a distance that is wrong by more than this counts less than its square
MISS = 0.1  # Å, a pair that is off by less than this is not named
TRIES = 5  # starts
SLACK = 1.5  # Å, a pair that is off by more than this is left out of the next start
REACH = 15.0, 8.0, 5.0, 4.0  # Å, a pair that is off by much more than this has no pull any more, step by step
CURLED, STRETCHED = 6.5, 8.5  # Å from a residue to the third one after it, in a helix and in a strand


@dataclass
class Shape:
    points: np.ndarray  # one row for each point
    misses: list[tuple[int, int, float]]  # pairs that are too far apart by this much, below zero too close. Worst first


class Bounds:
    """The shortest and the longest distance that each pair of points may have."""

    def __init__(self, count: int, low: float = 0.0) -> None:
        self.count = count
        self.protein = False
        self.low = np.full((count, count), float(low))
        self.high = np.full((count, count), np.inf)
        np.fill_diagonal(self.low, 0)
        np.fill_diagonal(self.high, 0)
        self.given = np.zeros((count, count), bool)

    @classmethod
    def chain(cls, count: int) -> Bounds:
        """The alpha carbons of a protein. What is true of every protein is already filled in."""
        bounds = cls(count, 4.0)
        bounds.protein = True
        rows = np.arange(count)
        bounds._put(rows[:-1], rows[1:], STEP - 0.1, STEP + 0.1)
        bounds._put(rows[:-2], rows[2:], 5.0, 7.3)
        return bounds

    def _put(self, i: np.ndarray, j: np.ndarray, low, high) -> None:
        for a, b in ((i, j), (j, i)):
            self.low[a, b], self.high[a, b] = low, high

    def set(self, pairs: Iterable[tuple[int, int]], low, high) -> None:
        """These pairs are not closer than low and not farther than high. Both are one number or one for each pair."""
        i, j = np.array(list(pairs), int).reshape(-1, 2).T
        if len(i) and (min(i.min(), j.min()) < 0 or max(i.max(), j.max()) >= self.count):
            raise IndexError("there is no such point")
        low, high = (np.broadcast_to(np.asarray(side, float), i.shape) for side in (low, high))
        if (i == j).any() or not (low <= high).all() or not (low >= 0).all():
            raise ValueError("a pair needs two points and 0 <= low <= high")
        self._put(i, j, low, high)
        self.given[i, j] = self.given[j, i] = True

    def touch(self, pairs: Iterable[tuple[int, int]], complete: bool = False) -> None:
        """These pairs are in contact. If the list is complete, all others are not."""
        pairs = list(pairs)
        self.set(pairs, 0.0 if not len(pairs) else [self.low[i, j] for i, j in pairs], TOUCH)
        if complete:
            rows = np.arange(self.count)
            apart = np.abs(rows[:, None] - rows) > 2
            self.low[apart & ~self.given] = TOUCH


def fold(bounds: Bounds) -> Shape:
    """Places the points. If some pairs do not fit, it starts again without them, and keeps the best shape.

    A shape that is not a protein may come out as its mirror image, because the distances are the same."""
    if bounds.count < 5 or not bounds.given.any():
        raise ValueError("a shape needs five points and some distances between them")
    unit = 1.0 if bounds.protein else _unit(bounds)
    work = Bounds(bounds.count)
    work.low, work.high, work.given, work.protein = bounds.low / unit, bounds.high / unit, bounds.given, bounds.protein
    given = work.given
    best, tried = None, []
    starts = [given, given & (_company(given) >= COMPANY)] if work.protein else [given]
    while starts and len(tried) < TRIES:
        trusted = starts.pop(0)
        if any((trusted == t).all() for t in tried):
            continue
        tried.append(trusted)
        x = _place(work, trusted)
        if x is None:
            continue
        off = _off(work, _distances(x))
        score = np.minimum(np.abs(off), REACH[-1]).sum()
        if best is None or score < best[0]:
            best = score, x, off
        if (given & (np.abs(off) > SLACK)).any():
            starts.append(given & (np.abs(off) <= SLACK))
    if best is None:
        raise ValueError("some points are not tied to the others by any longest distance")
    _, x, off = best
    pairs = np.argwhere(np.triu(given & (np.abs(off) > MISS)))
    misses = [(int(i), int(j), float(off[i, j] * unit)) for i, j in pairs]
    return Shape(x * unit, sorted(misses, key=lambda miss: -abs(miss[2])))


def _unit(bounds: Bounds) -> float:
    """All numbers here are meant for Å and for proteins. Other shapes are first made as large as one."""
    far = bounds.high[bounds.given & np.isfinite(bounds.high)]
    return float(np.median(far)) / TOUCH if len(far) and np.median(far) > 0 else 1.0


def _off(bounds: Bounds, d: np.ndarray) -> np.ndarray:
    """How much longer than its longest or, below zero, shorter than its shortest distance each pair is."""
    return np.maximum(d - bounds.high, 0) - np.maximum(bounds.low - d, 0)


def _place(bounds: Bounds, trusted: np.ndarray) -> np.ndarray | None:
    """One shape that starts from the trusted pairs only. In the end the others can join in if they nearly fit."""
    n, left_out = bounds.count, bounds.given & ~trusted
    some = Bounds(n)
    some.low, some.high, some.given = bounds.low.copy(), bounds.high.copy(), trusted
    some.low[left_out], some.high[left_out] = bounds.low[~bounds.given & (bounds.low > 0)].min(initial=0), np.inf
    guess = _guess(some, 2.2 * n**0.38 if bounds.protein else None)
    if guess is None:
        return None
    known = np.mean(bounds.given | (bounds.low >= TOUCH)) > 0.9
    wish = 0.005 if bounds.protein and not known else 0.0
    reach = REACH if bounds.protein else (np.inf, np.inf, *REACH[2:])
    x = _embed(guess, 5)
    x = _descend(_energy(some, guess, wish, reach[0]), x, 150)
    x = _descend(_energy(some, guess, wish, reach[1], flat=0.5), x, 150)
    x = _descend(_energy(some, guess, wish, reach[2]), x[:, :3], 150)
    if bounds.protein and _handedness(x) < 0:
        x = x * [1, 1, -1]
    return _descend(_energy(bounds, guess, wish, reach[3], hand=bounds.protein), x, 200)


# Where to start


def _smooth(high: np.ndarray) -> np.ndarray:
    """No two points are farther apart than any way between them."""
    high = high.copy()
    for k in range(len(high)):
        np.minimum(high, high[:, k, None] + high[k], out=high)
    return high


def _guess(bounds: Bounds, size: float | None) -> np.ndarray | None:
    """A first guess of all distances. Long ways have many corners, so they count less than their length."""
    high = _smooth(bounds.high)
    if not np.isfinite(high).all():
        return None
    guess = high**0.7 if size else high
    if size:
        points = _embed(guess, 3)
        guess *= size / np.sqrt((points**2).sum(1).mean())
    return np.clip(guess, bounds.low, np.maximum(high, bounds.low))


def _company(given: np.ndarray) -> np.ndarray:
    """How many other pairs are given near each pair. In a protein contacts come in patches."""
    wide = np.pad(given.astype(float), 2)
    total = sum(wide[a : a + len(given), b : b + len(given)] for a in range(5) for b in range(5))
    return total - given


def _embed(distances: np.ndarray, dims: int) -> np.ndarray:
    """The points whose distances are closest to these (classical scaling)."""
    square = distances**2
    square = square - square.mean(0) - square.mean(1)[:, None] + square.mean()
    values, vectors = np.linalg.eigh(-square / 2)
    return vectors[:, ::-1][:, :dims] * np.sqrt(np.maximum(values[::-1][:dims], 0))


# What a good shape is


def _distances(x: np.ndarray) -> np.ndarray:
    square = (x**2).sum(1)
    out = np.sqrt(np.maximum(square[:, None] + square - 2 * x @ x.T, 1e-12))
    np.fill_diagonal(out, 0)
    return out


def _energy(
    bounds: Bounds, guess: np.ndarray, wish: float, reach: float, flat: float = 0.0, hand: bool = False
) -> Callable:
    """The function to make small: distances out of their bounds, and weakly also far from the guess."""
    low, high, given = bounds.low.ravel(), bounds.high.ravel(), bounds.given.ravel()

    def energy(x: np.ndarray) -> tuple[float, np.ndarray]:
        d = _distances(x).ravel()
        long = d > high
        wrong = np.flatnonzero(long | (d < low))
        off = d[wrong] - np.where(long, high, low)[wrong]
        root = np.sqrt(1 + (off / SOFT) ** 2)
        far = 1 + (off / reach) ** 2
        total = np.where(given[wrong], PULL / 2 * off**2 / far, SOFT**2 * (root - 1)).sum()
        force = np.zeros(len(d))
        force[wrong] = 2 * off * np.where(given[wrong], PULL / far**2, 1 / root) / d[wrong]
        if wish:
            off = d - guess.ravel()
            bend = np.sqrt(1 + (off / 5) ** 2)
            total += wish * 25 * (bend - 1).sum()
            force += 2 * wish * off / bend / np.maximum(d, 1e-6)
        force = force.reshape(len(x), len(x))
        slope = force.sum(1)[:, None] * x - force @ x
        if flat:
            total += flat * (x[:, 3:] ** 2).sum()
            slope[:, 3:] += 2 * flat * x[:, 3:]
        if hand:
            total += _curl(x, slope)
        return total, slope

    return energy


def _curl(x: np.ndarray, slope: np.ndarray) -> float:
    """Four neighbours that are curled up should turn to the right as in a helix, and stretched ones a little to the
    left as in a strand."""
    a, b, c = x[1:-2] - x[:-3], x[2:-1] - x[1:-2], x[3:] - x[2:-1]
    bc, ca, ab = np.cross(b, c), np.cross(c, a), np.cross(a, b)
    volume, line = (a * bc).sum(1), x[3:] - x[:-3]
    length = np.sqrt((line**2).sum(1) + 1e-9)
    total = 0.0
    for sign, limit, wanted, weight in ((1, CURLED, 20, 10.0), (-1, STRETCHED, 12, 1.0)):
        near = 1 / (1 + np.exp(np.clip(sign * (length - limit) / 0.4, -50, 50)))
        miss = np.maximum(0, wanted - sign * volume) / 20
        total += weight * (near * miss**2).sum()
        turn = -sign * weight * near * miss / 10
        pull = (-sign * weight * miss**2 * near * (1 - near) / 0.4 / length)[:, None] * line
        at_a, at_b, at_c = turn[:, None] * bc, turn[:, None] * ca, turn[:, None] * ab
        slope[:-3] -= at_a + pull
        slope[1:-2] += at_a - at_b
        slope[2:-1] += at_b - at_c
        slope[3:] += at_c + pull
    return total


def _handedness(x: np.ndarray) -> float:
    """Above zero if more of a protein turns the usual way than the other: helices curl to the right, strands turn a
    little to the left, and strands side by side are twisted."""
    a, b, c = x[1:-2] - x[:-3], x[2:-1] - x[1:-2], x[3:] - x[2:-1]
    volume, length = (a * np.cross(b, c)).sum(1), np.linalg.norm(x[3:] - x[:-3], axis=1)
    score = np.sign(volume[length < CURLED]).sum() - np.sign(volume[length > STRETCHED]).sum()
    along = np.zeros_like(x)
    along[2:-2] = x[4:] - x[:-4]
    straight = (along**2).sum(1) > 10.5**2
    i, j = np.nonzero(np.triu((_distances(x) <= TOUCH) & straight & straight[:, None], 5))
    cross = (np.cross(along[i], along[j]) * (x[j] - x[i])).sum(1) * (along[i] * along[j]).sum(1)
    return float(score - np.sign(cross).sum())


# Going downhill


def _descend(energy: Callable, x: np.ndarray, steps: int, memory: int = 10) -> np.ndarray:
    """Finds a low place near x (L-BFGS: the last steps tell how the slope changes)."""
    value, slope = energy(x)
    past: list[tuple[np.ndarray, np.ndarray, float]] = []
    for _ in range(steps):
        way, parts = slope.copy(), []
        for step, change, dot in reversed(past):
            part = (step * way).sum() / dot
            parts.append(part)
            way -= part * change
        if past:
            step, change, dot = past[-1]
            way *= dot / (change**2).sum()
        else:
            way *= 0.1 / max(1.0, np.abs(slope).max())
        for (step, change, dot), part in zip(past, reversed(parts)):
            way += step * (part - (change * way).sum() / dot)
        way *= -1 / max(1.0, np.abs(way).max())  # no point moves more than 1 Å
        fall = (slope * way).sum()
        if fall >= 0:
            if not past:
                break
            past = []
            continue
        size = 1.0
        for _ in range(12):
            next_value, next_slope = energy(x + size * way)
            if next_value <= value + 1e-4 * size * fall:
                break
            size /= 2
        else:
            break
        step, change = size * way, next_slope - slope
        dot = (step * change).sum()
        if dot > 1e-10:
            past = [*past[1 - memory :], (step, change, dot)]
        done = value - next_value < 1e-6 * max(1.0, abs(value))
        x, value, slope = x + step, next_value, next_slope
        if done:
            break
    return x


# Comparing two shapes


def superpose(points: np.ndarray, onto: np.ndarray, mirror: bool = False) -> np.ndarray:
    """The points turned and moved so that they are as close as possible to the others (Kabsch)."""
    here, there = points.mean(0), onto.mean(0)
    u, _, v = np.linalg.svd((points - here).T @ (onto - there))
    keep = np.diag([1.0, 1.0, 1.0 if mirror else np.sign(np.linalg.det(u @ v))])
    return (points - here) @ u @ keep @ v + there


def distance(points: np.ndarray, onto: np.ndarray, mirror: bool = False) -> float:
    """How far the points are from the others after that, as the root of the mean square."""
    return float(np.sqrt(((superpose(points, onto, mirror) - onto) ** 2).sum(1).mean()))
