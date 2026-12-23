import numpy as np
import pytest

import foldback
from foldback import Bounds, distance, fold, superpose


def cloud(count: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-10, 10, (count, 3))


def measured(points: np.ndarray, each: int, seed: int = 0) -> tuple[list, np.ndarray]:
    """Random pairs, on average this many for each point, and how far apart they are."""
    i, j = np.triu_indices(len(points), 1)
    pick = np.random.default_rng(seed).permutation(len(i))[: len(points) * each // 2]
    return list(zip(i[pick].tolist(), j[pick].tolist())), np.linalg.norm(points[i[pick]] - points[j[pick]], axis=1)


def helix(count: int, left: bool = False) -> np.ndarray:
    turn = np.radians(100) * np.arange(count) * (-1 if left else 1)
    return np.column_stack([2.3 * np.cos(turn), 2.3 * np.sin(turn), 1.5 * np.arange(count)])


def contacts(points: np.ndarray) -> list[tuple[int, int]]:
    apart = np.linalg.norm(points[:, None] - points, axis=2)
    return [(int(i), int(j)) for i, j in np.argwhere(np.triu(apart < 8, 3))]


def turns_right(points: np.ndarray) -> np.ndarray:
    a, b, c = (np.diff(points, axis=0)[k : len(points) - 3 + k] for k in range(3))
    return (np.cross(a, b) * c).sum(1) > 0


@pytest.mark.parametrize("scale", [0.001, 1, 5000])
def test_all_distances_give_the_shape_back(scale):
    points = cloud(40, 0) * scale
    bounds = Bounds(40)
    pairs, far = measured(points, 39)
    bounds.set(pairs, far, far)
    assert distance(fold(bounds).points, points, mirror=True) < 0.001 * scale


@pytest.mark.parametrize("seed", range(5))
def test_fifteen_distances_for_each_of_100_points_are_enough(seed):
    points = cloud(100, seed)
    pairs, far = measured(points, 15, seed)
    bounds = Bounds(100)
    bounds.set(pairs, far, far)
    assert distance(fold(bounds).points, points, mirror=True) < 0.05


def test_noisy_distances_give_nearly_the_shape():
    points = cloud(100, 1)
    pairs, far = measured(points, 30)
    noisy = np.maximum(0, far + np.random.default_rng(1).normal(size=len(far)) * 0.5)
    bounds = Bounds(100)
    bounds.set(pairs, np.maximum(0, noisy - 0.5), noisy + 0.5)
    assert distance(fold(bounds).points, points, mirror=True) < 0.6


def test_wrong_distances_are_named():
    points = cloud(60, 2)
    pairs, far = measured(points, 30)
    wrong = {0, 5, 17}
    far = [d + 8 if k in wrong else d for k, d in enumerate(far)]
    bounds = Bounds(60)
    bounds.set(pairs, far, far)
    shape = fold(bounds)
    assert {(i, j) for i, j, off in shape.misses if abs(off) > 1} == {pairs[k] for k in wrong}
    assert abs(shape.misses[0][2]) == max(abs(off) for _, _, off in shape.misses)
    assert distance(shape.points, points, mirror=True) < 0.5


@pytest.mark.parametrize("left", [False, True])
def test_a_helix_always_turns_to_the_right(left):
    """The contacts of a left-handed helix are the same, but proteins do not have them."""
    bounds = Bounds.chain(16)
    bounds.touch(contacts(helix(16, left)), complete=True)
    shape = fold(bounds)
    assert turns_right(shape.points)[1:-1].all()
    assert distance(shape.points, helix(16)) < 5
    assert all(abs(off) < 0.5 for _, _, off in shape.misses)


def test_two_strands_side_by_side():
    bounds = Bounds.chain(24)
    bounds.touch([(i, 23 - i) for i in range(10)])
    points = fold(bounds).points
    assert np.linalg.norm(points[:10] - points[:13:-1], axis=1).max() < 8.1
    assert np.linalg.norm(points[0] - points[11]) > 15


def test_steps_along_the_chain_have_the_right_length():
    bounds = Bounds.chain(40)
    bounds.touch(contacts(helix(40)))
    steps = np.linalg.norm(np.diff(fold(bounds).points, axis=0), axis=1)
    assert np.abs(steps - foldback.STEP).max() < 0.4


def test_the_bounds_are_not_changed_and_the_order_does_not_matter():
    pairs = contacts(helix(20))
    one, two = Bounds.chain(20), Bounds.chain(20)
    one.touch(pairs, complete=True)
    two.touch([(j, i) for i, j in reversed(pairs)] + pairs[:3], complete=True)
    before = one.low.copy(), one.high.copy(), one.given.copy()
    np.testing.assert_array_equal(fold(one).points, fold(two).points)
    for old, new in zip(before, (one.low, one.high, one.given)):
        np.testing.assert_array_equal(old, new)


def test_a_complete_list_keeps_the_others_apart():
    bounds = Bounds.chain(10)
    bounds.touch([(0, 9)], complete=True)
    assert bounds.high[0, 9] == 8 and bounds.low[0, 9] == 4
    assert bounds.low[0, 5] == 8 and bounds.high[0, 5] == np.inf
    assert bounds.low[0, 2] == 5 and bounds.high[0, 2] == 7.3


def test_later_bounds_replace_earlier_ones():
    bounds = Bounds(6)
    bounds.set([(0, 1)], 1, 2)
    bounds.set([(1, 0)], 3, 4)
    assert (bounds.low[0, 1], bounds.high[0, 1]) == (3, 4) == (bounds.low[1, 0], bounds.high[1, 0])


@pytest.mark.parametrize(
    ("pairs", "low", "high"),
    [([(1, 1)], 0, 1), ([(0, 1)], 2, 1), ([(0, 1)], -1, 1), ([(0, 1)], np.nan, 1), ([(0, 1), (1, 2)], [0, 3], [1, 2])],
)
def test_impossible_bounds_are_refused(pairs, low, high):
    with pytest.raises(ValueError):
        Bounds(6).set(pairs, low, high)


def test_a_point_that_does_not_exist_is_refused():
    for pair in ((0, 6), (-1, 2)):
        with pytest.raises((IndexError, ValueError)):
            Bounds(6).set([pair], 0, 1)


def test_points_that_nothing_ties_together_are_refused():
    bounds = Bounds(8)
    bounds.set([(0, 1), (1, 2), (2, 3)], 1, 2)
    with pytest.raises(ValueError, match="not tied"):
        fold(bounds)
    with pytest.raises(ValueError, match="five points"):
        fold(Bounds.chain(4))


@pytest.mark.parametrize("dims", [3, 5])
def test_the_slope_is_the_slope(dims):
    rng = np.random.default_rng(3)
    bounds = Bounds.chain(14)
    bounds.touch([(2, 9), (1, 12), (4, 8)])
    bounds.set([(0, 13)], 30, 31)
    x = rng.normal(size=(14, dims)) * 4
    guess = foldback._smooth(bounds.high)
    energy = foldback._energy(bounds, guess, 0.01, 5.0, flat=0.5 * (dims > 3), hand=dims == 3)
    _, slope = energy(x)
    for i in range(14):
        for k in range(dims):
            step = np.zeros_like(x)
            step[i, k] = 1e-5
            assert (energy(x + step)[0] - energy(x - step)[0]) / 2e-5 == pytest.approx(slope[i, k], abs=1e-4)


def test_superpose_undoes_a_turn_but_no_mirror():
    points = cloud(30, 4)
    angle = 1.1
    turn = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    np.testing.assert_allclose(superpose(points @ turn + 7, points), points, atol=1e-9)
    mirrored = points * [1, 1, -1]
    assert distance(mirrored, points) > 1
    assert distance(mirrored, points, mirror=True) < 1e-9
