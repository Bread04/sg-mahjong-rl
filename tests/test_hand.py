from itertools import combinations_with_replacement

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from sgmj.env.hand import is_winning, shanten, waits
from sgmj.env.tiles import HandCounts, tiles_to_counts

E, S, W, R, G, WH = 27, 28, 29, 31, 32, 33
SETS = [(t, t, t) for t in range(34)] + [
    (t, t + 1, t + 2) for t in range(27) if t % 9 <= 6
]  # 34 triplets + 21 sequences
WONDERS = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
THREE_SETS = [0, 1, 2, 12, 13, 14, 18, 19, 20]  # 1b2b3b 4c5c6c 1k2k3k


@pytest.mark.parametrize(
    ("tiles", "expected"),
    [
        ([*THREE_SETS, R, R, R, E, E], -1),
        ([0, 0, 0, 1, 2, 12, 13, 14, 15, 16, 17, 19, 20, 21], -1),  # pair 1b1b inside 1b1b1b2b3b
        ([*THREE_SETS, E, E, R, R], 0),  # two pairs: v1 says 1
        ([*THREE_SETS, E, S, W, 4, 4], 1),  # winds can't form a sequence: v1 says win
        ([*THREE_SETS, R, G, WH, 4, 4], 1),
        ([*THREE_SETS, 3, 3, 3, 3], 0),  # 3b3b3b + 3b joins 1b2b3b: still ready
        ([0, 0, 0, 0, 12, 13, 14, 18, 19, 20, E, E, E], 1),  # would need a fifth 1b
        ([*WONDERS, 0], -1),
        (WONDERS, 0),
        ([0, 0, 3, 3, 6, 6, 10, 10, 13, 13, 20, 20, E, E], 3),  # seven pairs is not a win here
    ],
)
def test_known_hands(tiles: list[int], expected: int) -> None:
    hand = tiles_to_counts(tiles)
    assert shanten(hand) == expected
    assert is_winning(hand) == (expected == -1)


def test_waits() -> None:
    assert waits(tiles_to_counts([*THREE_SETS, E, E, R, R])) == [E, R]
    assert waits(tiles_to_counts([*THREE_SETS, E, E, 23, 24])) == [22, 25]
    assert waits(tiles_to_counts(WONDERS)) == WONDERS
    assert waits(tiles_to_counts([0, 0, 0, 0, 12, 13, 14, 18, 19, 20, E, E, E])) == []


def test_exposed_sets_are_locked() -> None:
    assert is_winning(tiles_to_counts([0, 1, 2, E, E]), exposed_sets=3)
    assert shanten(tiles_to_counts([2, 3, E, E]), exposed_sets=3) == 0
    # Thirteen Wonders needs all tiles hidden, so with a set on the table this is a normal bad hand.
    assert shanten(tiles_to_counts(WONDERS[:10]), exposed_sets=1) > 0


@pytest.mark.parametrize(("size", "exposed"), [(12, 0), (15, 0), (13, 1), (2, 5)])
def test_wrong_hand_size_is_an_error(size: int, exposed: int) -> None:
    with pytest.raises(ValueError):
        shanten(tiles_to_counts([t % 34 for t in range(size)]), exposed)


def test_waits_needs_a_hand_that_has_not_drawn() -> None:
    with pytest.raises(ValueError):
        waits(tiles_to_counts([*WONDERS, 0]))


# --- A second, simple solver, used only to check the real one ---


def slow_win(hand: HandCounts, exposed: int) -> bool:
    counts = hand.tolist()
    if exposed == 0 and all(counts[t] for t in WONDERS) and sum(counts[t] for t in WONDERS) == 14:
        return True
    return any(
        counts[t] >= 2 and _splits([c - 2 * (i == t) for i, c in enumerate(counts)])
        for t in range(34)
    )


def _splits(counts: list[int]) -> bool:
    """Take the lowest tile: it must be in a triplet or start a sequence."""
    low = next((t for t, c in enumerate(counts) if c), None)
    if low is None:
        return True
    for group in ((low, low, low), (low, low + 1, low + 2)):
        rest = counts.copy()
        if group not in SETS:
            continue
        for t in group:
            rest[t] -= 1
        if min(rest) >= 0 and _splits(rest):
            return True
    return False


@st.composite
def near_wins(draw: st.DrawFn, drawn: bool) -> tuple[HandCounts, int]:
    """A winning hand with a few tiles swapped, so wins and near-wins are common."""
    exposed = draw(st.integers(0, 4))
    groups = draw(st.lists(st.sampled_from(SETS), min_size=4 - exposed, max_size=4 - exposed))
    pair = draw(st.integers(0, 33))
    tiles = [t for g in groups for t in g] + [pair, pair]
    if exposed == 0 and draw(st.booleans()):
        tiles = [*WONDERS, draw(st.sampled_from(WONDERS))]
    for _ in range(draw(st.integers(0, 5))):
        tiles[draw(st.integers(0, len(tiles) - 1))] = draw(st.integers(0, 33))
    if not drawn:
        tiles.pop(draw(st.integers(0, len(tiles) - 1)))
    counts = np.bincount(tiles, minlength=34).astype(np.int8)
    assume(counts.max() <= 4)
    return counts, exposed


def changed(hand: HandCounts, tile: int, by: int) -> HandCounts:
    new = hand.copy()
    new[tile] += by
    return new


@settings(max_examples=500)
@given(near_wins(drawn=True))
def test_win_agrees_with_the_slow_solver(case: tuple[HandCounts, int]) -> None:
    hand, exposed = case
    assert is_winning(hand, exposed) == slow_win(hand, exposed)
    assert is_winning(hand, exposed) == (shanten(hand, exposed) == -1)


# The next two tests extend the win check to every shanten value, one step at a time.
@given(near_wins(drawn=False))
def test_the_best_draw_gets_exactly_one_closer(case: tuple[HandCounts, int]) -> None:
    hand, exposed = case
    after = [shanten(changed(hand, t, 1), exposed) for t in range(34) if hand[t] < 4]
    assert min(after) == shanten(hand, exposed) - 1


@given(near_wins(drawn=True))
def test_the_best_discard_loses_nothing(case: tuple[HandCounts, int]) -> None:
    hand, exposed = case
    after = [shanten(changed(hand, t, -1), exposed) for t in range(34) if hand[t]]
    assert min(after) == max(shanten(hand, exposed), 0)


@given(near_wins(drawn=False))
def test_ready_means_some_tile_wins(case: tuple[HandCounts, int]) -> None:
    hand, exposed = case
    winners = [t for t in range(34) if hand[t] < 4 and slow_win(changed(hand, t, 1), exposed)]
    assert waits(hand, exposed) == winners
    assert (shanten(hand, exposed) == 0) == bool(winners)


def test_shanten_matches_the_definition_on_short_hands() -> None:
    # With 2 sets exposed there are few enough winning hands to list them all.
    goals = np.array(
        [
            np.bincount([*a, *b, p, p], minlength=34)
            for a, b in combinations_with_replacement(SETS, 2)
            for p in range(34)
        ]
    )
    goals = goals[goals.max(axis=1) <= 4]
    rng = np.random.default_rng(0)
    pool = np.repeat(np.arange(34), 4)
    for size in (7, 8):
        for _ in range(50):
            hand = np.bincount(rng.choice(pool, size, replace=False), minlength=34).astype(np.int8)
            nearest = np.maximum(goals - hand, 0).sum(axis=1).min()
            assert shanten(hand, exposed_sets=2) == nearest - 1
