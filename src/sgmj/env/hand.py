"""Does a hand win, how far away is it, and which tiles would win? (rules and choices: ADR 0018)

`hand` is the hidden tiles only. `exposed_sets` is the number of sets on the table (a kong is one).
"""

from __future__ import annotations

from functools import lru_cache

from sgmj.env.tiles import COPIES_PER_TILE, NUM_TILE_TYPES, HandCounts

SETS_TO_WIN = 4
# Thirteen Wonders: every 1, 9, wind and dragon, plus a second copy of any one of them.
WONDERS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)

# (sets, pairs) -> fewest tiles missing to build them
Missing = dict[tuple[int, int], int]


@lru_cache(maxsize=2**16)
def _missing_in_group(counts: tuple[int, ...], sequences: bool) -> Missing:
    """Try every way to build sets and a pair from one suit (or the honors), rank by rank."""
    # State: sequences started two ranks back, one rank back, sets so far, pairs so far.
    best = {(0, 0, 0, 0): 0}
    for rank, have in enumerate(counts):
        # Three equal sequences are the same tiles as three triplets, so 0-2 is enough.
        starts = range(3) if sequences and rank + 2 < len(counts) else range(1)
        following: dict[tuple[int, int, int, int], int] = {}
        for (two_back, one_back, sets, pairs), missing in best.items():
            for start in starts:
                for triplet in range(2):
                    for pair in range(2 - pairs):
                        need = two_back + one_back + start + 3 * triplet + 2 * pair
                        total = sets + start + triplet
                        if need > COPIES_PER_TILE or total > SETS_TO_WIN:
                            continue
                        state = (one_back, start, total, pairs + pair)
                        cost = missing + max(0, need - have)
                        if cost < following.get(state, cost + 1):
                            following[state] = cost
        best = following
    return {(sets, pairs): cost for (_, _, sets, pairs), cost in best.items()}


def _combine(a: Missing, b: Missing) -> Missing:
    """Cheapest way to share the sets and the pair between two groups of tiles."""
    out: Missing = {}
    for (sets_a, pairs_a), cost_a in a.items():
        for (sets_b, pairs_b), cost_b in b.items():
            key = (sets_a + sets_b, pairs_a + pairs_b)
            if key[0] <= SETS_TO_WIN and key[1] <= 1:
                out[key] = min(cost_a + cost_b, out.get(key, cost_a + cost_b))
    return out


def _checked(hand: HandCounts, exposed_sets: int) -> tuple[int, ...]:
    counts = tuple(hand.tolist())
    before_draw = 13 - 3 * exposed_sets
    if not 0 <= exposed_sets <= SETS_TO_WIN or sum(counts) - before_draw not in (0, 1):
        raise ValueError(f"{sum(counts)} hidden tiles don't fit {exposed_sets} exposed sets")
    return counts


def shanten(hand: HandCounts, exposed_sets: int = 0) -> int:
    """Tiles missing from the nearest winning hand, minus 1: -1 is a win, 0 is ready."""
    counts = _checked(hand, exposed_sets)
    suits = [_missing_in_group(counts[i : i + 9], True) for i in (0, 9, 18)]
    honors = _missing_in_group(counts[27:], False)
    left, right = _combine(suits[0], suits[1]), _combine(suits[2], honors)
    # The two halves must add up to the sets still needed and one pair
    missing = min(
        cost + right[rest]
        for (sets, pairs), cost in left.items()
        if (rest := (SETS_TO_WIN - exposed_sets - sets, 1 - pairs)) in right
    )

    if exposed_sets == 0:
        kinds = sum(counts[t] > 0 for t in WONDERS)
        has_pair = any(counts[t] > 1 for t in WONDERS)
        missing = min(missing, 14 - kinds - has_pair)
    return missing - 1


def is_winning(hand: HandCounts, exposed_sets: int = 0) -> bool:
    """The same as `shanten(...) == -1`, but much faster, because the rules ask it constantly."""
    counts = _checked(hand, exposed_sets)
    if exposed_sets == 0 and all(counts[t] for t in WONDERS):
        return sum(counts[t] for t in WONDERS) == 14  # the 14th tile must pair up with one of them
    groups = (counts[:9], counts[9:18], counts[18:27], counts[27:])
    # Sets use 3 tiles and the pair 2, so one group has 2 left over and the others none
    return sorted(sum(group) % 3 for group in groups) == [0, 0, 0, 2] and all(
        _missing_in_group(group, i < 3)[sum(group) // 3, sum(group) % 3 // 2] == 0
        for i, group in enumerate(groups)
    )


def waits(hand: HandCounts, exposed_sets: int = 0) -> list[int]:
    """The tiles that would complete a hand that hasn't drawn yet. Empty if it isn't ready."""
    if hand.sum() != 13 - 3 * exposed_sets:
        raise ValueError("waits needs a hand that hasn't drawn yet")
    if shanten(hand, exposed_sets) != 0:
        return []
    winners = []
    for tile in range(NUM_TILE_TYPES):
        if hand[tile] < COPIES_PER_TILE:
            drawn = hand.copy()
            drawn[tile] += 1
            if is_winning(drawn, exposed_sets):
                winners.append(tile)
    return winners
