"""Two players that never learn: random and greedy (ADR 0026).

A player sees only its observation and its action mask, never the game itself.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Set as AbstractSet

import numpy as np
import numpy.typing as npt

from sgmj.env import obs
from sgmj.env.hand import shanten
from sgmj.env.pz_env import CHOW, PASS, PONG, WIN
from sgmj.env.scoring import DRAGONS
from sgmj.env.tiles import HandCounts, is_suited, rank_of, suit_of
from sgmj.env.wall import NUM_SEATS

Player = Callable[[npt.NDArray[np.float32], npt.NDArray[np.int8]], int]
NewPlayer = Callable[[int], Player]  # makes a player from a seed

# My own rows of bonus tiles, and how many tiles each needs before it scores
SCORING_BONUS = tuple((obs.BONUS + i * NUM_SEATS, n) for i, n in enumerate((1, 4, 4, 1)))


def random_player(seed: int) -> Player:
    """Any legal move, all equally likely."""
    rng = np.random.default_rng(seed)

    def act(observation: npt.NDArray[np.float32], mask: npt.NDArray[np.int8]) -> int:
        return int(rng.choice(np.flatnonzero(mask)))

    return act


def greedy_player(seed: int) -> Player:
    """Always tries to get closer to winning. It has no luck of its own, so the seed is unused."""
    return _greedy


def _greedy(observation: npt.NDArray[np.float32], mask: npt.NDArray[np.int8]) -> int:
    if mask[WIN]:
        return WIN
    hand: HandCounts = observation[obs.HAND].astype(np.int8)
    # A chow marks three tiles, a pong or kong only one
    chows = int(observation[obs.CHOWS].sum()) // 3
    same = np.flatnonzero(observation[obs.PONGS] + observation[obs.CONCEALED_KONGS])
    sets = chows + len(same)
    winds = {int(observation[row].argmax()) for row in (obs.SEAT_WIND, obs.ROUND_WIND)}
    scoring = DRAGONS | winds
    if not mask[PASS]:
        return _best_discard(hand, sets, scoring)[1]

    can_score = (
        any(hand[t] >= 3 for t in scoring)
        or any(t in scoring for t in same)
        or any(observation[row, 0] >= needed for row, needed in SCORING_BONUS)
    )
    offered = int(observation[obs.OFFER : obs.ROB].sum(axis=0).argmax())
    best = (shanten(hand, sets), PASS)
    for action in (PONG, CHOW, CHOW + 1, CHOW + 2):
        if not mask[action] or not (can_score or (action == PONG and offered in scoring)):
            continue
        after = hand.copy()
        after[offered] += 1
        if action == PONG:
            after[offered] -= 3
        else:
            low = offered - (action - CHOW)
            after[low : low + 3] -= 1
        distance = _best_discard(after, sets + 1, scoring)[0]
        if distance < best[0]:
            best = (distance, action)
    return best[1]


def _best_discard(hand: HandCounts, sets: int, scoring: AbstractSet[int]) -> tuple[int, int]:
    """(tiles from winning afterwards, tile to throw). Ties throw the least useful tile."""
    options = []
    for tile in np.flatnonzero(hand).tolist():
        hand[tile] -= 1
        distance = shanten(hand, sets)
        hand[tile] += 1
        options.append((distance, _usefulness(hand, tile, tile in scoring), tile))
    distance, _, tile = min(options)
    return distance, tile


def _usefulness(hand: HandCounts, tile: int, scores: bool) -> float:
    """A rough guess: copies count most, then neighbours, then being near the middle."""
    value = 3.0 * (int(hand[tile]) - 1)
    if not is_suited(tile):
        return value + 0.5 * scores
    for step, worth in ((-2, 1), (-1, 2), (1, 2), (2, 1)):
        near = tile + step
        if is_suited(near) and suit_of(near) == suit_of(tile) and hand[near]:
            value += worth
    return value + 0.1 * min(rank_of(tile) - 1, 9 - rank_of(tile))
