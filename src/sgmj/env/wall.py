"""The seeded wall, the deal, and bonus-tile replacement (rules and choices: ADR 0017)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from sgmj.env.tiles import COPIES_PER_TILE, NUM_BONUS_TILES, NUM_TILE_TYPES, is_bonus

NUM_SEATS = 4
RESERVED_TILES = 15  # normal draws stop here; replacements may still take from these

ALL_TILES = [
    t
    for t in range(NUM_TILE_TYPES + NUM_BONUS_TILES)
    for _ in range(1 if is_bonus(t) else COPIES_PER_TILE)
]


class Wall:
    """A fixed tile order. Normal draws move `front` forward, replacements move `back` backward."""

    def __init__(self, tiles: Sequence[int]) -> None:
        if sorted(tiles) != ALL_TILES:
            raise ValueError("a wall must hold exactly the 148-tile set")
        self.tiles = list(tiles)
        self.front = 0
        self.back = len(self.tiles)

    @classmethod
    def from_seed(cls, seed: int) -> Wall:
        return cls(np.random.default_rng(seed).permutation(ALL_TILES).tolist())

    @property
    def remaining(self) -> int:
        return self.back - self.front

    @property
    def is_exhausted(self) -> bool:
        """True when no normal draw is left."""
        return self.remaining <= RESERVED_TILES

    def draw(self) -> int:
        if self.is_exhausted:
            raise ValueError("no playable tiles left")
        tile = self.tiles[self.front]
        self.front += 1
        return tile

    def draw_replacement(self) -> int:
        """Draw from the back, after a bonus tile or a kong. May itself be a bonus tile."""
        if self.remaining == 0:
            raise ValueError("the wall is empty")
        self.back -= 1
        return self.tiles[self.back]


def deal(wall: Wall, dealer: int) -> list[list[int]]:
    """Deal 14 tiles to the dealer and 13 to the others, bonus tiles included."""
    return [[wall.draw() for _ in range(14 if seat == dealer else 13)] for seat in range(NUM_SEATS)]


def replace_bonus(
    wall: Wall, dealt: list[list[int]], dealer: int
) -> tuple[list[list[int]], list[list[int]]]:
    """Set bonus tiles aside and replace them, dealer first. Returns (hands, bonus) by seat."""
    hands: list[list[int]] = [[] for _ in range(NUM_SEATS)]
    bonus: list[list[int]] = [[] for _ in range(NUM_SEATS)]
    for turn in range(NUM_SEATS):
        seat = (dealer + turn) % NUM_SEATS
        for tile in dealt[seat]:
            while is_bonus(tile):  # a replacement can be another bonus tile
                bonus[seat].append(tile)
                tile = wall.draw_replacement()
            hands[seat].append(tile)
    return hands, bonus
