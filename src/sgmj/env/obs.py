"""What one player can see, as a grid of numbers (ADR 0025).

34 columns, one per tile, and one row per fact. Seats are relative: me, next, opposite, previous.
Nothing here may read another player's hand or the wall's tiles.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sgmj.env.game import Game
from sgmj.env.scoring import FLOWER_GROUPS, own_flowers
from sgmj.env.tiles import ANIMALS, NUM_TILE_TYPES
from sgmj.env.wall import ALL_TILES, NUM_SEATS, RESERVED_TILES

NUM_ROWS = 40
PLAYABLE_TILES = len(ALL_TILES) - RESERVED_TILES

# The first row of each fact
HAND, OFFER, ROB, DISCARDS, CHOWS, PONGS, CONCEALED_KONGS = 0, 1, 4, 5, 9, 13, 17
BONUS, SEAT_WIND, ROUND_WIND, TILES_LEFT = 21, 37, 38, 39


def observe(game: Game, seat: int) -> npt.NDArray[np.float32]:
    grid = np.zeros((NUM_ROWS, NUM_TILE_TYPES), dtype=np.float32)
    grid[HAND] = game.hands[seat]

    offer = game.offer
    if offer is not None and offer.giver != seat:
        grid[OFFER + (offer.giver - seat) % NUM_SEATS - 1, offer.tile] = 1
        grid[ROB] = offer.for_kong

    for place in range(NUM_SEATS):  # 0 is me, 1 the next player, and so on
        other = (seat + place) % NUM_SEATS
        for tile in game.discards[other]:
            grid[DISCARDS + place, tile] += 1
        for meld in game.melds[other]:
            if meld.kind == "chow":
                grid[CHOWS + place, meld.tile : meld.tile + 3] += 1
            elif meld.concealed:
                grid[CONCEALED_KONGS + place, meld.tile] = 4
            else:
                grid[PONGS + place, meld.tile] = 4 if meld.kind == "kong" else 3
        groups = (own_flowers(game.seat_wind(other)), *FLOWER_GROUPS, ANIMALS)
        for i, group in enumerate(groups):
            grid[BONUS + i * NUM_SEATS + place] = sum(t in group for t in game.bonus[other])

    grid[SEAT_WIND, game.seat_wind(seat)] = 1
    grid[ROUND_WIND, game.round_wind] = 1
    grid[TILES_LEFT] = max(game.wall.remaining - RESERVED_TILES, 0) / PLAYABLE_TILES
    return grid
