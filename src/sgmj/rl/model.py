"""The networks: ResNets that slide over the 34 tiles (ADRs 0027, 0028)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from sgmj.env.obs import NUM_ROWS
from sgmj.env.pz_env import CHOW, NUM_ACTIONS
from sgmj.env.tiles import NUM_TILE_TYPES
from sgmj.env.wall import NUM_SEATS


class Block(nn.Module):
    """Two layers whose output is added to their input."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.notes = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, 3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.notes(x)  # the shortcut: keep what came in, and add to it


class PolicyNet(nn.Module):
    """Grid and mask in, one score per move out. Illegal moves score minus infinity."""

    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        self.first = nn.Conv1d(NUM_ROWS, channels, 3, padding=1)
        # A sliding layer can't tell 1b from 1c, so each tile gets its own learned label
        self.tile_label = nn.Parameter(torch.randn(channels, NUM_TILE_TYPES) * 0.02)
        self.blocks = nn.Sequential(*(Block(channels) for _ in range(blocks)))
        self.last = nn.Sequential(nn.GroupNorm(8, channels), nn.ReLU())
        # Discards and kongs get one score per tile, straight from that tile's column
        self.per_tile = nn.Conv1d(channels, 2, 1)
        # Chows, pong, win and pass depend on the whole table
        self.whole_table = nn.Sequential(
            nn.Conv1d(channels, 8, 1),
            nn.Flatten(),
            nn.Linear(8 * NUM_TILE_TYPES, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_ACTIONS - CHOW),
        )

    def forward(self, grid: Tensor, mask: Tensor) -> Tensor:
        x = self.last(self.blocks(self.first(grid) + self.tile_label))
        scores = torch.cat([self.per_tile(x).flatten(1), self.whole_table(x)], dim=1)
        return scores.float().masked_fill(~mask, -torch.inf)


class CoachNet(nn.Module):
    """Forecasts the money still to come. It may see all four hands, so it never plays."""

    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        self.first = nn.Conv1d(NUM_ROWS + NUM_SEATS - 1, channels, 3, padding=1)
        self.tile_label = nn.Parameter(torch.randn(channels, NUM_TILE_TYPES) * 0.02)
        self.rest = nn.Sequential(
            *(Block(channels) for _ in range(blocks)),
            nn.GroupNorm(8, channels),
            nn.ReLU(),
            nn.Conv1d(channels, 8, 1),
            nn.Flatten(),
            nn.Linear(8 * NUM_TILE_TYPES, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, view: Tensor) -> Tensor:
        return self.rest(self.first(view) + self.tile_label).squeeze(1)
