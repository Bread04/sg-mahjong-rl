"""Greedy plays all four seats, and every real choice it makes is saved to be copied (ADR 0027).

Run:   uv run python -m sgmj.rl.collect --hands 30000
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sgmj.agents.baselines import greedy_player
from sgmj.env.obs import PLAYABLE_TILES, TILES_LEFT
from sgmj.env.pz_env import MahjongEnv
from sgmj.eval.duplicate import FIRST_SEED as FIRST_EVALUATION_SEED

DATA = Path("runs/bc/hands")
BUMP = 0.05  # how often a random move is forced
HELD_OUT = 0.05  # share of hands never trained on

Array = npt.NDArray[Any]


def pack(grid: npt.NDArray[np.float32]) -> npt.NDArray[np.uint8]:
    """Whole numbers take a quarter of the space. Only the tiles-left row holds fractions."""
    grid = grid.copy()
    grid[TILES_LEFT] *= PLAYABLE_TILES
    return grid.round().astype(np.uint8)


def unpack(packed: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
    grid = packed.astype(np.float32)
    grid[TILES_LEFT] /= PLAYABLE_TILES
    return grid


def play_hand(seed: int, bump: float) -> tuple[Array, Array, Array]:
    """One hand's (grids, masks, moves). A bump plays a random move but saves greedy's choice."""
    env = MahjongEnv()
    env.reset(seed=seed)
    greedy = greedy_player(seed)
    rng = np.random.default_rng([seed, 1])  # separate from the wall's luck
    grids, masks, moves = [], [], []
    while not env.game.done:
        seen = env.observe(env.agent_selection)
        grid, mask = seen["observation"], seen["action_mask"]
        move = greedy(grid, mask)
        if mask.sum() > 1:
            grids.append(pack(grid))
            masks.append(mask.astype(bool))
            moves.append(move)
            if rng.random() < bump:
                move = int(rng.choice(np.flatnonzero(mask)))
        env.step(move)
    return np.array(grids), np.array(masks), np.array(moves, dtype=np.int64)


def _save(folder: Path, bump: float, seeds: range) -> int:
    played = [play_hand(seed, bump) for seed in seeds]
    grids, masks, moves = (np.concatenate(part) for part in zip(*played, strict=True))
    hand = np.repeat(np.array(seeds), [len(p[2]) for p in played])
    file = folder / f"{seeds.start:07d}.npz"
    np.savez_compressed(file, grid=grids, mask=masks, move=moves, hand=hand)
    return len(moves)


def collect(
    folder: Path, hands: int, bump: float = BUMP, workers: int = 1, per_file: int = 250
) -> int:
    """Save hands 0 to `hands` - 1. Returns the number of choices saved."""
    if hands > FIRST_EVALUATION_SEED:
        raise ValueError("those seeds belong to the evaluation deals")
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError(f"{folder} already holds files")
    parts = [range(a, min(a + per_file, hands)) for a in range(0, hands, per_file)]
    save = partial(_save, folder, bump)
    if workers == 1:
        return sum(map(save, parts))
    with ProcessPoolExecutor(workers) as pool:
        return sum(pool.map(save, parts))


def split(hand: Array) -> npt.NDArray[np.bool_]:
    """Which choices are held out. Hands stay whole, or near-copies would leak into the check."""
    hands = np.unique(hand)
    first = hands[-max(1, round(HELD_OUT * len(hands)))]
    return np.asarray(hand >= first)


def main() -> None:
    parser = argparse.ArgumentParser(description="Save greedy's games for a network to copy.")
    parser.add_argument("--hands", type=int, default=30_000)
    parser.add_argument("--folder", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    print(f"{collect(args.folder, args.hands, workers=args.workers):,} choices saved")


if __name__ == "__main__":
    main()
