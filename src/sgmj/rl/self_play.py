"""Self-play hands: the network plays itself, older versions and greedy (ADR 0028)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import torch

from sgmj.agents.baselines import greedy_player
from sgmj.env.pz_env import MahjongEnv
from sgmj.env.wall import NUM_SEATS
from sgmj.rl.bc import load
from sgmj.rl.collect import pack
from sgmj.rl.model import PolicyNet

Array = npt.NDArray[Any]
SELF, OLDER, GREEDY = 0, 1, 2  # who else is at the table
NEWEST = -1  # the network that is learning


@dataclass(frozen=True)
class Job:
    """Some hands for one worker to play side by side."""

    first_seed: int
    hands: int
    learner: Path
    stamp: int  # changes whenever the learner's file does
    older: tuple[Path, Path, Path]
    against_self: float = 0.5
    against_older: float = 0.3  # the rest are against greedy


class Played(NamedTuple):
    # One row per choice the learner made, seat by seat
    grids: Array
    hidden: Array  # the other three hands: next, opposite, previous
    masks: Array
    moves: Array
    logps: Array  # log of the chance it gave its move
    rewards: Array  # money until that seat's next choice
    last: Array  # the seat's last choice of the hand
    # One row per hand
    kinds: Array
    money: Array  # of one learning seat
    won: Array  # share of the learning seats
    threw: Array


@lru_cache(maxsize=32)
def _net(path: Path, stamp: int) -> PolicyNet:
    torch.set_num_threads(1)  # many workers side by side, so one core each
    return load(path)[0]


class Table:
    def __init__(self, seed: int, job: Job) -> None:
        self.env = MahjongEnv()
        self.env.reset(seed=seed)
        rng = np.random.default_rng([seed, 2])  # separate from the wall's luck
        roll = rng.random()
        self.me = int(rng.integers(NUM_SEATS))
        self.kind = GREEDY
        if roll < job.against_self:
            self.kind = SELF
        elif roll < job.against_self + job.against_older:
            self.kind = OLDER
        learners = range(NUM_SEATS) if self.kind == SELF else [self.me]
        self.choices: dict[int, list[list[Any]]] = {seat: [] for seat in learners}
        self._skip_forced_moves()

    def player(self) -> int:
        """Who decides now: NEWEST, one of the three older versions, or 3 for greedy."""
        seat = self.env.game.current
        if seat in self.choices:
            return NEWEST
        return 3 if self.kind == GREEDY else (seat - self.me - 1) % NUM_SEATS

    def choose(self, move: int, logp: float) -> None:
        game, seat = self.env.game, self.env.game.current
        if seat in self.choices:
            others = [game.hands[(seat + k) % NUM_SEATS] for k in range(1, NUM_SEATS)]
            row = [pack(self.grid), np.array(others, np.uint8), self.mask, move, logp, 0.0]
            self.choices[seat].append(row)
        self._step(move)
        self._skip_forced_moves()

    def _step(self, move: int) -> None:
        self.env.step(move)
        for seat, rows in self.choices.items():
            if rows:  # money before a seat's first choice wasn't earned by any choice
                rows[-1][-1] += self.env.rewards[f"player_{seat}"]

    def _skip_forced_moves(self) -> None:
        while not self.env.game.done:
            seen = self.env.observe(self.env.agent_selection)
            self.grid, self.mask = seen["observation"], seen["action_mask"].astype(bool)
            if self.mask.sum() > 1:
                return
            self._step(int(self.mask.argmax()))


def _ask(net: PolicyNet, tables: Sequence[Table], rng: np.random.Generator) -> tuple[Array, Array]:
    """A move for every table, drawn by the network's own chances, and the log of its chance."""
    with torch.no_grad():
        grids = torch.from_numpy(np.stack([t.grid for t in tables]))
        masks = torch.from_numpy(np.stack([t.mask for t in tables]))
        logps = net(grids, masks).log_softmax(1).numpy()
    # Adding this noise and taking the largest is the same as drawing by chance
    moves = (logps + rng.gumbel(size=logps.shape)).argmax(1)
    return moves, logps[np.arange(len(moves)), moves]


def play(job: Job) -> Played:
    rng = np.random.default_rng([job.first_seed, 3])
    greedy = greedy_player(0)
    tables = [Table(job.first_seed + i, job) for i in range(job.hands)]
    # All tables wait for each other, so each network answers many at once
    while live := [t for t in tables if not t.env.game.done]:
        asked = defaultdict(list)
        for table in live:
            asked[table.player()].append(table)
        for player, waiting in asked.items():
            if player == 3:
                for t in waiting:
                    t.choose(greedy(t.grid, t.mask.astype(np.int8)), 0.0)
                continue
            path, stamp = (job.learner, job.stamp) if player == NEWEST else (job.older[player], -1)
            moves, logps = _ask(_net(path, stamp), waiting, rng)
            for t, move, logp in zip(waiting, moves.tolist(), logps.tolist(), strict=True):
                t.choose(move, logp)

    paths = [rows for t in tables for rows in t.choices.values() if rows]
    columns = [np.array(c) for c in zip(*(row for rows in paths for row in rows), strict=True)]
    last = np.zeros(len(columns[0]), dtype=bool)
    last[np.cumsum([len(rows) for rows in paths]) - 1] = True
    games = [(t.env.game, t.choices) for t in tables]
    columns += [
        last,
        np.array([t.kind for t in tables]),
        np.array([t.env.game.money[t.me] for t in tables], dtype=float),
        np.array([(g.winner in seats) / len(seats) for g, seats in games]),
        np.array([(g.thrower in seats) / len(seats) for g, seats in games]),
    ]
    return Played(*columns)
