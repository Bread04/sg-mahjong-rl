"""Duplicate play: one challenger against three opponents, on the same tiles (ADR 0026).

Run:   uv run python -m sgmj.eval.duplicate --challenger greedy --opponent random
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from sgmj.agents.baselines import NewPlayer, greedy_player, random_player
from sgmj.env.pz_env import MahjongEnv
from sgmj.env.wall import NUM_SEATS

PLAYERS: dict[str, NewPlayer] = {"random": random_player, "greedy": greedy_player}
FIRST_SEED = 1_000_000  # evaluation deals start here. Never train on them.
DEALS = 1_000


@dataclass(frozen=True)
class Hand:
    """How one hand went for the challenger."""

    money: float
    won: bool
    threw_winner: bool


@dataclass(frozen=True)
class Scorecard:
    deals: int
    money: float  # per hand
    margin: float  # the 95% confidence interval is money ± margin
    win_rate: float
    throw_rate: float  # how often it threw the winning tile

    def within(self, limit: float) -> bool:
        """Is the whole range within `limit` dollars of zero? A close match needs enough deals."""
        return abs(self.money) + self.margin <= limit

    def __str__(self) -> str:
        low, high = self.money - self.margin, self.money + self.margin
        verdict = "better" if low > 0 else "worse" if high < 0 else "could be luck"
        return (
            f"{self.deals:,} deals, {self.deals * NUM_SEATS:,} hands\n"
            f"money per hand   ${self.money:.2f} ± ${self.margin:.2f}"
            f"   (95% CI {low:.2f} to {high:.2f}): {verdict}\n"
            f"wins             {self.win_rate:.1%} of hands\n"
            f"throws winner    {self.throw_rate:.1%} of hands"
        )


def play_deal(challenger: NewPlayer, opponent: NewPlayer, seed: int) -> list[Hand]:
    """Play one deal four times, with the challenger in each seat once."""
    env = MahjongEnv()
    hands = []
    for seat in range(NUM_SEATS):
        env.reset(seed=seed)
        # A chair's luck depends on the deal and the chair, not on who sits there
        players = [
            (challenger if chair == seat else opponent)(seed * NUM_SEATS + chair)
            for chair in range(NUM_SEATS)
        ]
        while not env.game.done:
            seen = env.observe(env.agent_selection)
            env.step(players[env.game.current](seen["observation"], seen["action_mask"]))
        game = env.game
        hands.append(Hand(game.money[seat], game.winner == seat, game.thrower == seat))
    return hands


def scorecard(deals: Sequence[Sequence[Hand]]) -> Scorecard:
    """The four hands of a deal share their tiles, so each deal counts as one number."""
    if len(deals) < 2:
        raise ValueError("a range needs at least 2 deals")
    averages = np.array([np.mean([hand.money for hand in deal]) for deal in deals])
    hands = [hand for deal in deals for hand in deal]
    return Scorecard(
        deals=len(deals),
        money=float(averages.mean()),
        # shortcut: 1.96 is too narrow for small samples, use Student's t below about 30 deals
        margin=float(1.96 * averages.std(ddof=1) / np.sqrt(len(deals))),
        win_rate=float(np.mean([hand.won for hand in hands])),
        throw_rate=float(np.mean([hand.threw_winner for hand in hands])),
    )


def compare(
    challenger: NewPlayer,
    opponent: NewPlayer,
    deals: int = DEALS,
    first_seed: int = FIRST_SEED,
    workers: int = 1,
) -> Scorecard:
    play = partial(play_deal, challenger, opponent)
    seeds = range(first_seed, first_seed + deals)
    if workers == 1:
        return scorecard([play(seed) for seed in seeds])
    with ProcessPoolExecutor(workers) as pool:
        return scorecard(list(pool.map(play, seeds, chunksize=4)))


def find_player(name: str) -> NewPlayer:
    """A player by name, or a saved network by its .pt file."""
    if name in PLAYERS:
        return PLAYERS[name]
    path = Path(name)
    if path.suffix != ".pt" or not path.exists():
        raise SystemExit(f"no player called {name}: use {', '.join(PLAYERS)} or a .pt file")
    from sgmj.rl.bc import network_player  # needs PyTorch, which the simple players don't

    return partial(network_player, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Is one player better, or just luckier?")
    parser.add_argument("--challenger", default="greedy", help="random, greedy or a .pt file")
    parser.add_argument("--opponent", default="random", help="random, greedy or a .pt file")
    parser.add_argument("--deals", type=int, default=DEALS, help="choose this before you run")
    parser.add_argument("--within", type=float, help="also say if it is this close to equal, in $")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    challenger, opponent = find_player(args.challenger), find_player(args.opponent)
    print(f"{args.challenger} against three {args.opponent} players")
    card = compare(challenger, opponent, args.deals, workers=args.workers)
    print(card)
    if args.within is not None:
        verdict = "yes" if card.within(args.within) else "no"
        print(f"within ${args.within:.2f} of equal: {verdict}")


if __name__ == "__main__":
    main()
