"""Exercise 5: PPO with action masking on Connect Four, against a scripted opponent.

Run:   uv run python -m exercises.rl_basics.connect_four --seed 0 --mode mask   (or no-mask)
       add --opponent attacker or builder for the blocking experiments (ADRs 0014, 0015)
Watch: uv run tensorboard --logdir runs
Needs the rl extra: uv sync --extra rl

Design choices are in ADR 0013. The player, coach and study step are Exercise 4's, unchanged. New
here: a two-player game, and the mask.

One step for the agent = its own move + the opponent's reply. So if the reply wins the game, the -1
lands on the agent's last move, its last chance to block.

Journal questions:
  - What did the mask buy? Compare the two modes' curves and their illegal moves.
  - The agent beats a random opponent. Does it block three in a row? Why might it not?
"""

from __future__ import annotations

import argparse
import math
from collections import Counter, deque
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from pettingzoo.classic.connect_four.connect_four import raw_env
from torch.utils.tensorboard import SummaryWriter

from exercises.rl_basics.ppo import CLIP, LR, Agent, explained_variance, update
from exercises.rl_basics.returns import gae

Obs = npt.NDArray[np.float32]  # 84 numbers: 42 squares x (my piece?, their piece?)
Mask = npt.NDArray[np.bool_]  # 7 columns: True = legal
Opponent = Callable[[Obs, Mask], int]

OBS_DIM, N_ACTIONS = 6 * 7 * 2, 7
N_TABLES, N_STEPS = 16, 128  # tables, and agent moves per table before the bell
GAMMA = 0.99  # a quick win is worth slightly more than a slow one
LAM = 0.95
TOTAL_STEPS = 500_000
SAVE_EVERY = 25  # updates between saved copies of the agent (for the visualiser, ADR 0012)
TEST_SEED = 10_000  # test games use different dice from training games
MODES = ("mask", "no-mask")


# Every way to get four in a row: 69 rows of 4 squares, numbered 0-41 from the top left.
LINES = np.array(
    [
        [(r + i * dr) * 7 + c + i * dc for i in range(4)]
        for r in range(6)
        for c in range(7)
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1))
        if r + 3 * dr < 6 and 0 <= c + 3 * dc < 7
    ]
)


def winning_moves(obs: Obs, mask: Mask) -> list[int]:
    """Columns where the player who moves next gets four in a row at once."""
    mine = obs[0::2].astype(bool)
    empty = ~(mine | obs[1::2].astype(bool))
    lands = empty & np.append(~empty[7:], [True] * 7)  # empty, with a piece or the floor below
    ready = LINES[mine[LINES].sum(axis=1) == 3]  # three of mine already
    missing = ready[~mine[ready]]  # the fourth square of each
    return sorted({int(s) % 7 for s in missing[lands[missing]] if mask[s % 7]})


def threats(obs: Obs, mask: Mask) -> list[int]:
    """Columns where the *other* player would win if it were their turn."""
    return winning_moves(obs.reshape(-1, 2)[:, ::-1].reshape(-1), mask)


def random_opponent(rng: np.random.Generator) -> Opponent:
    return lambda obs, mask: int(rng.choice(np.flatnonzero(mask)))


def attacker(rng: np.random.Generator) -> Opponent:
    """Random, but never misses a win: it punishes every threat the agent ignores (ADR 0014)."""
    return lambda obs, mask: int(rng.choice(winning_moves(obs, mask) or np.flatnonzero(mask)))


def builder(rng: np.random.Generator) -> Opponent:
    """Extends its longest line that can still become four, and takes wins. Never blocks (0015)."""

    def play(obs: Obs, mask: Mask) -> int:
        mine, theirs = obs[0::2], obs[1::2]
        length = np.where(theirs[LINES].any(axis=1), -1, mine[LINES].sum(axis=1))
        free = (mine + theirs).reshape(6, 7) == 0
        scores = np.full(N_ACTIONS, -2.0)  # below any legal column
        for column in np.flatnonzero(mask):
            square = (free[:, column].sum() - 1) * 7 + column  # where the piece lands
            scores[column] = length[(square == LINES).any(axis=1)].max()
        return int(rng.choice(np.flatnonzero(scores == scores.max())))

    return play


OPPONENTS = {"random": random_opponent, "attacker": attacker, "builder": builder}


class Table:
    """One Connect Four game from the agent's side: the opponent's moves happen inside `step`."""

    def __init__(self, opponent: Opponent) -> None:
        self.env = raw_env()
        self.opponent = opponent
        self.seat = "player_0"

    def reset(self, agent_first: bool) -> None:
        self.env.reset()
        self.seat = "player_0" if agent_first else "player_1"
        if not agent_first:
            self._reply()

    def observe(self) -> tuple[Obs, Mask]:
        """The board and the legal columns, as seen by whoever moves next."""
        o = self.env.observe(self.env.agent_selection)
        return o["observation"].astype(np.float32).reshape(-1), o["action_mask"].astype(bool)

    def step(self, action: int) -> tuple[int, bool]:
        """Play the agent's move, then the reply. Returns the agent's (reward, game over?)."""
        if not self.observe()[1][action]:
            return -1, True  # a full column loses on the spot (PettingZoo's own rule)
        self.env.step(action)
        if not self._over():
            self._reply()
        return self.env.rewards[self.seat], self._over()

    def _reply(self) -> None:
        self.env.step(self.opponent(*self.observe()))

    def _over(self) -> bool:
        return bool(self.env.terminations[self.seat])


def wilson(wins: int, games: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a win rate (Wilson): where the true rate plausibly is, given the luck."""
    p = wins / games
    centre = p + z**2 / (2 * games)
    spread = z * math.sqrt(p * (1 - p) / games + z**2 / (4 * games**2))
    scale = 1 + z**2 / games
    return (centre - spread) / scale, (centre + spread) / scale


def evaluate(
    agent: Agent,
    use_mask: bool,
    games: int,
    seed: int,
    make_opponent: Callable[[np.random.Generator], Opponent] = random_opponent,
) -> Counter[str]:
    """The test: favourite move every time (no dice), going first in every other game.
    Counts win / draw / loss; "illegal" is how many of the losses were a full column.
    "threat": turns where the opponent threatened exactly one column and the agent had no win of
    its own; "block": how many of those it blocked."""
    table = Table(make_opponent(np.random.default_rng(seed)))
    result: Counter[str] = Counter()
    for game in range(games):
        table.reset(agent_first=game % 2 == 0)
        done = False
        while not done:
            obs, mask = table.observe()
            with torch.no_grad():
                dist = agent.dist(torch.as_tensor(obs), torch.as_tensor(mask) if use_mask else None)
            action = int(dist.probs.argmax())
            danger = threats(obs, mask)
            if len(danger) == 1 and not winning_moves(obs, mask):
                result["threat"] += 1
                result["block"] += action == danger[0]
            reward, done = table.step(action)
        result[{1: "win", 0: "draw", -1: "loss"}[reward]] += 1
        result["illegal"] += not mask[action]
    return result


def train(seed: int, mode: str, opponent: str, total_steps: int, run_dir: Path) -> Agent:
    """Exercise 4's loop (play, score, study), with the mask remembered alongside each move."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    use_mask = mode == "mask"
    agent = Agent(OBS_DIM, N_ACTIONS)
    opt = torch.optim.Adam(agent.parameters(), lr=LR)
    writer = SummaryWriter(str(run_dir))

    tables = [Table(OPPONENTS[opponent](rng)) for _ in range(N_TABLES)]
    for table in tables:
        table.reset(agent_first=rng.random() < 0.5)
    recent: deque[int] = deque(maxlen=500)  # latest results: 1, 0 or -1

    shape = (N_STEPS, N_TABLES)
    b_obs, b_masks = np.zeros((*shape, OBS_DIM), np.float32), np.zeros((*shape, N_ACTIONS), bool)
    b_actions = torch.zeros(shape, dtype=torch.long)
    b_logprobs = torch.zeros(shape)
    rewards, values, dones = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    n_updates = total_steps // (N_TABLES * N_STEPS)
    torch.save(agent.state_dict(), run_dir / "agent_0000000.pt")

    for update_i in range(1, n_updates + 1):
        # 1. PLAY
        illegal = 0
        for t in range(N_STEPS):
            for e, table in enumerate(tables):
                b_obs[t, e], b_masks[t, e] = table.observe()
            obs = torch.as_tensor(b_obs[t])
            with torch.no_grad():
                dist = agent.dist(obs, torch.as_tensor(b_masks[t]) if use_mask else None)
                action = dist.sample()
                values[t] = agent.value(obs).numpy()
            b_actions[t], b_logprobs[t] = action, dist.log_prob(action)
            for e, (table, a) in enumerate(zip(tables, action.tolist(), strict=True)):
                illegal += not b_masks[t, e, a]
                rewards[t, e], dones[t, e] = table.step(a)
                if dones[t, e]:
                    recent.append(int(rewards[t, e]))
                    table.reset(agent_first=rng.random() < 0.5)

        # 2. SCORE: games cut off by the bell get the coach's guess for the rest.
        now = torch.as_tensor(np.stack([table.observe()[0] for table in tables]))
        with torch.no_grad():
            last_value = agent.value(now).numpy()
        advantages, returns = np.zeros(shape), np.zeros(shape)
        for e in range(N_TABLES):
            advantages[:, e], returns[:, e] = gae(
                rewards[:, e], values[:, e], dones[:, e], float(last_value[e]), GAMMA, LAM
            )

        # 3. STUDY
        batch = {
            "obs": torch.as_tensor(b_obs).reshape(-1, OBS_DIM),
            "actions": b_actions.reshape(-1),
            "logprobs": b_logprobs.reshape(-1),
            "advantages": torch.as_tensor(advantages.reshape(-1), dtype=torch.float32),
            "returns": torch.as_tensor(returns.reshape(-1), dtype=torch.float32),
        }
        if use_mask:  # the same mask as when the move was played, or the ratio is meaningless
            batch["masks"] = torch.as_tensor(b_masks).reshape(-1, N_ACTIONS)
        ev = explained_variance(torch.as_tensor(values.reshape(-1)), batch["returns"].double())
        stats = update(agent, opt, batch, CLIP)

        step = update_i * N_TABLES * N_STEPS
        win_rate = recent.count(1) / len(recent)
        stats |= {"win_rate_500": win_rate, "illegal_moves": illegal, "explained_variance": ev}
        for k, v in stats.items():
            writer.add_scalar(k, v, step)
        if update_i % SAVE_EVERY == 0 or update_i == n_updates:
            torch.save(agent.state_dict(), run_dir / f"agent_{step:07d}.pt")
            print(
                f"step {step:7d}  win rate {win_rate:.3f}  illegal {illegal:3d}  "
                f"kl {stats['approx_kl']:.4f}  clipfrac {stats['clip_fraction']:.3f}  "
                f"ev {ev:5.2f}  entropy {stats['entropy']:.3f}",
                flush=True,
            )
    writer.close()
    return agent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=MODES, default="mask")
    p.add_argument("--opponent", choices=OPPONENTS, default="random")
    p.add_argument("--steps", type=int, default=TOTAL_STEPS)
    args = p.parse_args()
    name = args.mode if args.opponent == "random" else f"{args.mode}-{args.opponent}"
    run_dir = Path(f"runs/connect_four/{name}_seed{args.seed}")
    agent = train(args.seed, args.mode, args.opponent, args.steps, run_dir)
    games = 1000
    for opponent, make_opponent in OPPONENTS.items():
        result = evaluate(agent, args.mode == "mask", games, TEST_SEED + args.seed, make_opponent)
        low, high = wilson(result["win"], games)
        print(
            f"TEST {name} seed {args.seed} vs {opponent}: {dict(result)}  "
            f"win rate {result['win'] / games:.1%} (95% interval {low:.1%} to {high:.1%})"
        )


if __name__ == "__main__":
    main()
