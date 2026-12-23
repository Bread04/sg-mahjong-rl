"""Exercise 5: PPO with action masking on Connect Four, against a random opponent.

Run:   uv run python -m exercises.rl_basics.connect_four --seed 0 --mode mask   (or no-mask)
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


def random_opponent(rng: np.random.Generator) -> Opponent:
    return lambda obs, mask: int(rng.choice(np.flatnonzero(mask)))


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


def evaluate(agent: Agent, use_mask: bool, games: int, seed: int) -> Counter[str]:
    """The test: favourite move every time (no dice), going first in every other game.
    Counts win / draw / loss; "illegal" is how many of the losses were a full column."""
    table = Table(random_opponent(np.random.default_rng(seed)))
    result: Counter[str] = Counter()
    for game in range(games):
        table.reset(agent_first=game % 2 == 0)
        done = False
        while not done:
            obs, mask = table.observe()
            with torch.no_grad():
                dist = agent.dist(torch.as_tensor(obs), torch.as_tensor(mask) if use_mask else None)
            action = int(dist.probs.argmax())
            reward, done = table.step(action)
        result[{1: "win", 0: "draw", -1: "loss"}[reward]] += 1
        result["illegal"] += not mask[action]
    return result


def train(seed: int, mode: str, total_steps: int, run_dir: Path) -> Agent:
    """Exercise 4's loop (play, score, study), with the mask remembered alongside each move."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    use_mask = mode == "mask"
    agent = Agent(OBS_DIM, N_ACTIONS)
    opt = torch.optim.Adam(agent.parameters(), lr=LR)
    writer = SummaryWriter(str(run_dir))

    tables = [Table(random_opponent(rng)) for _ in range(N_TABLES)]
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
    p.add_argument("--steps", type=int, default=TOTAL_STEPS)
    args = p.parse_args()
    agent = train(
        args.seed, args.mode, args.steps, Path(f"runs/connect_four/{args.mode}_seed{args.seed}")
    )
    games = 1000
    result = evaluate(agent, args.mode == "mask", games, TEST_SEED + args.seed)
    low, high = wilson(result["win"], games)
    print(
        f"TEST {args.mode} seed {args.seed}: {dict(result)}  "
        f"win rate {result['win'] / games:.1%} (95% interval {low:.1%} to {high:.1%})"
    )


if __name__ == "__main__":
    main()
