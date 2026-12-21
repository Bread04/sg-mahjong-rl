"""Exercise 3: DQN on CartPole-v1.

Run:   uv run python -m exercises.rl_basics.dqn --seed 0 --mode full
       (modes: full, no-target, no-replay, double)
Watch: uv run tensorboard --logdir runs
Needs the rl extra: uv sync --extra rl

Design choices (ADR 0006): Huber loss, target net hard-synced every 500 steps, vanilla DQN,
300k env steps per run, 3 seeds per mode.

Steps:
  1. Q-network: obs -> Q-value per action.
  2. Replay buffer (fixed-size ring buffer of (s, a, r, s', done)).
  3. Epsilon-greedy exploration with a linear decay schedule.
  4. TD target: r + gamma * max_a' Q_target(s', a') * (1 - done)
  5. Target network, synced every N steps.
  6. Ablate: no target net; no replay buffer. Plot all three.

Journal questions:
  - Why does DQN need a target network when policy-gradient methods don't?
  - What is the "deadly triad"? Which two parts of it does this setup contain?
  - Why will DQN be the WRONG choice for mahjong? (hint: 4 players, hidden info, non-stationarity)
"""

from __future__ import annotations

import argparse
import copy
from collections import deque

import gymnasium as gym
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from exercises.rl_basics.reinforce import mlp

GAMMA = 0.99
SOLVED = 475.0  # mean return over the last 100 episodes
LR = 2.5e-4  # 1e-3 forgot what it learned (seed 2 fell from 317 to 117)
BUFFER_SIZE = 50_000
BATCH = 64
LEARN_START = 1_000  # random steps to fill the notebook before the first lesson
TARGET_SYNC = 500  # steps between copies of the live net into the frozen one
EPS_START, EPS_END, EPS_DECAY_STEPS = 1.0, 0.05, 10_000

MODES = ("full", "no-target", "no-replay", "double")


def td_target(
    rewards: torch.Tensor,
    next_q: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    pick: torch.Tensor | None = None,
) -> torch.Tensor:
    """The answer key: r + gamma * (price next) * (1 - done). next_q is (batch, n_actions).

    pick=None: plain DQN, the frozen copy's own best price (max).
    pick given: Double DQN, the frozen copy's price for the button the live brain picked.
    """
    if pick is None:
        best = next_q.max(dim=1).values  # picks and prices with one brain: over-optimistic
    else:
        best = next_q.gather(1, pick.unsqueeze(1)).squeeze(1)
    # (1 - done) is the final whistle: after a fall there is no next situation to price.
    return rewards + gamma * best * (1.0 - dones)


def epsilon(step: int) -> float:
    """Chance of a random action: EPS_START, falling in a straight line to EPS_END, then flat."""
    frac = min(step / EPS_DECAY_STEPS, 1.0)
    return EPS_START + frac * (EPS_END - EPS_START)


class ReplayBuffer:
    """The notebook: the last `capacity` steps; when full, each new one overwrites the oldest."""

    def __init__(self, capacity: int, obs_dim: int) -> None:
        self.capacity, self.i = capacity, 0  # i counts every add; i % capacity is the slot
        self.s = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s2 = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.d = np.zeros(capacity, dtype=np.float32)

    def add(self, s: np.ndarray, a: int, r: float, s2: np.ndarray, d: float) -> None:
        k = self.i % self.capacity
        self.s[k], self.a[k], self.r[k], self.s2[k], self.d[k] = s, a, r, s2, d
        self.i += 1

    def __len__(self) -> int:
        return min(self.i, self.capacity)

    def sample(self, n: int, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        """A random handful of n steps; everything, if the notebook holds n or fewer."""
        idx = np.arange(len(self)) if len(self) <= n else rng.integers(0, len(self), n)
        return tuple(torch.as_tensor(x[idx]) for x in (self.s, self.a, self.r, self.s2, self.d))


def train(seed: int, mode: str, total_steps: int, log_dir: str) -> float:
    """Train until solved or out of steps. Returns the final mean return over 100 episodes."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    obs_dim = env.observation_space.shape[0]  # type: ignore[index]
    n_actions = int(env.action_space.n)  # type: ignore[attr-defined]

    q = mlp(obs_dim, n_actions)  # the brain: 4 numbers in, one price per button out
    # no-target: the answer key comes from the live brain itself, so it moves with every lesson.
    target = q if mode == "no-target" else copy.deepcopy(q)
    opt = torch.optim.Adam(q.parameters(), lr=LR)
    # no-replay: a notebook holding only the latest BATCH steps. Same batch size as full, so the
    # only change is losing the random mix of old steps (one change at a time).
    buf = ReplayBuffer(BATCH if mode == "no-replay" else BUFFER_SIZE, obs_dim)
    writer = SummaryWriter(log_dir)
    recent: deque[float] = deque(maxlen=100)
    mean100, ep_return, episode = 0.0, 0.0, 0

    for step in range(total_steps):
        if rng.random() < epsilon(step):
            action = int(rng.integers(n_actions))  # explore: press a random button
        else:
            with torch.no_grad():
                action = int(q(torch.as_tensor(obs)).argmax())  # the best-priced button
        next_obs, reward, terminated, truncated, _ = env.step(action)
        # Only a fall ends the future. A 500-step cut-off isn't the stick's fault: store it as
        # not done, so its answer key still counts the next situation.
        buf.add(obs, action, float(reward), next_obs, float(terminated))
        obs, ep_return = next_obs, ep_return + float(reward)

        if terminated or truncated:
            recent.append(ep_return)
            mean100 = float(np.mean(recent))
            writer.add_scalar("episode_return", ep_return, step)
            writer.add_scalar("mean_return_100", mean100, step)
            if episode % 20 == 0:
                print(f"step {step:6d}  episode {episode:4d}  mean100 {mean100:6.1f}")
            if len(recent) == 100 and mean100 >= SOLVED:
                print(f"solved at step {step} (episode {episode}): mean100 {mean100:.1f}")
                break
            obs, _ = env.reset()
            ep_return, episode = 0.0, episode + 1

        if step >= LEARN_START:
            s, a, r, s2, d = buf.sample(BATCH, rng)
            with torch.no_grad():  # the answer key is a fixed number to aim at, not trained
                # double: the live brain picks the next button; the frozen copy prices it.
                pick = q(s2).argmax(dim=1) if mode == "double" else None
                y = td_target(r, target(s2), d, GAMMA, pick)
            pred = q(s).gather(1, a.unsqueeze(1)).squeeze(1)  # price of the button pressed
            loss = F.smooth_l1_loss(pred, y)  # Huber: a wild miss can't yank the knobs too hard
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % TARGET_SYNC == 0:
                target.load_state_dict(q.state_dict())  # refresh the frozen copy (no-op if same)
            if step % 1000 == 0:
                writer.add_scalar("loss", loss.item(), step)
                writer.add_scalar("mean_q", pred.mean().item(), step)
                writer.add_scalar("epsilon", epsilon(step), step)

    writer.close()
    env.close()
    return mean100


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=MODES, default="full")
    p.add_argument("--steps", type=int, default=300_000)
    args = p.parse_args()
    train(args.seed, args.mode, args.steps, f"runs/dqn/{args.mode}_seed{args.seed}")


if __name__ == "__main__":
    main()
