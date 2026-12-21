"""Exercise 2: REINFORCE with a learned value baseline on CartPole-v1.

Run:   uv run python -m exercises.rl_basics.reinforce --seed 0 --mode baseline
       (modes: baseline, scale, raw; see `advantages`)
Watch: uv run tensorboard --logdir runs
Needs the rl extra: uv sync --extra rl

Design choices (ADR 0004): separate policy and value nets; advantages normalised per episode.
Step 7: run 3 seeds per mode and compare them in TensorBoard.

Questions to answer in docs/journal.md:
  - Why does subtracting a baseline not bias the gradient?
  - Why .detach() the value in the advantage?
"""

from __future__ import annotations

import argparse
from collections import deque

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

from exercises.rl_basics.returns import discounted_returns, normalize

GAMMA = 0.99
SOLVED = 475.0  # mean return over the last 100 episodes


def mlp(n_in: int, n_out: int) -> nn.Sequential:
    """A small knob machine: n_in numbers in, n_out numbers out."""
    return nn.Sequential(
        nn.Linear(n_in, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, n_out)
    )


def run_episode(env: gym.Env, policy: nn.Module) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Play one full game. Returns (states, log_probs of the actions taken, rewards)."""
    states, log_probs, rewards = [], [], []
    obs, _ = env.reset()
    done = False
    while not done:
        state = torch.as_tensor(obs, dtype=torch.float32)
        dist = Categorical(logits=policy(state))  # scores -> odds, e.g. left 20%, right 80%
        action = dist.sample()  # roll the dice, so it keeps exploring
        obs, reward, terminated, truncated, _ = env.step(action.item())
        states.append(state)
        log_probs.append(dist.log_prob(action))  # how likely the action we took was
        rewards.append(float(reward))
        done = terminated or truncated
    return torch.stack(states), torch.stack(log_probs), np.array(rewards)


MODES = ("baseline", "scale", "raw")


def advantages(returns: torch.Tensor, values: torch.Tensor, mode: str) -> torch.Tensor:
    """The signal each step's log-prob is multiplied by.

    baseline: (return - V) normalised. ADR 0004's choice.
    scale:    return / std. Same size of step as baseline, but no baseline: the fair comparison.
              (Not normalize(returns): subtracting the mean is a baseline in disguise.)
    raw:      return. Textbook REINFORCE, no baseline and no rescaling.
    """
    if mode == "raw":
        return returns
    if mode == "scale":
        return returns / (returns.std(unbiased=False) + 1e-8)
    # detach: the policy loss must not change the value net; only the value loss does.
    adv = returns - values.detach()
    return torch.as_tensor(normalize(adv.numpy()), dtype=torch.float32)


def train(seed: int, mode: str, max_episodes: int, log_dir: str) -> float:
    """Train until solved or out of episodes. Returns the final mean return over 100 episodes."""
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    obs_dim = env.observation_space.shape[0]  # type: ignore[index]
    n_actions = int(env.action_space.n)  # type: ignore[attr-defined]

    policy, value = mlp(obs_dim, n_actions), mlp(obs_dim, 1)  # separate nets (ADR 0004)
    policy_opt = torch.optim.Adam(policy.parameters(), lr=3e-3)
    value_opt = torch.optim.Adam(value.parameters(), lr=1e-2)
    writer = SummaryWriter(log_dir)
    recent: deque[float] = deque(maxlen=100)
    mean100 = 0.0

    for episode in range(max_episodes):
        states, log_probs, rewards = run_episode(env, policy)
        dones = np.zeros_like(rewards)
        dones[-1] = 1.0  # the whole array is one game
        # shortcut: a game cut off at 500 steps counts as over (no bootstrap); fine for CartPole.
        returns = torch.as_tensor(discounted_returns(rewards, dones, GAMMA), dtype=torch.float32)

        values = value(states).squeeze(-1)  # predicted return for every state, shape (T,)
        policy_loss = -(log_probs * advantages(returns, values, mode)).mean()
        value_loss = ((values - returns) ** 2).mean()

        # The learning step, once per net: clear old pushes, work out new ones, turn the knobs.
        policy_opt.zero_grad()
        policy_loss.backward()
        policy_opt.step()
        if mode == "baseline":
            value_opt.zero_grad()
            value_loss.backward()
            value_opt.step()
            # Only logged here: in scale/raw the value net never trains, so its loss means nothing.
            writer.add_scalar("value_loss", value_loss.item(), episode)

        total = float(rewards.sum())
        recent.append(total)
        mean100 = float(np.mean(recent))
        writer.add_scalar("episode_return", total, episode)
        writer.add_scalar("mean_return_100", mean100, episode)
        if episode % 50 == 0:
            print(f"episode {episode:5d}  return {total:5.0f}  mean100 {mean100:6.1f}")
        if len(recent) == 100 and mean100 >= SOLVED:
            print(f"solved at episode {episode}: mean100 {mean100:.1f}")
            break

    writer.close()
    env.close()
    return mean100


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=MODES, default="baseline")
    p.add_argument("--episodes", type=int, default=3000)
    args = p.parse_args()
    train(args.seed, args.mode, args.episodes, f"runs/reinforce/{args.mode}_seed{args.seed}")


if __name__ == "__main__":
    main()
