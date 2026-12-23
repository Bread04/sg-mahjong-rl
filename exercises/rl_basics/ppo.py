"""Exercise 4: PPO-clip on LunarLander-v3. This is the algorithm you'll use for mahjong.

Run:   uv run python -m exercises.rl_basics.ppo --seed 0 --mode full   (modes: full, no-clip,
       value-clip)
Watch: uv run tensorboard --logdir runs
Needs the rl extra: uv sync --extra rl

Design choices (ADR 0009): separate player (actor) and coach (critic) nets, RL Zoo's tuned
LunarLander settings, up to 2M env steps, 3 seeds per mode, solved = last-100 mean >= 200.

The loop:
  1. PLAY:  16 tables (envs) at once, 1024 moves each, stopping mid-game if the bell rings.
  2. SCORE: per move, "better or worse than the coach expected?" (your `gae`).
  3. STUDY: 4 passes over the 16,384 moves in shuffled piles of 64. Clip: no move's chance
            moves more than 20% from what it was when played.
  4. Throw the moves away and play again with the improved player.

Dashboard (TensorBoard): approx_kl, clip_fraction, explained_variance, entropy.

Journal questions:
  - What does clip_fraction tell you? What value is healthy?
  - What does explained_variance near 0 mean about your critic?
  - Why must the mask also be applied when recomputing logprobs during the update?
"""

from __future__ import annotations

import argparse
import math
from collections import deque

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

from exercises.rl_basics.reinforce import mlp
from exercises.rl_basics.returns import gae, normalize

# RL Zoo, hyperparams/ppo.yml, LunarLander-v3 (checked 2026-12-22).
N_ENVS, N_STEPS = 16, 1024  # tables, and moves per table before the bell
MINIBATCH, EPOCHS = 64, 4  # study-pile size; passes over the moves
GAMMA = 0.999  # the landing bonus comes at the end, so the far future must still count
LAM = 0.98
ENT_COEF = 0.01
# Stable-Baselines3 PPO defaults (the Zoo entry doesn't set these).
LR = 3e-4
CLIP = 0.2
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5

SOLVED = 200.0  # mean return over the last 100 games
MODES = ("full", "no-clip", "value-clip")  # value-clip: ADR 0016


def mask_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Ban illegal moves: mask is True where a move is legal. -1e9, not -inf, so that a row with
    every move banned gives an even spread instead of NaN."""
    return logits.masked_fill(~mask, -1e9)


def _init(net: nn.Sequential, out_gain: float) -> nn.Sequential:
    """Orthogonal init (a PPO detail). out_gain 0.01 on the player: every move starts about equally
    likely, so early play explores instead of locking onto a random favourite."""
    layers = [m for m in net if isinstance(m, nn.Linear)]
    for layer in layers:
        nn.init.orthogonal_(layer.weight, math.sqrt(2) if layer is not layers[-1] else out_gain)
        nn.init.zeros_(layer.bias)
    return net


class Agent(nn.Module):
    """Two separate knob machines (ADR 0009): the player picks moves, the coach forecasts."""

    def __init__(self, obs_dim: int, n_actions: int) -> None:
        super().__init__()
        self.actor = _init(mlp(obs_dim, n_actions), out_gain=0.01)
        self.critic = _init(mlp(obs_dim, 1), out_gain=1.0)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        """The coach: one number per position, "points I expect from here"."""
        return self.critic(obs).squeeze(-1)

    def dist(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> Categorical:
        """The player: a chance for each move, with illegal moves banned first."""
        logits = self.actor(obs)
        if mask is not None:
            logits = mask_logits(logits, mask)
        return Categorical(logits=logits)


def policy_loss(
    new_logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, clip: float | None
) -> torch.Tensor:
    """PPO's clipped loss. clip=None is the no-clip ablation: full credit however far it moved."""
    ratio = (new_logp - old_logp).exp()  # chance now / chance when the move was played
    if clip is None:
        return -(ratio * adv).mean()
    clipped = ratio.clamp(1 - clip, 1 + clip) * adv  # credit capped at a 20% change
    # min = the pessimistic of the two: caps credit for good news, never hides bad news.
    return -torch.min(ratio * adv, clipped).mean()


def value_loss(
    pred: torch.Tensor, old_pred: torch.Tensor, returns: torch.Tensor, clip: float | None
) -> torch.Tensor:
    """The coach's loss: squared error. With clip, a forecast that has moved more than `clip`
    points toward the result stops learning from it (CleanRL's default; ours is None)."""
    error = (pred - returns) ** 2
    if clip is None:
        return error.mean()
    clipped = old_pred + (pred - old_pred).clamp(-clip, clip)  # at most `clip` points from before
    # max = the pessimistic of the two, like the min in policy_loss.
    return torch.max(error, (clipped - returns) ** 2).mean()


def explained_variance(pred: torch.Tensor, returns: torch.Tensor) -> float:
    """The coach's report card: 1 = perfect forecasts, 0 = no better than guessing the average."""
    return (1 - (returns - pred).var() / returns.var()).item()


def update(
    agent: Agent,
    opt: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    clip: float | None,
    epochs: int = EPOCHS,
    minibatch: int = MINIBATCH,
    value_clip: float | None = None,
) -> dict[str, float]:
    """STUDY: several passes over the rollout in shuffled piles. Returns the dashboard numbers."""
    n = len(batch["actions"])
    masks = batch.get("masks")
    band = CLIP if clip is None else clip  # no-clip still reports how far it strays past 20%
    stats: dict[str, list[float]] = {
        k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
    }
    for _ in range(epochs):
        for idx in torch.randperm(n).split(minibatch):
            # The same mask as when the move was played: otherwise "chance now" is out of a
            # different set of moves than "chance then", and the ratio is meaningless.
            dist = agent.dist(batch["obs"][idx], None if masks is None else masks[idx])
            new_logp = dist.log_prob(batch["actions"][idx])
            adv = normalize(batch["advantages"][idx])  # per pile: grades on the same scale
            p_loss = policy_loss(new_logp, batch["logprobs"][idx], adv, clip)
            v_pred, v_target = agent.value(batch["obs"][idx]), batch["returns"][idx]
            # old_pred is only read when clipping, so callers that don't clip needn't supply it.
            v_old = v_pred if value_clip is None else batch["values"][idx]
            v_loss = value_loss(v_pred, v_old, v_target, value_clip)
            entropy = dist.entropy().mean()  # bonus for keeping options open
            loss = p_loss + VF_COEF * v_loss - ENT_COEF * entropy
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD_NORM)
            opt.step()

            with torch.no_grad():
                log_ratio = new_logp - batch["logprobs"][idx]
                ratio = log_ratio.exp()
                stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                stats["clip_fraction"].append(((ratio - 1).abs() > band).float().mean().item())
                stats["policy_loss"].append(p_loss.item())
                stats["value_loss"].append(v_loss.item())
                stats["entropy"].append(entropy.item())
    return {k: float(np.mean(v)) for k, v in stats.items()}


def train(seed: int, mode: str, total_steps: int, log_dir: str) -> float:
    """Train until solved or out of steps. Returns the final mean return over 100 games."""
    torch.manual_seed(seed)
    # SAME_STEP: a finished table restarts in the same step and hands back its real last position
    # in info["final_obs"], so no step is spent on a reset that ignores the action.
    envs = gym.make_vec(
        "LunarLander-v3",
        num_envs=N_ENVS,
        vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )
    obs, _ = envs.reset(seed=seed)  # table i gets seed + i
    obs_dim = envs.single_observation_space.shape[0]  # type: ignore[index]
    n_actions = int(envs.single_action_space.n)  # type: ignore[attr-defined]

    agent = Agent(obs_dim, n_actions)
    opt = torch.optim.Adam(agent.parameters(), lr=LR)
    clip = None if mode == "no-clip" else CLIP
    value_clip = CLIP if mode == "value-clip" else None
    writer = SummaryWriter(log_dir)
    recent: deque[float] = deque(maxlen=100)
    ep_return = np.zeros(N_ENVS)
    mean100, step = 0.0, 0

    shape = (N_STEPS, N_ENVS)
    b_obs = torch.zeros((*shape, obs_dim))
    b_actions = torch.zeros(shape, dtype=torch.long)
    b_logprobs = torch.zeros(shape)
    rewards, values, dones = np.zeros(shape), np.zeros(shape), np.zeros(shape)

    for update_i in range(total_steps // (N_ENVS * N_STEPS)):
        # 1. PLAY
        for t in range(N_STEPS):
            o = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                dist = agent.dist(o)
                action = dist.sample()
                values[t] = agent.value(o).numpy()
            b_obs[t], b_actions[t], b_logprobs[t] = o, action, dist.log_prob(action)
            obs, reward, terminated, truncated, info = envs.step(action.numpy())
            ep_return += reward
            done = terminated | truncated
            rewards[t], dones[t] = reward, done
            # Cut off at 1000 steps while still flying: not a crash, the future still counted.
            # Fold the coach's guess for the real last position into the reward, because GAE
            # treats every done as "nothing after this".
            for i in np.flatnonzero(truncated & ~terminated):
                final = torch.as_tensor(info["final_obs"][i], dtype=torch.float32)
                with torch.no_grad():
                    rewards[t, i] += GAMMA * agent.value(final).item()
            step += N_ENVS
            for i in np.flatnonzero(done):
                recent.append(float(ep_return[i]))
                writer.add_scalar("episode_return", ep_return[i], step)
                ep_return[i] = 0.0

        # 2. SCORE: the bell rang mid-game, so the coach guesses the rest (last_value).
        with torch.no_grad():
            last_value = agent.value(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        advantages, returns = np.zeros(shape), np.zeros(shape)
        for e in range(N_ENVS):
            advantages[:, e], returns[:, e] = gae(
                rewards[:, e], values[:, e], dones[:, e], float(last_value[e]), GAMMA, LAM
            )

        # 3. STUDY
        batch = {
            "obs": b_obs.reshape(-1, obs_dim),
            "actions": b_actions.reshape(-1),
            "logprobs": b_logprobs.reshape(-1),
            "advantages": torch.as_tensor(advantages.reshape(-1), dtype=torch.float32),
            "returns": torch.as_tensor(returns.reshape(-1), dtype=torch.float32),
            "values": torch.as_tensor(values.reshape(-1), dtype=torch.float32),
        }
        # How well the coach forecast this rollout, measured before it studies it.
        ev = explained_variance(torch.as_tensor(values.reshape(-1)), batch["returns"].double())
        stats = update(agent, opt, batch, clip, value_clip=value_clip)

        mean100 = float(np.mean(recent)) if recent else 0.0
        writer.add_scalar("mean_return_100", mean100, step)
        writer.add_scalar("explained_variance", ev, step)
        for k, v in stats.items():
            writer.add_scalar(k, v, step)
        print(
            f"step {step:7d}  mean100 {mean100:7.1f}  kl {stats['approx_kl']:.4f}  "
            f"clipfrac {stats['clip_fraction']:.3f}  ev {ev:5.2f}  entropy {stats['entropy']:.3f}"
        )
        if len(recent) == 100 and mean100 >= SOLVED:
            print(f"solved at step {step} (update {update_i}): mean100 {mean100:.1f}")
            break

    writer.close()
    envs.close()
    return mean100


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=MODES, default="full")
    p.add_argument("--steps", type=int, default=2_000_000)  # 1M left seed 1 just short (ADR 0009)
    args = p.parse_args()
    train(args.seed, args.mode, args.steps, f"runs/ppo/{args.mode}_seed{args.seed}")


if __name__ == "__main__":
    main()
