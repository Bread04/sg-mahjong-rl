# 0009: PPO uses separate nets, Zoo-tuned LunarLander settings, a no-clip ablation and a mask helper

**Date:** 2026-12-22
**Status:** accepted

## Context

Exercise 4 (`exercises/rl_basics/ppo.py`) is PPO-clip on LunarLander-v3, target mean return ≥ 200
over the last 100 games. LunarLander needs Box2D, which wasn't installed.

## Options and decisions

| Choice | Options | Decision |
|---|---|---|
| Physics engine | **Add `gymnasium[box2d]` to the `rl` extra**; stay on CartPole | Add it |
| Network | Shared trunk with two heads; **separate actor and critic** | Separate |
| Rollout | 8 envs × 128 steps (generic default); **16 envs × 1024 steps** (tuned for LunarLander) | 16 × 1024 |
| Ablations | **`--mode full / no-clip`**; more modes | full, no-clip |
| Action masking | **A `mask_logits` helper and test now**; wait for Exercise 5 | Now |

## Settings

From RL Baselines3 Zoo's `hyperparams/ppo.yml`, `LunarLander-v3` entry, checked at the source on
2026-12-22: 16 envs, 1024 steps per env, minibatch 64, 4 epochs, γ 0.999, λ 0.98, entropy
coefficient 0.01, 1M env steps. The entry doesn't set the rest, so these are Stable-Baselines3's
PPO defaults: learning rate 3e-4 (constant), clip 0.2, value-loss coefficient 0.5, gradient-norm
clip 0.5, advantages normalised per minibatch. 3 seeds per mode.

## Why

- **Box2D:** LunarLander has long games with late rewards, closer to Mahjong than CartPole. The
  wheel installs on Windows without SWIG. CI never installs the `rl` extra, so it is unaffected.
- **Separate nets:** LunarLander has 8 inputs, so a shared trunk saves nothing and adds a
  balancing knob (how much the value loss pulls on the shared body). Same choice as 0004. Mahjong,
  with a large tile encoder, is where a shared trunk pays.
- **16 × 1024:** a landing takes 100–1000 steps. 128-step windows would almost never hold a whole
  landing and would lean on the critic's early, poor guesses. γ 0.999 for the same reason: the
  landing bonus comes at the end.
- **Tuned settings from the start:** 0007 showed a published DQN config can fail. Here we start
  from the tuned config and change one thing per round from there.
- **no-clip:** the clip is PPO's main idea. Removing it, as 0006 removed the target net, shows
  what it does.
- **Mask now:** about 5 lines plus a test; easiest to understand on a small problem; Exercise 5 and
  Mahjong reuse it.

## Update 2026-12-22: budget raised to 2M steps

At 1M steps, `full` solved seeds 0 and 2 (at 966,656 and 950,272) and seed 1 ended at 157, still
climbing. One change, the same seeds: a 2M-step budget. Seed 1 solved at 1,048,576 (mean 221.4),
one batch past the old limit; seeds 0 and 2 solved at exactly the same steps as before, so runs
are reproducible from the seed. 2M is now the default. The ADR doesn't decide whether the steps
are too timid (KL ≤ 0.008, clip fraction ~4%); that's for a later one-change experiment.
