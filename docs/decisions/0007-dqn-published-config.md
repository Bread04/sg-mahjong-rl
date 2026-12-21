# 0007: A published DQN configuration, tried and rejected

**Date:** 2026-12-22
**Status:** rejected after testing; 0006's round-3 settings stand

## Context

Four tuning rounds, one change each, left plain DQN at 475 on 2 of 3 seeds (see 0006's update).
Double DQN solved 1 of 3, and a 300k-step replay buffer solved 1 of 3. Every failing run climbed
close to 475 and then collapsed.

## Options

- **A. Record "2 of 3" as the result and move on to PPO.** Honest, but the roadmap's 3-seed bar is not met.
- **B. One more single change (gradient clipping).** Might work; might be a fifth round with the same result.
- **C. Take a published, tuned configuration.** Likely to work, but it changes many things at once, so we
  won't learn which change mattered.

## Decision

C. Values from RL Baselines3 Zoo's `hyperparams/dqn.yml` CartPole-v1 entry (marked "Almost Tuned")
plus Stable-Baselines3's DQN defaults, checked at the source on 2026-12-22:

| Setting | Before | Now | Source |
|---|---|---|---|
| Learning rate | 2.5e-4 | 2.3e-3 | zoo |
| Buffer | 50k | 100k | zoo |
| Training | 1 batch every step | 128 batches every 256 steps | zoo |
| Target sync | every 500 steps | every 10 env steps (still frozen during each burst) | zoo |
| Exploration | 1.0 → 0.05 over 10k | 1.0 → 0.04 over 8k | zoo (0.16 × 50k) |
| Network | 2 × 64 Tanh | 2 × 256 ReLU | zoo, SB3 |
| Gradient clipping | none | max norm 10 | SB3 default |

Unchanged: Huber loss, γ = 0.99, batch 64, 1k random steps first, and the "solved" bar (mean of the
last 100 training games ≥ 475, 3 seeds). The zoo trains for 50k steps; we keep the 300k cap, because
our bar alone needs about 47,500 steps of near-perfect play.

## Why

The owner's goal is to understand DQN, and the four rounds already taught its instability. A known-good
configuration would give a working baseline for the ablation, at the cost of not knowing which change
mattered.

## Result and final decision

Solved 0 of 3 (300k steps). Every seed peaked early (265 at 44k, 378 at 68k, 215 at 98k) and then
collapsed to about 100, with mean Q at 109–112, above the 100 any CartPole state can be worth. A likely
reason, not tested: the zoo tunes for 50k steps judged by a separate greedy evaluation, and this learning
rate (2.3e-3) diverges over 300k steps of training.

Reverted to 0006's round-3 settings (LR 2.5e-4, 300k steps, 50k buffer), which solved 2 of 3 seeds.
Exercise 3's target, 475 on 3 seeds, is **not met**. Changing how "solved" is measured after seeing the
results was ruled out as moving the goalposts. The roadmap's Phase 0 exit criterion needs an explicit
decision about this once PPO (Exercise 4) is done.
