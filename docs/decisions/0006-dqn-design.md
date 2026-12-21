# 0006: DQN uses Huber loss, a hard-synced target net and ablation modes

**Date:** 2026-12-22
**Status:** accepted

## Context

Exercise 3 (`exercises/rl_basics/dqn.py`) is DQN on CartPole-v1. Five choices come before the code.

## Options and decisions

| Choice | Options | Decision |
|---|---|---|
| Loss | MSE; **Huber** (squared for small errors, linear for big ones) | Huber |
| Target-net update | **Hard copy every N steps**; soft blend every step (Polyak) | Hard copy every 500 steps |
| Ablations | **`--mode full / no-target / no-replay`**, like Exercise 2's `--mode` | Yes |
| Budget | Episodes; **env steps** | 100k env steps, 3 seeds per mode, solved = last-100 mean ≥ 475 |
| Variant | **Vanilla DQN**; Double DQN | Vanilla first |

## Why

- **Huber:** one wildly wrong target can't cause a huge update. Standard since the Atari DQN paper.
- **Hard copy:** what the exercise describes, and the easiest to picture: the answer key stands still
  for 500 steps.
- **Modes:** taking one trick away at a time shows what each is for, as removing the baseline did in
  Exercise 2. `no-target` uses the live net for the targets; `no-replay` trains on only the latest 64
  steps.
- **Steps:** DQN learns every step, not every game, so it's measured in steps.
- **Vanilla:** Double DQN fixes over-estimated Q-values. We try it only if vanilla runs stall.

## Update 2026-12-22: learning rate and budget

With LR 1e-3 and 100k steps, no run solved (full: 180, 308, 117) and seed 2 forgot what it had
learned (317 → 117). LR 2.5e-4 alone was within noise (91, 370, 256). LR 2.5e-4 with **300k
steps** solved seeds 1 and 2 (at steps 167,544 and 135,629); seed 0 reached 453 and ended at 413.
Both are now the defaults.
