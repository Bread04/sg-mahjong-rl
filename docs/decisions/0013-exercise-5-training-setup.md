# 0013: Exercise 5 trains PPO against a random opponent, with and without the mask

**Date:** 2026-12-23
**Status:** accepted

## Context

Exercise 5 (`exercises/rl_basics/connect_four.py`) reuses Exercise 4's PPO on Connect Four (0011).

## Options and decisions

| Choice | Options | Decision |
|---|---|---|
| Opponent | **Random**; self-play | Random |
| Who moves first | Always the agent; **50/50** | 50/50, in training and in the test |
| Discount γ | 1; **0.99** | 0.99 |
| Network | **Exercise 4's `Agent`** (two separate 84-64-64 MLPs); CNN | Existing; revisit only if it misses the target |
| Experiment | Mask only; **mask vs no mask** | `--mode mask / no-mask`; without the mask an illegal move loses the game |
| Pass mark | Win rate alone; **95% interval** | 1,000 new games per seed, 3 seeds; the low end of each interval above 90%; a draw is not a win |

## Why

- **Random opponent:** it is the target, and it keeps masking the only new idea. Self-play is Phase 4.
  The cost: a random opponent rarely punishes mistakes, so passing doesn't prove good blocking.
- **50/50:** moving first is an advantage; always starting would inflate the score.
- **γ 0.99:** a quick win is worth slightly more than a slow one.
- **Interval:** the ground rule that results come with one. Three separate intervals, not one pooled
  one, because each seed is a different agent.

## Details Claude chose while building (not separately discussed)

- 500,000 agent moves per run, no early stop, so both modes get the same budget.
- 16 tables x 128 moves per rollout: games are short, so long rollouts aren't needed.
- λ 0.95, Stable-Baselines3's PPO default. Everything else is unchanged from 0009.
- In the test the agent plays its favourite move instead of rolling the dice.
- Wilson's formula for the interval: the simple one misbehaves near 100%.
