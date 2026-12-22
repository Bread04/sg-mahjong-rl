# 0008: Exercise 3's 2-of-3 result is accepted; Phase 0 moves on

**Date:** 2026-12-22
**Status:** accepted

## Context

Exercise 3 (DQN on CartPole-v1) had a target of mean return ≥ 475 on 3 of 3 seeds. The best
settings (0006, round 3) solved 2 of 3; seed 0 peaked at 453 and ended at 413. Four more rounds,
including Double DQN and a published configuration (0007), did no better. The journal for
2026-12-22 has the full tables.

## Options

- **A. Accept 2 of 3, record it, move on to Exercise 4.**
- **B. Run more seeds now** to tell "works 2/3 of the time" from "works 1/3 of the time".
- **C. Park it and revisit before Phase 1.**

## Decision

A.

## Why

- The exercise's purpose was the lessons, and it taught them: frozen targets stop prices running
  away, stale replay data can mislead, and 3 seeds can't separate 2/3 from 1/3.
- DQN is not the Mahjong algorithm (4 players, hidden information, non-stationary opponents);
  PPO is. Time spent on PPO pays off later; more DQN seeds don't.
- The result stays on record as **not met**, so nobody later reads Exercise 3 as passed.
