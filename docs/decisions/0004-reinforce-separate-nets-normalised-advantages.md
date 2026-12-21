# 0004: REINFORCE uses separate policy and value nets, with normalised advantages

**Date:** 2026-12-21
**Status:** accepted

## Context

Exercise 2 (`exercises/rl_basics/reinforce.py`) is REINFORCE with a learned value baseline on
CartPole-v1. Two design choices come before the code: how the policy and value networks are laid
out, and whether advantages are rescaled before the policy update.

## Options

**Network layout**
- **A. Separate networks.** Each loss changes only its own weights, so they can't interfere, and a failure is easy to trace to one net. Reading CartPole's 4-number state twice costs nothing.
- **B. Shared trunk, two heads.** Reads the state once and shares features, which pays off on large states (a Mahjong table, pixels). Early on the value loss is about the size of the return (up to 500), so its gradient can swamp the policy's unless the loss is weighted.

**Advantage scaling**
- **A. Normalise per episode** (`normalize()` from Exercise 1). Keeps each advantage's sign relative to the mean and the ranking of steps, and makes every update about the same size. Steadier and less sensitive to the learning rate. Side effect: about half the steps count as "worse" even in a good episode.
- **B. Raw.** The textbook form. The step size swings with how wrong the critic happens to be, so training is noisier.

## Decision

Separate networks, and advantages normalised per episode.

## Why

Exercise 2 is about seeing the baseline lower the variance, so the setup should be as easy to read
and as stable as possible. A shared trunk comes later in PPO and in the Mahjong agent, where reading
the state is expensive. Step 7 of the exercise turns the baseline off, so the noisy version is
still seen and compared.
