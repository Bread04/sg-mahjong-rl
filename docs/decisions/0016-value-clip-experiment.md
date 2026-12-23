# 0016: Compare our PPO with CleanRL's, and test one difference: value clipping

**Date:** 2026-12-23
**Status:** accepted

## Context

Phase 0 ends with our PPO compared against CleanRL's `ppo.py`. Reading the two side by side, the core
matches and several details differ (table in the journal). One stands out: CleanRL also clips the
coach's loss, at 0.2. The policy's 0.2 is a ratio, but the coach's 0.2 is in points, and on
LunarLander the coach starts out wrong by about 70 points.

## Options

- **A. Write-up only.**
- **B. Write-up plus one experiment:** a `value-clip` mode in our PPO.
- **C. Test every difference separately.**

## Decision

B. Only the coach's loss changes from `full` (0009): same settings, seeds 0, 1 and 2, 2M-step budget.
CleanRL's extra factor of 1/2 on that loss is left out, so clipping is the only change.

**Prediction (owner), set before training:** it learns slower. It counts as right if `value-clip`
solves later than `full` on 3 of 3 seeds, or doesn't solve. `full` solved at 966,656 / 1,048,576 /
950,272 steps.

## Why

- A is enough to finish Phase 0, but only says what differs, not whether it matters.
- C costs many runs for little Mahjong benefit.
- Mahjong payouts vary a lot, so whether a limit in points is safe matters later.

## Result 2026-12-23: the prediction held

`value-clip` solved 0 of 3 seeds in 2M steps, ending at 107 / 105 / 97; `full` solved 3 of 3 by
1,048,576. Our PPO keeps the plain coach loss. If clipping is ever wanted for Mahjong, scale the
rewards first. Full table in the journal.
