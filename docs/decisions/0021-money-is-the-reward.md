# 0021: Money is the only reward for now, shaping is a Phase 4 experiment

**Date:** 2026-12-24
**Status:** accepted

## Context

The agent needs a reward. The real one, money won or lost, comes late: mostly at the end of a hand.
Reward shaping adds small extra rewards along the way, for example for getting one step closer to
winning (lower shanten). It can speed up learning, but the agent may chase the hints instead of the money.

## Options

- **A.** Money only, then test shaping in Phase 4.
- **B.** Shaping from the start.
- **C.** "Win = 1": simple, but it teaches rushing cheap hands and ignores what a loss costs.

## Decision

A. "Shaping on or off" becomes one of the Phase 4 ablations.

## Why

- Phase 2 builds the evaluation. Before that we could not tell whether shaping helped.
- Phase 3 starts the agent from a copy of the rule bot, which may make shaping unnecessary.

## Consequences

- `game.py` records every payment and when it happened, so rewards can change without touching the rules.
- The Phase 4 test uses potential-based shaping: extra reward = γ·Φ(next) − Φ(current), with Φ = 0 once
  the hand ends. Undoing progress costs what making it earned, so going in circles gains nothing.
