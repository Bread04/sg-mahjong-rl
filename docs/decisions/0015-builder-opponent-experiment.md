# 0015: Repeat the blocking experiment with an opponent that builds attacks

**Date:** 2026-12-23
**Status:** accepted

## Context

0014's attacker always finished a win but its other moves were random, so it threatened only about
7 times per 100 games, and blocking rose only from about 10% to 21%. The owner's prediction was
about an opponent that attacks *aggressively*, which that one wasn't.

## Options

- **A. A builder:** each turn it extends its longest line that can still become four, and takes its
  wins. It never blocks.
- **B. Stop here** and leave defence to self-play in Phase 4.

## Decision

A, once. Only the opponent differs from 0013 and 0014. If blocking doesn't clearly improve, we stop
and move on: Connect Four is practice for Mahjong.

**The bar, set before training:** the agents trained on the builder block more than half of its
single threats on all 3 seeds. Safety check as in 0014: the low end of the 95% interval against the
random opponent stays above 90%.

## Why

- A lesson has to be punished *and* common. This changes how common it is.
- It never blocks, so the agent can still win by racing. That keeps the test about defence, not
  about a stronger opponent in general.

## Result 2026-12-23: the bar is met, the safety check is not

Blocking against the builder: 92 / 62 / 70% (it was 0-1%), above half on 3 of 3 seeds. But the win
rate against the random opponent fell to 81 / 85 / 83%, below the 90% check, and against random
play these agents block only 20-22%. They learned to beat the builder, not to defend in general.
The original Exercise 5 agents (0013) remain the exercise's result. Full table in the journal.
