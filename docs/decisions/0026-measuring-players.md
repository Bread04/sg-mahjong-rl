# 0026: Measuring whether one player is better than another

**Date:** 2026-12-24
**Status:** accepted

## Context

Mahjong has a lot of luck. Before training anything we need a test that tells skill from luck, and
simple players to try it on. In a trial outside the repo, one hand swung by about $16, so a few hands
prove nothing.

## Options

1. The table:
   - **A.** One challenger against three copies of an opponent. Each deal is played four times, with the
     challenger in each seat once.
   - **B.** Two against two.
2. What a player may see:
   - **A.** Only the observation and the action mask (ADR 0025).
   - **B.** The whole game.
3. When the greedy player claims a tile:
   - **A.** Only if it gets closer to winning and the hand can still score.
   - **B.** Whenever it gets closer.
4. The main measure:
   - **A.** Money per hand, with the win rate and how often the player throws the winning tile.
   - **B.** Final ranking over full sessions.
5. How many hands:
   - **A.** Fixed before the run: 1,000 deals, 4,000 hands.
   - **B.** Until the result looks clear.
6. Tag Phase 1 as `v0.1.0`: **A.** yes, **B.** no.

## Decision

1A, 2A, 3A, 4A, 5A, 6A.

## Why

- 1A measures one player's skill, and later fits "one new agent against three old ones".
- 2A: nobody can peek, and any player can face any other, neural networks included.
- 3A: a finished hand worth 0 points can't win.
- 4A is what the agent is trained on (ADR 0021). Rankings need session rules, so they come before Phase 4.
- 5A: stopping when the answer looks good lets luck decide when to stop.

## How the range is worked out

The four hands of a deal share their tiles, so they are not independent. Each deal gives one number, the
challenger's average over its four seats, and the 95% confidence interval is computed from those.

## Consequences

- Two identical players score exactly $0 on every deal, which is a strong check for seat bias.
- In the trial, replaying the tiles narrowed the range by only about 4%. Measure this again when the
  players are closer in skill.
- "Can still score" counts points already certain: a set of dragons or of your winds, your own flowers, a
  full flower group, or animals. Greedy doesn't plan for flushes or sequence hands.
- Greedy never kongs, because a kong doesn't bring a hand closer to winning.
- Evaluation deals use seeds from 1,000,000 up. Never train on those.
