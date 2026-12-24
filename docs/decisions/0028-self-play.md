# 0028: Self-play with a league of older versions

**Date:** 2026-12-25
**Status:** accepted

## Context

The copied networks play about as well as greedy, and like greedy they never defend (ADR 0027). To get
better than the teacher they must learn from money won and lost. The method is PPO, as in Exercise 4.

## Options

1. The network:
   - **A.** Small only: about 4 times as many hands an hour (a rough estimate).
   - **B.** Deep only: more room to learn hard ideas.
   - **C.** Small to build and test ideas, deep for the final long run.
2. Who it practises against:
   - **A.** Only its newest self. It may overfit to its own style, or forget how to beat others.
   - **B.** A mix: its newest self, frozen older versions, and greedy.
3. Protecting what it copied, since a new coach's first advice is worthless:
   - **A.** Nothing.
   - **B.** Train the coach alone first, then add a pull towards the copied moves that fades away.
4. What the coach sees:
   - **A.** Only what the player sees.
   - **B.** All four hands, during training only.
5. What counts as a pass, against three greedy players:
   - **A.** The whole 95% range is above $0, over 2,000 deals, tested once.
   - **B.** The average is above $0.
6. Practice from recorded human games:
   - **A.** Not now.
   - **B.** Copy people instead of greedy.

## Decision

1C, 2B, 3B, 4B, 5A, 6A.

## Why

- 2B: practising against one opponent made the Connect Four agent worse against others. The starting mix is
  50% of hands against its newest self, 30% against older versions and 20% against greedy. It is a guess.
- 4B separates bad luck from bad play. The player never gets the hidden tiles, so nothing changes when it
  plays for real (v1 lesson 2 in the roadmap).
- 5A can't be passed by luck or by playing fewer hands.
- 6A: we found no public Singapore Mahjong records. If self-play doesn't teach defence, a hand-written
  defensive player can join the league.

## Details

- Money is the only reward (ADR 0021). Hints are tested later, along with switching 2B and 4B off.
- About 20 versions are saved over a run. Version 0 is the copied network.
- The final network also plays version 0 and some older versions, for information. This shows whether it
  only learned to beat greedy.
- Practice deals use seeds from 10,000,000,000 up. Seeds below 1,000,000 are for collecting and for checks
  while developing, and evaluation deals start at 1,000,000 (ADR 0026).
