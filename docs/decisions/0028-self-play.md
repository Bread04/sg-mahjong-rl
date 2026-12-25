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

## First run

The small network, 400 rounds of 2,000 hands, one seed. These are development checks on 1,500 practice deals
against three greedy players. The official test (5A) is kept for the final network.

| Version | Money per hand (95% CI) | Wins | Throws the winning tile |
|---|---|---|---|
| 0, the copy of greedy | −$0.10 (−0.25 to 0.05) | 24.3% | 18.1% |
| 20, the last | $1.15 (0.86 to 1.44) | 23.3% | 18.2% |

On the same deals, version 20 earns $1.25 more (0.93 to 1.57). It wins about as often, so it earns more per win or
loses less per loss. It has not learned to throw fewer winning tiles.

Practice scores hid this at first, because in practice the network draws its moves by chance and experiments more and
more. The entropy went from 0.10 to 0.83 and was still rising, so the entropy bonus is the first setting to test.

## Speed

- Playing took most of the time, and two thirds of that was `shanten`, mostly called to ask "is this a win?".
  `is_winning` now has its own quick answer: 100 hands take 1.28 s instead of 2.44 s on one core. 25,000 whole hands
  came out identical.
- The graphics card would not help the small network's play: the network is only a small part of the time. For the
  deep network it is 64%, so its questions should be pooled into big batches on the card. That comes next.
