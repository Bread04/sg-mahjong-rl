# 0018: What wins, and how far away a hand is

**Date:** 2026-12-23
**Status:** accepted

## Context

`hand.py` says whether a hand wins, how far away it is (shanten) and which tiles would win. Running v1
on hard cases showed three bugs: it accepts sequences of winds or dragons (E S W), it misses that two
pairs can both be waiting (3 sets + EE + RR), and it never lets Thirteen Wonders win.

## Options

1. Winning hands:
   - **A.** Four sets and a pair, plus Thirteen Wonders.
   - **B.** Four sets and a pair only.
2. Sets already on the table:
   - **A.** Pass the hidden tiles and the number of exposed sets.
   - **B.** Mix all tiles together, as v1 does when checking wins.
3. Checking the answers:
   - **A.** A second, simple solver in the tests, plus a comparison with v1 where every disagreement
     must be a known v1 bug.
   - **B.** Comparison with v1 only.

## Decision

1A, 2A, 3A.

Shanten is the number of tiles missing from the nearest winning hand, minus one: -1 is a win, 0 is
ready. The nearest winning hand may use at most four copies of a tile. So 1b1b1b1b + three sets is
1 away, not ready: it would need a fifth 1b.

## Why

- 1A follows the rules page (ADR 0017). It doesn't list seven pairs, so that is not a win.
- 2A keeps exposed sets locked, and a kong still counts as one set.
- 3B would push us to copy v1's bugs.
- The four-copy limit gives a rule we can test: a hand is ready exactly when some tile makes it win.

## Limits

Only the hidden tiles are counted. If the other copies of a tile are on the table, the hand can look
ready for a tile nobody can draw. The game or the observation has to account for that.
