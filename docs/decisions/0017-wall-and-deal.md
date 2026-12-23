# 0017: The wall, the deal, and the last 15 tiles

**Date:** 2026-12-23
**Status:** accepted

## Context

`wall.py` starts the Phase 1 rules engine. The rules source is Wikipedia's *Singaporean Mahjong scoring
rules*, [version of 7 March 2020](https://en.wikipedia.org/w/index.php?title=Singaporean_Mahjong_scoring_rules&oldid=944407392).
It keeps the last 15 tiles out of normal play, takes replacements from the back, and counts them as
used-up playable tiles: replace the 18th-last tile and you get the 17th-last. It leaves some
cases to house rules. v1 shuffled with no seed of its own, so a wall could not be replayed.

## Options

1. The last playable tile is a bonus tile, or makes a kong:
   - **A.** Take a replacement from the last 15, as v1 does.
   - **B.** The hand is a draw. The rules say some playing circles do this for bonus tiles.
2. The deal:
   - **A.** Deal 14 to the dealer and 13 to the others, bonus tiles included, then replace from the
     back, dealer first.
   - **B.** Swap bonus tiles during the deal, from the front, as v1's `game.py` does.
3. The code:
   - **A.** A small `Wall` class: a fixed tile order plus front and back positions.
   - **B.** Loose functions, as in v1: the caller tracks the position and each back draw copies the wall.

## Decision

1A, 2A, 3A. A wall is built from a seed, or from an exact tile order for tests and the v1 comparison.

## Why

- 1A matches v1, so the 10,000-game differential test has no known disagreement here.
- 2A keeps the moment between dealing and replacing. Bonus sets held at that moment pay double.
- 3A gives every wall a seed that recreates it. Playing two agents on the same wall removes much of
  the luck from the comparison (Phase 2, duplicate play).

## Consequence

The deal differs from v1's on purpose, so the differential test must start both engines from the same
dealt hands and remaining wall, not only from the same wall.
