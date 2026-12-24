# 0024: How we compare with v1

**Date:** 2026-12-24
**Status:** accepted

## Context

Phase 1 ends when 10,000 seeded games have been played on both engines and every disagreement is
explained by the rules PDF (ADR 0019). But v1's game loop is broken: after a pong or chow the player also
draws a tile, so the two games drift apart at once. As it stands, 5 of 4,935 hands ended the same.

## Options

1. Reaching 10,000 games:
   - **A.** Repair v1's bugs one at a time, in a copy that exists only in memory.
   - **B.** Stop each hand at the first difference. Very little would be tested after the first claim.
2. The script:
   - **A.** Keep it in the repo, as `scripts/compare_v1.py`.
   - **B.** Throw it away and write up the result.
3. What to compare:
   - **A.** Moves, hands, the winner and the points.
   - **B.** Money as well.

## Decision

1A, 2A, 3A.

## Why

- 1A tests whole hands. Each repair has a name and a reason, so it is easy to check.
- 2A lets anyone rerun it. CI can't, because it doesn't have v1.
- 3A: v1 uses a different payment table, so nearly every hand would differ. Money is tested against the
  PDF (ADR 0020) and the owner's table rules (ADR 0023) instead.

## How a difference is judged

A difference doesn't say who is wrong. The script has its own small win checker, used by neither engine,
and counts a difference as explained only if a named v1 mistake accounts for it exactly.

## Result (seeds 0 to 9,999)

- 9,743 hands ended the same: 8,283 with the same winner and points, 1,460 as draws.
- 257 ended differently, and a named v1 mistake or missing rule explains each one.
- **Unexplained: 0.**

To check that the script can notice mistakes, 14 bugs were planted in this engine, one at a time, in
memory. It noticed all 14. One of them, the missing point for robbing a kong, is so rare that it took
2,400 hands.

## Not covered

- Money, including dangerous discards (tested on their own, see above).
- Kong on kong, because v1 allows only one kong a turn. It has its own tests.
- Dealers other than seat 0, because v1's seat winds never rotate. Our tests cover the other seats.
- Mistakes shared by both sides: the repairs were written from the same reading of the PDF.
