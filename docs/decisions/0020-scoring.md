# 0020: Scoring and payments

**Date:** 2026-12-23
**Status:** accepted

## Context

`scoring.py` counts points (tai) and turns them into money. The rules PDF is the authority (ADR 0019).
Its main rules set the point values, a minimum of 1 point to win, a limit of 5, and a base of $1 that
doubles with each point. It leaves some rules to the table.

## Options

1. Winning on a discard:
   - **A.** The discarder pays double and the other two pay the normal amount (the PDF's main table).
   - **B.** The discarder pays for everyone.
2. Fully concealed hand (no discards taken, winning tile self-drawn):
   - **A.** No extra point.
   - **B.** 1 extra point. The PDF says not everybody plays this. v1 does.
3. Instant payments for bonus sets and kongs:
   - **A.** On. The PDF calls them commonly accepted.
   - **B.** Off.
4. What the code returns:
   - **A.** A receipt: every reason with its points.
   - **B.** Only the total.

## Decision

1A, 2B, 3A, 4A. 2B is the owner's choice, and the first optional rule turned on under ADR 0019.

## Readings of the PDF

- **Several ways to split a hand:** the split worth the most points is used.
- **Limit hands** are listed alone on the receipt, since nothing can add to the limit.
- **Four animals** pay $4 a player on top of the two pairs. The PDF's notes say $4, but one sentence says $2.
- **Thirteen Wonders:** all three losers pay double the limit payment, even on a discard.
- **Full flower group:** one flower per seat, all the same colour: 34, 36, 38, 40 or 35, 37, 39, 41.

## Left for `game.py`

- Paying for everyone after a dangerous or fresh discard: it depends on the history of the hand.
- Winning with all eight flowers, or by robbing the eighth: the hand itself doesn't matter.
