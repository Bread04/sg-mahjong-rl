# 0019: The rules PDF is the authority

**Date:** 2026-12-23
**Status:** accepted

## Context

v1 and the rules PDF disagree in several places: flower groups, seat winds, sequences of winds, and
Thirteen Wonders. Phase 1's exit criterion asked for agreement with v1 on 10,000 games, which would
mean copying v1's bugs. The PDF is the owner's copy of the Wikipedia page linked in ADR 0017.

## Decision

The owner's decision: follow the PDF completely. Where v1 and the PDF disagree, the PDF wins.

- The PDF's main rules apply as written.
- Rules it describes as optional ("some players", "a common rule", "agree before the game") are off
  unless the owner turns one on in its own ADR.
- The 10,000-game comparison with v1 stays, but it passes when every disagreement is explained by the PDF.

## Consequences

- `wall.py` and `hand.py` were checked against the PDF's text and need no change. The dead wall is 15
  tiles, and the last playable tile is the 16th from the end.
- `scoring.py`: a full flower group is one flower per seat and scores 2 with the seat's own flower.
- `game.py`: some wins don't come from the hand, so `is_winning` can't see them: all eight flowers, and
  robbing the eighth flower.
- Optional rules to ask the owner about when we get there include winning on three dragon triplets
  with any other tiles, the point for a fully concealed hand, and which tiles count as "fresh".
