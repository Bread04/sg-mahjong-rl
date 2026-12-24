# 0022: Playing one hand: turns, claims and missed discards

**Date:** 2026-12-24
**Status:** accepted

## Context

`game.py` plays one hand from the deal to a win or a draw, using `wall.py`, `hand.py` and `scoring.py`.
The rules PDF is the authority (ADR 0019), but it leaves some cases open.

## Options

1. How players plug in:
   - **A.** The game stops at each decision and waits for `step(action)`.
   - **B.** The game calls each player's code, as v1 does.
2. Two players can win on the same discard:
   - **A.** The next in turn order wins, except that Thirteen Wonders goes first (PDF).
   - **B.** Both win. The PDF doesn't describe this.
3. After you discard or pass on a tile, you can't win or pong with the same tile from another player:
   - **A.** Until your next turn.
   - **B.** For one full trip round the table, even if a pong skips your turn.
4. Dangerous discards, where one player pays for everyone:
   - **A.** In a separate PR straight after.
   - **B.** In this one.

## Decision

1A, 2A, 3A, 4A.

## Why

- 1A suits RL training, and a test can replay exact moves.
- 3A: the PDF says "the very same go around" and admits this is disputed. A turn is easy to check.
- 4A keeps this PR reviewable. There are about nine cases, and they need the hand's history.

## Consequences

- Don't train on `game.py` until 4 is done: those hands pay the normal way for now, so the agent would
  not learn to avoid dangerous discards.
- A win beats a pong or kong, which beats a chow. Only the next player may chow.
- Everyone who can claim a discard is asked before it is settled, and nobody sees the others' answers.
- One hand only. Rotating the dealer and playing full sessions come later.
