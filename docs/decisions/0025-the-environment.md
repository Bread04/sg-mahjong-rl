# 0025: The environment: what the AI sees, its actions and its reward

**Date:** 2026-12-24
**Status:** accepted

## Context

`game.py` plays a hand (ADR 0022). The AI needs numbers: an observation, numbered actions, a mask of the
legal ones, and a reward. v1's observation left out the discards and sets, so its agent played blind.

## Options

1. Numbering the actions:
   - **A.** 74: 34 discards, 34 kongs, 3 chows (the offered tile is the low, middle or high one), pong,
     win, pass.
   - **B.** 125: a separate number for every pong and chow tile.
2. The observation:
   - **A.** A grid: 34 columns, one per tile, and one row per fact.
   - **B.** One long list.
3. Discards:
   - **A.** How many of each tile each player threw.
   - **B.** Their order as well.
4. An episode:
   - **A.** One hand. The seed picks the wall, the dealer and the round wind.
   - **B.** A full session.
5. Testing in CI:
   - **A.** Add PettingZoo to the dev tools.
   - **B.** Leave it out, so its checker only runs on the owner's PC.

## Decision

1A, 2A, 3A, 4A, 5A.

## Why

- 1A: "pong" is one idea. With B the agent learns it 34 separate times.
- 2A: neighbouring tiles stay side by side, which helps a network spot sequences.
- 3A: smaller and easier to check. `game.discards` keeps the order, so Phase 4 can test adding it.
- 4A: money is easier to trace back to a decision. Phase 2 can link hands into sessions.
- 5A: a broken environment can't be merged.

## The grid (40 rows)

Seats are relative: me, next, opposite, previous. The same table looks the same from every seat.

| Rows | Fact |
|---|---|
| 1 | my hidden tiles |
| 3 | the tile on offer, in the row of whoever threw it |
| 1 | all ones if that tile is for a kong I could rob |
| 4 | discards, by player |
| 12 | tiles in chows, in pongs and kongs, and in concealed kongs, by player |
| 16 | own flowers, both flower groups and animals, by player (the count fills the row) |
| 2 | my seat wind and the round wind, marked in that wind's column |
| 1 | the share of playable tiles left (fills the row) |

## Details settled while building

- **Money paid during the deal is not a reward.** Flowers and animals can pay before anyone has moved.
  No decision earned that money, and PettingZoo's checker expects rewards to start at zero. For real
  money won or lost, use `game.money`.
- **Tiles you missed** (ADR 0022) are not shown. The mask blocks them.
- **Which of your tiles you just drew** is not shown.
