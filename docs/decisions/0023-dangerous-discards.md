# 0023: Dangerous discards: when one player pays for everyone

**Date:** 2026-12-24
**Status:** accepted

## Context

The rules PDF makes one player pay the whole bill after some discards. It also makes a player pay who
*fed* a big hand earlier, even if the winner then draws the winning tile. The owner's table plays a
simpler rule, so this ADR differs from the PDF on purpose (an exception to ADR 0019).

## Options

1. A "fresh" tile is:
   - **A.** One never discarded. A pong counts as discarded, a chow doesn't (the PDF's main version).
   - **B.** One not in the discard pile, or not showing anywhere on the table.
2. The table points to a big hand, but the winning hand is smaller:
   - **A.** The discarder still pays for everyone (the PDF, read literally).
   - **B.** Only if the winning hand really is that big hand.
3. The winner draws the winning tile after being fed a dangerous one:
   - **A.** The feeder pays for everyone (PDF).
   - **B.** Everyone pays, as for any self-drawn win.

## Decision

1A, 2B, 3B. The owner's rule:

> If the winner draws the winning tile, everyone pays. If someone throws the winning tile and the
> winner's table clearly shows a big hand, the thrower pays for everything.

**The table clearly shows a big hand** when either is true:

- It already has 4 or more certain points: own flowers, a full flower group, animals, and dragon, seat
  wind or round wind sets. A limit hand already complete on the table counts too.
- It points to a big hand, and the win really is that hand:
  - 2 dragon sets, and the winning tile is the third dragon
  - 3 wind sets, and the winning tile is the fourth wind
  - 3 or 4 sets, with the whole hand in one suit, all honors, all green, or all 1s and 9s

**Fresh tiles near the end** (playable tiles left when the tile is thrown):

- Fewer than 5: if a fresh discard wins, the thrower pays for everyone.
- Fewer than 7: if a fresh discard is konged, the thrower pays the whole kong payment. If the
  replacement tile then wins, that is self-drawn, so everyone pays the win.

**Thirteen Wonders** is never affected: all three losers always pay double the limit.

**First draw:** winning on your first draw is an opening win even if someone else has claimed a set. The
PDF asks for no claimed sets only when winning on a discard. This corrects a reading in ADR 0022.

## Readings

- A concealed kong is announced and paid for, so it counts as showing on the table.
- A robbed kong is treated as a discard, as the PDF does.

## Consequence for the AI

Feeding a big hand costs the feeder no more than anyone else, so the agent will learn to fear throwing
the winning tile more than feeding. That matches how the owner's table plays.
