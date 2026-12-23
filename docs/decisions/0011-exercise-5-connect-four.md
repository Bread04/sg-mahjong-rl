# 0011: Exercise 5 uses Connect Four

**Date:** 2026-12-23
**Status:** accepted

## Context

Exercise 5 is PPO with action masking on a PettingZoo game of our choice. Target: beat a random
opponent more than 90% of the time.

## Options

- **A. Connect Four** (`connect_four_v3`).
- **B. Tic-tac-toe.** Trains faster, but may be too simple to reveal bugs.
- **C. Texas Hold'em.** Hidden information like Mahjong, but luck makes a 90% win rate a poor target.

## Decision

A.

## Why

- The only illegal move is dropping into a full column, so the mask is easy to check by eye.
- Two players taking turns through PettingZoo's AEC interface, the one Phase 1's Mahjong env uses.
