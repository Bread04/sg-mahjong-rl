# 0014: Test whether an attacking opponent teaches the agent to block

**Date:** 2026-12-23
**Status:** accepted

## Context

Exercise 5's agents beat a random opponent 97-98% of the time but block only 10-15% of immediate
threats, about chance. The owner confirmed it by playing one, and predicted that an opponent that
attacks aggressively would teach it to block.

## Options

- **A. Train against an attacker:** random, but it always takes a winning move when it has one.
- **B. Self-play.** Could become much stronger; harder to get right, and planned for Phase 4.
- **C. Leave it** as a lesson.

## Decision

A, as a one-change experiment: only the opponent differs from 0013. Same network, settings, budget
and seeds.

- **Main measure:** block rate: how often the agent blocks when the opponent threatens exactly one
  winning column and the agent can't win at once.
- **Safety check:** the low end of the 95% interval against the random opponent stays above 90%.
- Old and new agents are both tested against both opponents, 1,000 games each.
- The new agents join the visualiser's agent menu.

## Why

- Ignoring a threat now loses every time, so the -1 shows up often enough to learn from.
- It tests the owner's explanation directly. It covers immediate threats only, not planning ahead.

## Result 2026-12-23: small gain, not solved

Blocking against the attacker: 4-14% before, 18-25% after (3 seeds each). The safety check passed
(97.7-98.4% against random). Full table in the journal. The attacker finishes attacks but doesn't
build them, so threats stayed rare: about 7 per 100 games.
