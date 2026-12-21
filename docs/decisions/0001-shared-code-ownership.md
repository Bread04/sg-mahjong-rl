# 0001: Shared code ownership with owner-written key lines

**Date:** 2026-12-21
**Status:** superseded by 0002 (git) and 0003 (who writes code)

## Context

The original agreement had the owner write all RL code (`exercises/`, `src/sgmj/rl/`) by hand.
The goal is to understand the project, not to type every line, and at about one session a
week, writing everything would make progress slow.

## Options

- **A. Claude writes everything; the owner explains it back before merge.** Fastest, but it's easy to nod along without real understanding.
- **B. Hybrid.** Claude writes scaffolding, loops, env and tooling; the owner writes the few key lines per exercise that carry the concept, plus the explain-back gate from A.
- **C. Claude writes everything; the owner reads.** Quickest, with no check on understanding.

## Decision

**B.** Lines that carry a concept are marked `# KEY LINE:` and left as `raise NotImplementedError`
behind a failing test. Before a PR merges, the owner explains the rest of the code in their own words.
The owner keeps typing every git command.

## Why

Writing the handful of lines that *are* the idea (the return recursion, the GAE line, the PPO clipped
loss) teaches most of what writing the whole file would, for a fraction of the time. The explain-back
gate covers the code the owner didn't write. Git stays manual because it's a stated learning goal.
