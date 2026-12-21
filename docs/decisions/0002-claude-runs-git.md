# 0002: Claude runs git

**Date:** 2026-12-21
**Status:** accepted (supersedes the git part of 0001)

## Context

0001 kept every git command with the owner. In practice, the setup steps (branch, commit, PR,
merge) slowed sessions down and the commands got run in the wrong copy of the repo.

## Options

- **Owner types git.** Most git practice, but slower, and mistakes are easy to miss.
- **Claude runs git and explains each step in one line.** Faster; the owner learns git by reading what each step does and why.

## Decision

Claude runs git: branch, commit, push, PR, and merge once CI is green. Each step gets a one-line
explanation, so the phase's git skill (see CLAUDE.md) is still taught. The rule that every change
lands through a branch and a PR with green CI is unchanged.

## Why

The owner's priority is understanding RL. Git stays visible through the explanations, without
costing session time.
