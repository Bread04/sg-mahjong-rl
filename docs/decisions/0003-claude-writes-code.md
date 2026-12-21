# 0003: Claude writes all the code; the owner explains it back

**Date:** 2026-12-21
**Status:** accepted (supersedes the code-ownership part of 0001)

## Context

Under 0001 the owner wrote the key lines of each exercise. On Exercise 1 the owner was starting
from zero and asked Claude to write those lines too, with explanations.

## Options

- **Keep owner-written key lines.** Most hands-on learning, but blocks progress while the basics are new.
- **Claude writes everything; the owner explains it back before merge.** Faster; understanding is checked by explain-back instead of by writing.

## Decision

Claude writes all code, including the RL core, and explains it as it goes (concept, then each
important line, with a worked example). A PR merges only after the owner explains it back; if they
can't, Claude teaches the gap first.

## Why

The owner's goal is to understand the project, not to type it. Explain-back is now the only check
on understanding, so it must not be skipped.
