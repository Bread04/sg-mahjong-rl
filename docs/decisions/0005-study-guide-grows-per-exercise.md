# 0005: A study guide that grows with each exercise

**Date:** 2026-12-21
**Status:** accepted

## Context

After Exercises 1 and 2, the owner asked for a visual explanation of everything done and discussed:
concepts, code, and results. The result was an interactive page with pictures, annotated code,
charts drawn from the real training logs, and self-check questions. The owner wants it to keep
growing as more exercises are done.

## Options

- **A. Only a claude.ai page,** updated after each exercise. Simplest, but it lives outside the repo: no history, no review, and it's lost if the page is lost.
- **B. A file in the repo (`docs/study-guide/index.html`), also shown as the claude.ai page.** Versioned with the code it explains, reviewed in the PR, and part of the public portfolio. A little more work per exercise.

## Decision

B. Each exercise adds its section to `docs/study-guide/index.html`, in the exercise's PR or one right
after it, and the claude.ai page is refreshed from the file. CLAUDE.md's session shape gains this as
step 6.

## Why

The guide is part of the learning record, like the journal, so it belongs next to the journal in
the repo, where each section stays matched to the code it explains.
