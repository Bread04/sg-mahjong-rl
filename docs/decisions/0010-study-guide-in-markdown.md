# 0010: The study guide continues in Markdown

**Date:** 2026-12-22
**Status:** accepted (supersedes 0005's file format; the guide still grows with each exercise)

## Context

0005 grows the study guide as one HTML page, `docs/study-guide/index.html`, which covers
Exercises 1–3. The owner asked for the guide in Markdown, with a glossary of every RL term met so
far.

## Options

- **A. Markdown from Exercise 4 on.** A new `docs/study-guide/study-guide.md` with a glossary
  covering Exercises 1–4 and the Exercise 4 section. The HTML stays as it is for Exercises 1–3.
- **B. Move everything to Markdown,** rewriting Exercises 1–3 and deleting the HTML.
- **C. Keep both,** growing the HTML and the Markdown.

## Decision

A.

## Why

- Markdown reads on GitHub and in any editor, diffs cleanly in a PR, and costs less per exercise.
- B would lose the interactive charts and means a big rewrite for no new learning.
- C doubles the work, and the two copies would drift apart.
- The glossary covers Exercises 1–3 too, so definitions don't need the HTML page.
