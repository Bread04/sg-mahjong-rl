# 0012: Exercise 5 gets a local web visualiser

**Date:** 2026-12-23
**Status:** accepted

## Context

The owner wants to see how the Exercise 5 agent works: the board, the chance of each move before and
after the mask, the critic's forecast, each move's advantage, and how these change over training.

## Options

- **A. Local web page served by a small Python standard-library server.**
- **B. Standalone web page,** with the rules and network rewritten in JavaScript.
- **C. Streamlit or Gradio.**

## Decision

A, built after Exercise 5 works, in its own PR. Training saves a copy of the agent at regular
intervals so the page can switch between them. Training curves stay in TensorBoard.

## Why

- The page shows the real game, mask and trained agent. B could disagree with the Python code, a
  relative of v1's train/inference mismatch (`docs/roadmap.md`, lesson 2).
- No new dependency; C adds a large one and gives less control over the board.
- The cost: it only works on this PC while the server runs. A shareable demo is Phase 5's job.
- It is for understanding. It doesn't prove the 90% target; that needs many games on 3 seeds.
