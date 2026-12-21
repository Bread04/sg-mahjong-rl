# Lab journal

One entry per experiment or learning session. This becomes your blog post and your interview stories.

Template:

```
## YYYY-MM-DD: short title
**Question / hypothesis:**
**What I did:** (commit hash, config, seeds)
**Result:** (numbers + link to TensorBoard run / plot)
**What I learned:**
**Next:**
```

---

## 2026-11-13: Project restart
**Question:** Why restart instead of patching v1?
**What I did:** New repo with `src/` layout, uv, ruff, mypy, pytest + hypothesis, CI. v1 kept as a reference engine for differential testing.
**What I learned:** See "Lessons carried over from v1" in `roadmap.md`.
**Next:** Exercise 1 (`exercises/rl_basics/returns.py`).

## 2026-12-21: Exercise 1, returns and advantages
**Question / hypothesis:** How does an agent turn "I won 8 at the end of the hand" into a score for every move that led there, and how does it avoid praising bad moves that happened to be in a winning hand?
**What I did:** Implemented `discounted_returns`, `gae` and `normalize` in `exercises/rl_basics/returns.py` (2063faa, merged in PR #4). Claude wrote the code and I worked through it by hand and with an interactive explainer. Also changed the working agreement: Claude writes the code and runs git, and I explain it back before merge (ADRs 0001–0003). Moved work to `C:\Users\Admin\dev\sg-mahjong-rl`, the copy outside OneDrive.
**Result:** `uv run pytest tests/exercises`: 6 passed, 0 skipped. CI green.
**What I learned:**
- The return G_t = r_t + γ·G_{t+1} is computed backwards: the last step is just its reward. Rewards [0, 0, 10] with γ = 0.5 give [2.5, 5, 10].
- γ decides how far ahead the agent cares. Moves close to a reward get the most credit. Mahjong hands take 20+ turns, so it needs γ ≈ 0.99; at γ = 0.5 the first discard gets almost nothing from the win.
- `done` is the final whistle. Without (1 − done), the next hand leaks back: a −8 deal-in followed by a +8 win scores 0, and the agent learns that dealing in is fine. It is a silent bug.
- The return alone praises every move in a winning hand, including bad discards (credit assignment).
- The value V is a guess of how the hand will end. δ = r + γ·V(next) − V(now) is the surprise from one move: if the friend expected 6 and the win paid 8, only 2 was a surprise.
- The advantage A_t = δ_t + γλ·A_{t+1} adds later surprises in, shrunk by λ. λ = 0 trusts the guess fully; λ = 1 is return − V and lets luck back in; λ ≈ 0.95 is the usual balance.
- What confused me at first: I thought discounting made the *last* discards worth less. It is the other way round: the further a move is from the reward, the less credit it gets.
**Next:** Exercise 2, REINFORCE on CartPole-v1 (mean return ≥ 475). Open question to answer first: return vs advantage, in my own words.
