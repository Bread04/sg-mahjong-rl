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

## 2026-12-21: Exercise 2, REINFORCE with a baseline
**Question / hypothesis:** Can a program learn to balance CartPole from nothing but "+1 per step", with no rules given? And does the value baseline actually matter? (My prediction was that the baseline runs would be the unreliable ones. Wrong.)
**What I did:** `exercises/rl_basics/reinforce.py` on branch `exercise-2-reinforce` (78ae006, 6e10d35, 2677579). Separate policy and value nets, advantages normalised per episode (ADR 0004). Three modes, 3 seeds each (0, 1, 2), γ = 0.99, max 3000 games:
- `baseline`: learns from (return − value), normalised.
- `scale`: learns from return ÷ its spread. No baseline, same step size: the fair test.
- `raw`: learns from the return as it is. Textbook REINFORCE.

**Result:** (`runs/reinforce/`, chart `mean_return_100`)

| mode | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| baseline | solved at game 272 | solved at 378 | solved at 426 |
| scale | stuck at ~9 steps | ~9 | ~9 |
| raw | ~14 (climbed to 460, then collapsed) | ~9 | ~9 |

"Solved" = last 100 games average ≥ 475. A random agent averages about 22, so the stuck runs ended worse than random.

**What I learned:**

*The setup*
- RL is a loop: the game shows a **state** → the agent picks an **action** → the game gives a **reward** and a new state. One full game is an **episode**.
- CartPole: a pole on a hinge on a cart. State = 4 numbers (cart position, cart speed, pole tilt, how fast the pole is falling). Actions = push left / push right. +1 per step; the game ends when the tilt passes ~12° or after 500 steps.
- We're not solving CartPole for its own sake. A hand-written rule ("pole leans right → push right") would do. We're testing that our *learning recipe* works where we know what success looks like, because RL bugs are silent: in Mahjong a bug just looks like slow learning.

*The network*
- A **knob** (weight) is just a number the network multiplies its inputs by. Different knob values = different behaviour from the same inputs. Our policy net has 4,610 knobs; training nudges every one a tiny bit after each game.
- The **policy** gives *odds* (e.g. left 20%, right 80%) and then rolls the dice. Rolling, not always taking the favourite, is **exploration**: without it the agent can never find out the other move is better.

*How it learns (REINFORCE)*
- Make the actions you took more likely, in proportion to how well things went afterwards: `loss = -(log_prob × signal).mean()`.
- **Return** = all the reward still to come after a move. In CartPole every return is positive.
- **Value** = a second net that guesses "how long does it usually last from here?"
- **Advantage** = return − value = "better or worse than usual?" + → do it more. − → do it less. That − is the only way the agent can hear "that move was bad". The game's reward never changes; the penalty is just making the move less likely.

*Why the baseline matters (the main result)*
- Without it, every move gets "do more". The move that happens to be picked more often gets praised more often → it gets likelier → it gets picked more... a **snowball** until the policy always pushes one way. The pole falls in ~9 steps every game, and because the dice never roll the other way again, it can never recover. More games don't help: game 3000 looks like game 500.
- `scale` collapsed exactly like `raw`, so the step size wasn't the problem. **The baseline is what makes it work.**
- `raw` seed 0 nearly solved (460) and then crashed: big uncontrolled steps can knock a good agent into the trap.
- Fair-test lesson: my first no-baseline mode changed two things (baseline *and* scaling). Change one thing at a time. Also, normalising the returns subtracts their mean, which is a baseline in disguise, so the fair test divides only.

*torch, the three-line learning step*
- `zero_grad()` wipes the old pushes, `backward()` works out a push for every knob, `step()` turns the knobs.
- Without `zero_grad()` the pushes pile up: game 5 gets pushed by games 1–5 again. Like re-adding every earlier pinch of salt each time you taste the soup. (Adding pushes up *on purpose* for a few batches is "gradient accumulation", but you still wipe after the step.)
- `.detach()`: use the value's guess in the advantage, but don't let the policy loss change the value net. Only the value loss trains the value net.

*Reading TensorBoard*
- `episode_return`: the score of every game, very jumpy because of the dice. Use smoothing.
- `mean_return_100`: the average of the last 100 games. The "is it improving?" chart; 475 = solved. Lines stop early when a run solves; stuck runs go on to 3000.
- `value_loss`: how wrong the value's guesses are. It rises at first because games get longer and returns bigger, not because it's getting worse. (Now logged only in baseline mode; the older scale/raw logs still have a meaningless one.)

*Why this matters for Mahjong*
- Same recipe, different game. Mahjong reward mostly comes at the end of a hand, and luck is huge. The baseline ("a hand like this usually scores −2; we got +8") is what separates skill from a lucky deal. Without it, a bad discard in a lucky win gets praised.

*Journal questions*
- **Why doesn't subtracting a baseline bias the gradient?** The baseline depends only on the situation, not on which action was taken. It shifts every action's signal by the same amount, and over the policy's odds those shifts cancel out on average. So it doesn't change *which way* learning goes on average; it only removes noise.
- **Why `.detach()` the value in the advantage?** So the policy's update can't change the value net. Otherwise the policy loss would also nudge the value's guesses, toward whatever makes the advantage convenient instead of toward the true return.

**Next:** Exercise 3, DQN on CartPole-v1 (mean return ≥ 475): learn "how good is each action here" instead of learning the policy directly.

## 2026-12-22: Exercise 3, DQN
**Question / hypothesis:** Can a program learn a *price* for each action (a Q-value) instead of habits, and balance CartPole (mean of last 100 games ≥ 475) on 3 seeds? Which part matters more: the replay buffer (notebook) or the target network (frozen copy)? My prediction: removing either would make learning unstable.
**What I did:** `exercises/rl_basics/dqn.py` on branch `exercise-3-dqn` (PR #9). Tests first for the TD target (including game over), the Double DQN target, the epsilon schedule and the ring buffer. Design choices in ADR 0006; the published configuration, tried and rejected, in ADR 0007. Final settings: round 3. Modes `full`, `no-target`, `no-replay`, `double`. One change per round, seeds 0, 1 and 2:

| Round | Setting | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| 1 | LR 1e-3, 100k steps | 180 | 308 | 117 (peaked 317) |
| 2 | LR 2.5e-4, 100k | 91 | 370 | 256 |
| 3 | LR 2.5e-4, 300k | 413 | solved (167,544) | solved (135,629) |
| 4 | + Double DQN | solved (183,642) | 127 (peaked 461) | 251 (peaked 469) |
| 5 | Round 3 + 300k buffer | 328 | solved (128,922) | 337 (peaked 473) |
| 6 | Published config (ADR 0007) | 93 (peaked 265) | 110 (peaked 378) | 93 (peaked 215) |

Fair ablation on the round-3 settings (LR 2.5e-4, 300k), mean of the last 100 games and the highest mean Q:

| Mode | seed 0 | seed 1 | seed 2 | highest mean Q |
|---|---|---|---|---|
| full (round 3) | 413 | solved | solved | 102.9 |
| no-replay (latest 64 steps only) | solved | solved | solved | 104.6 |
| no-target | 130 (peaked 277) | 368 (peaked 443) | 303 (peaked 343) | **151.9** |
**Result:** Target **not met**: the best settings (round 3: LR 2.5e-4, 300k steps, 50k buffer) solved 2 of 3 seeds. The published configuration did worst (0 of 3; mean Q 109–112). Runs are in `runs/dqn_*/`; see the charts `mean_return_100` and `mean_q`.

**Summary of what this exercise showed (Claude's summary for me to edit; explain-back waived for this PR):**
- A Q-value is a price: "if I take this action here and play my best afterwards, how much do I collect?" DQN takes the action with the highest price.
- The answer key is r + 0.99 × (best next price) × (1 − done). After a real fall there is no future, so the key is just r. A 500-step cut-off isn't a fall, so it is stored as not done.
- Without the target network, prices reached 114–121, above the 100 any CartPole state can be worth (1 + 0.99 + 0.99² + … = 100). The answer key moved with every lesson and fed on itself.
- Taking the max of noisy guesses is over-optimistic. Plain DQN seed 0 ended at a mean Q of 102.9. Double DQN (live net picks, target net prices) kept prices at or below about 100, but solved only 1 of 3: over-estimation wasn't the main problem.
- The real problem was collapse: runs got close to 475 and then fell (469 → 251, 473 → 337). A bigger buffer didn't stop it, so "it forgets the falls" was not the main cause either.
- The ablation surprised me. Removing the target network broke learning (0 of 3, prices up to 152). But removing the replay buffer *helped* on CartPole: 3 of 3, versus 2 of 3 for full. Across the rounds, fresher data did better: 300k buffer 1 of 3, 50k buffer 2 of 3, last 64 steps 3 of 3. One possible reason: old moves come from a worse, earlier player, and learning from them misleads. That's a hypothesis from 3 seeds per setting, not a proven result. My prediction was right about the target network and wrong about the replay buffer.
- Which seeds succeed is close to a coin toss. 3 seeds can't separate 2/3 from 1/3; that needs more seeds and confidence intervals.
- Tuning on the same seeds risks fitting them, so a fix should be confirmed on fresh seeds.

*Journal questions (Claude's draft answers for me to edit)*
- **Why does DQN need a target network when REINFORCE didn't?** REINFORCE learns from real returns, which don't depend on its own guesses. DQN's answer key contains its own guess of the next price, so without a frozen copy every update moves the target too.
- **What is the deadly triad, and which parts does this setup have?** Bootstrapping (learning from your own guesses), off-policy learning (learning from old moves in the buffer), and function approximation (a neural net that generalises). Together they can diverge. This setup has all three; the target network and Huber loss are there to keep it stable.
- **Why will DQN be the wrong choice for Mahjong?** There are four players who keep changing how they play, so last week's prices go stale (non-stationary). You can't see the other players' tiles, so the same visible situation can be worth very different amounts. And luck is huge, so prices learned from single noisy hands are unreliable. Policy-gradient methods like PPO cope better with all three.

**Next:** Exercise 4, PPO on LunarLander-v3 (mean return ≥ 200). Before Phase 0 is declared done, decide explicitly what to do about Exercise 3's unmet 3-seed target.

## 2026-12-22: Exercise 4, PPO
**Question / hypothesis:** Can PPO land LunarLander (mean of the last 100 landings ≥ 200) on 3 seeds? And what does the clip do? My prediction: without the clip, learning jumps around and collapses.
**What I did:** `exercises/rl_basics/ppo.py` on branch `exercise-4-ppo`. Tests first for the clipped loss (including "the clip stops the push" and "the clip never hides bad news"), the action mask, explained variance and one full update. Exercise 3's unmet target was accepted in ADR 0008; the PPO design is ADR 0009. Settings are RL Zoo's tuned LunarLander block: 16 envs × 1024 steps, piles of 64, 4 passes, γ 0.999, λ 0.98. Modes `full` and `no-clip`, seeds 0, 1 and 2.

| Mode | Budget | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| full | 1M | solved (966,656) | 157, still climbing | solved (950,272) |
| no-clip | 1M | solved (442,368) | 117 (peaked 125) | solved (376,832) |
| full | 2M | solved (966,656) | solved (1,048,576) | solved (950,272) |

| Mode | highest KL per study session | clip fraction |
|---|---|---|
| full | 0.008 | ~4% |
| no-clip | up to 2.0 | ~45% |

**Result:** Target **met**: `full` with a 2M budget solved 3 of 3. Seeds 0 and 2 solved at exactly the same step in both runs: same seed, same result. Runs are in `runs/ppo/` (2M) and `runs/ppo_1m/` (1M, both modes).

**Summary of what this exercise showed (Claude's summary for me to edit):**
- PPO has a player (picks moves) and a coach (forecasts "points from here"). Both are knob machines that start random and learn; nobody writes rules for them.
- The advantage is "better or worse than the coach expected". A bad coach makes it noisy, not wrong, because the coach judges the position, not the move.
- The clip caps how far any move's chance can move in one study session (±20%), and it's pessimistic: it caps good news but never hides bad news.
- Removing the clip was **twice as fast** when it worked (377k–442k against 950k–967k), but seed 1 went wild: KL up to 2.0, scores down to −703 (worse than random, about −200), and a later collapse from 125 to −36. With the clip, every curve climbed and none went backwards.
- Like the replay buffer in Exercise 3, a safety feature cost speed on an easy game. In Mahjong, where luck is bigger, I expect stability to matter more. That's a guess from 3 seeds, not a result.
- `full` sat at the timid edge of the dashboard (KL ≤ 0.008, clip fraction ~4%), which fits how slowly it learned. Bigger steps with the clip kept on might be the best of both.
- My GPU was slower than the CPU here (study step 4.8s against 2.9s): tiny brains and small piles mean the trips to the GPU cost more than the work. It will matter for Mahjong's bigger brains.

*Journal questions (Claude's draft answers for me to edit)*
- **What does clip_fraction tell you? What value is healthy?** The share of moves whose chance has already moved more than 20% this session, so the clip has stopped pushing them. Roughly 5–20% is the usual healthy range; near 0 means timid steps, above 30% means the policy is moving too fast.
- **What does explained_variance near 0 mean about your critic?** The coach's forecasts are no better than always guessing the average score, so the advantages are mostly noise. Every run started there and reached 0.8–0.9 by about 260k steps and 0.9–1.0 later.
- **Why must the mask also be applied when recomputing logprobs during the update?** The ratio compares "chance now" with "chance when I played it". If the move was chosen from legal tiles only, the recomputed chance must be out of the same legal tiles. Otherwise the ratio measures the mask's absence, not a real change in style.

**Next:** Exercise 5: PPO with action masking on a PettingZoo game, beating a random opponent > 90%. Also: add Exercise 4 to the study guide, and maybe a one-change experiment with bigger steps (e.g. a higher learning rate) with the clip on.

## 2026-12-23: Exercise 5, PPO with action masking on Connect Four
**Question / hypothesis:** Can Exercise 4's PPO beat a random opponent more than 90% of the time at a two-player game with illegal moves? And what does the mask buy?
**What I did:** `exercises/rl_basics/connect_four.py` on branch `exercise-5-connect-four`. Tests first, including "the opponent wins on its reply, so the agent's last move gets −1". Setup in ADR 0013: random opponent, 50/50 who starts, γ 0.99, 500k agent moves, modes `mask` and `no-mask` (an illegal move loses), seeds 0, 1 and 2. Test: 1,000 new games per seed, draws don't count as wins.

| Mode | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| mask | 97.4% (96.2–98.2) | 97.1% (95.9–98.0) | 98.5% (97.5–99.1) |
| no-mask | 97.7% (96.6–98.5) | 97.5% (96.3–98.3) | 97.2% (96.0–98.1) |

Win rate with its 95% interval. Two random players: whoever starts wins about 55% of games.

**Result:** Target **met** on 3 of 3 seeds. Runs are in `runs/connect_four/`.

**My explanation:** the agent didn't learn to block because it hasn't really lost much. An opponent that attacks aggressively would cause it to block.

**Summary of what this exercise showed (Claude's summary for me to edit):**
- One step for the agent is its own move plus the opponent's reply. If the reply wins, the −1 belongs to the agent's last move, its last chance to block. Recording 0 instead would make a loss look like a draw, and it would keep ignoring three in a row.
- The mask made no clear difference to the final score: the intervals overlap. Without it, each run played 957–1,031 illegal moves in 500k and mostly learned to avoid them. Columns rarely fill up in games this short.
- **Beating a random opponent is not playing well.** In 1,000 of its own games per seed, the masked agent finished its own win about 92% of the time, but blocked the opponent's only 10–15% of the time, no better than picking at random. It stacks the middle columns and wins in about 5 moves.
- An agent only learns what its opponent punishes. That is the case for self-play in Phase 4: as the agent attacks better, its copy has to learn to block.
- The coach's explained variance stayed low (about 0 to 0.2, against 0.8–0.9 in Exercise 4). A likely reason: almost every game is a win, so there is little left to explain.

*Journal questions (Claude's draft answers for me to edit)*
- **What did the mask buy?** Safety, not score, on this game: zero illegal moves from the first game on. I expect it to matter more in Mahjong, where most tiles aren't in your hand. Not tested yet.
- **Does it block three in a row? Why might it not?** Mostly not. A random opponent usually misses its own winning move, so ignoring the threat rarely costs a game.

**Next:** the visualiser (ADR 0012). Before Phase 1: compare our PPO with CleanRL's and note every difference here.

## 2026-12-23: Does an attacking opponent teach it to block?
**Question / hypothesis:** I played the Exercise 5 agent and it didn't defend itself at all. My prediction: an opponent that attacks aggressively will cause it to block.
**What I did:** ADR 0014, branch `exercise-5-attacker`. One change from Exercise 5: the practice opponent plays randomly but always takes a winning move. Same network, settings, budget and seeds. All six agents then played 1,000 games against each opponent (seeds 0 / 1 / 2).

| Practised against | Tested against | Win rate | Blocks |
|---|---|---|---|
| random | random | 97.4 / 97.1 / 98.5% | 10 / 13 / 14% |
| random | attacker | 90.1 / 91.1 / 92.1% | 14 / 4 / 12% |
| attacker | random | 98.4 / 97.7 / 97.9% | 11 / 19 / 26% |
| attacker | attacker | 92.4 / 92.5 / 92.3% | 20 / 18 / 25% |

"Blocks" = how often it stops a single immediate threat when it can't win itself. Each rate comes from only 60-118 threats, so single-seed numbers are rough (for example 20% means about 13-31%).

**Result:** a small gain at most. Added over the three seeds, blocking against the attacker went from 22 of 217 (10%) to 43 of 202 (21%). It still ignores about 4 threats in 5.

**Summary of what this showed (Claude's summary for me to edit):**
- Punishing a mistake isn't enough if the mistake is rare. This attacker *finishes* attacks but doesn't *build* them: its other moves are random, so it threatens only about 7 times per 100 games.
- Racing to win in about 5 moves still wins over 90% of games, so the agent had little reason to change style.
- It also became sure of itself early (entropy fell from about 0.6 to 0.2 by 150k moves), so it seldom tried blocking. That this held it back is a guess, not tested.
- So this wasn't a full test of my prediction: the opponent wasn't really aggressive.

**Next:** decide whether to try an opponent that builds attacks, or leave defence to self-play in Phase 4.

## 2026-12-23: An opponent that builds attacks
**Question / hypothesis:** Same prediction as before, tested fairly this time: an opponent that attacks aggressively will cause the agent to block. Bar set before training: it blocks more than half of the builder's threats on 3 of 3 seeds, and still wins > 90% against random.
**What I did:** ADR 0015, branch `exercise-5-builder`. The builder extends its longest open line, takes its wins and never blocks. It makes about 49 threats per 100 games against an Exercise 5 agent; 0014's attacker made about 7. Everything else is unchanged. 1,000 games per cell (seeds 0 / 1 / 2).

Win rate:

| Practised against | vs random | vs attacker | vs builder |
|---|---|---|---|
| random | 97 / 97 / 99% | 90 / 91 / 92% | 51 / 48 / 49% |
| attacker | 98 / 98 / 98% | 92 / 93 / 92% | 50 / 53 / 53% |
| builder | **81 / 85 / 83%** | 73 / 69 / 73% | **95 / 89 / 92%** |

Blocks a single immediate threat (when it can't win itself):

| Practised against | vs random | vs attacker | vs builder |
|---|---|---|---|
| random | 10 / 13 / 14% | 14 / 4 / 12% | 0 / 0 / 1% |
| attacker | 11 / 19 / 26% | 20 / 18 / 25% | 14 / 38 / 31% |
| builder | 22 / 22 / 20% | 40 / 19 / 29% | **92 / 62 / 70%** |

**Result:** the blocking bar is **met**: over the three seeds, 3 of 1,479 threats blocked before, 653 of 849 after. The safety check **failed**: 81-85% against random, below 90%.

**Summary of what this showed (Claude's summary for me to edit):**
- My prediction was right: an aggressive opponent teaches blocking, once threats are common enough.
- But it learned *this opponent*, not *defence*. The same agents block only about 1 in 5 of a random player's threats, and got worse at beating one. A likely reason: the builder keeps reaching similar positions, and random play reaches ones the agent rarely practised.
- This is overfitting to an opponent. For Mahjong it is the case for practising against a varied group (the "league" in Phase 4), not one style.
- A score only means something together with who it was scored against.

**My explain-back:** it got worse against a random player because it overfits too much. And if we forgot the mask in a real Mahjong game, the agent would discard tiles it doesn't have, because it never got punished for it.

*Claude's note on the other explain-back question (why does it still want a full column after 500,000 moves?):* not the opponent, the mask. In a position we found, all three original agents put about 99% on a full column before the mask. The mask always stopped that move, so it was never played, never got a −1, and there was nothing to learn from. Blocking wasn't learned because the mistake was rarely *punished*; the full column, because the mistake was never *made*.

**Next:** merge the Exercise 5 work, then compare our PPO with CleanRL's.

## 2026-12-23: Our PPO against CleanRL's, and what value clipping does
**Question / hypothesis:** What does CleanRL's `ppo.py` do differently from ours, and does the oddest difference matter? My prediction: clipping the coach at 0.2 points makes it learn slower.
**What I did:** Compared the two files by reading them (CleanRL's was not run). Then ADR 0016, branch `ppo-vs-cleanrl`: a `value-clip` mode that changes only the coach's loss from `full`. Seeds 0, 1 and 2, 2M-step budget.

The same in both: GAE maths, clipped policy loss, advantages normalised per pile, network shape and starting weights, clip 0.2, entropy 0.01, gradient-norm clip 0.5, 4 passes.

| Different | Ours | CleanRL | Why it matters |
|---|---|---|---|
| Game cut off by the time limit | adds the coach's guess for the rest | treats it as a real ending | theirs teaches that running out of time is worth 0 from there |
| Learning rate | constant 3e-4 | 2.5e-4, shrinking to 0 | smaller steps late in training |
| Coach's loss | squared error | also clipped at 0.2 | tested below |
| Coach's loss weight | 0.5 | effectively 0.25 (an extra 1/2) | how hard the coach's error pulls |
| Adam epsilon | 1e-8 | 1e-5 | damps steps when gradients are tiny |
| Tables × moves, pile size | 16 × 1024, 64 | 4 × 128, 128 | ours sees whole landings |
| γ / λ | 0.999 / 0.98 | 0.99 / 0.95 | ours looks further ahead |
| When it stops | once solved | fixed number of steps | ours can stop on a lucky streak |
| Action mask | yes | no | Mahjong needs it |

| Mode | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| full | solved (966,656) | solved (1,048,576) | solved (950,272) |
| value-clip | not solved, 107 at 2M (peak 115) | not solved, 105 (peak 109) | not solved, 97 (peak 117) |

**Result:** the prediction **held** on 3 of 3 seeds. No value-clip run solved it with about twice the steps `full` needed. Runs are in `runs/ppo/`.

**Summary of what this showed (Claude's summary for me to edit):**
- The coach did learn slowly. Its explained variance first reached 0.8 at about 740k-790k steps, against 210k-260k in `full`.
- It was more than slow: all three runs reached about 90-113 by 524k steps and then stayed near 100. The coach's explained variance later reached 0.98 and the score still didn't move. Why it stayed stuck is not tested. One guess: the player settled into a safe habit while the coach was still poor.
- 0.2 means something different for a ratio and for points. A default is only safe on the reward scale it was chosen for.
- This says nothing about value clipping on small rewards, or in CleanRL's full setup.

**My explanation:** (asked: what goes wrong if Mahjong pays 1 to 100 points and the coach is limited to 0.2, and how would we fix it?) We should increase the limit for the points so that it's able to learn faster.

*Claude's note:* right. The other fix is to shrink the scores instead (divide by 100), which leaves the limit alone. Or have no limit on the coach, which is what we do now.

**Next:** merge this, which finishes Phase 0.

## 2026-12-23: Phase 0 finished, what I learned about RL
**Result:** targets met on 3 of 3 seeds for PPO and Connect Four. Exercise 3 (DQN) stays at 2 of 3, accepted in ADR 0008. PPO compared with CleanRL's.

**Summary of the RL lessons (Claude's summary for me to edit):**
- **Credit (Ex 1):** a win comes at the end, so credit is passed backwards to the moves that led there, and never across into another hand.
- **Expectations (Ex 2):** judge a move by whether it did better than expected, not by the raw score. Without that, the agent got stuck.
- **Stability (Ex 3):** an agent that learns from its own guesses can spiral, so something has to be held still.
- **Small steps (Ex 4):** PPO's clip stops one lucky batch from rewriting the player's style.
- **The coach matters (Ex 4 again):** slowing only the coach left the player stuck near 100 out of 200.
- **Opponents (Ex 5):** the agent only learns what its opponents punish, and it can overfit to one opponent.
- **Experiments:** predict first, change one thing, use several seeds. A setting copied from elsewhere only makes sense in its own units.

**Next:** Phase 1, starting with `wall.py`: the seeded, shuffled wall and bonus-tile replacement.

## 2026-12-23: Phase 1 starts, the wall
**Question / hypothesis:** How do we build a wall that can be replayed exactly, so two agents can be compared on the same luck?
**What I did:** Approved the wall and deal rules (ADR 0017), branch `phase-1-wall`, PR #18: `Wall`, `deal` and `replace_bonus`, tests first. Claude wrote the code.
**Result:** 78 tests pass. Front and back draws matched v1's `wall.py` on 10,000 walls (one-off script, not committed).

**My explain-back:**
- Two players on different walls: "we can't tell if it's luck or skill".
- A flower's replacement is the cat: "replace the cat too".
- 17 left, then a flower and its replacement: "15 left so next player can't draw".
- Who gets paid double: "ali gets double because he had the pair before replacing".

**What we found in v1 (Claude's summary for me to edit):** its own scoring, shanten and payout checks pass, but they miss two bugs we confirmed by running it.
- It takes triplets out first, so a sequence hand of 1b 2b 3b + three more sequences + a 1b pair scores 0 instead of 4.
- Seat winds never rotate: player 0 is always East, even when someone else deals.

So "agrees with v1 on 10,000 games" can't mean copying v1's bugs. How to handle known differences is still to be decided.

**Next:** `hand.py`: detect a winning hand and count how far a hand is from winning (shanten), compared with v1.

## 2026-12-23: Tiles, written up late, and a third v1 finding
**Question / hypothesis:** How should a computer store a Mahjong tile and a hand?
**What I did:** `tiles.py` has been in the repo since the first commit (2f53dbe, 2026-11-13) but never had an entry. Wrote it up and compared it with v1. The printable guide now covers `tiles.py` and `wall.py`.
**Result:** all 46 tile numbers mean the same tile in v1 and here.

**Summary (Claude's summary for me to edit):**
- Every tile is a number from 0 to 45. Suit and rank come from dividing by 9.
- A hand is 34 counters, because the order of the tiles doesn't matter. Bonus tiles are kept beside it.
- v1's flower groups are {34, 35, 38, 39} and {36, 37, 40, 41}. The rules page says a full group has one flower matching each seat, so it should be one per seat. With 34, 36, 38, 40, v1 gives 1 instead of 2. To settle in `scoring.py`.

**My explain-back:** skipped, my choice.

**Next:** `hand.py`.

## 2026-12-23: Reading a hand
**Question / hypothesis:** How does the computer know a hand has won, or how far away it is?
**What I did:** Approved ADR 0018, branch `phase-1-hand`: `is_winning`, `shanten` and `waits`, tests first. Claude wrote the code.
**Result:** 22 new tests pass, including a second, simple solver. A one-off script (not committed) compared 102,151 deliberately tricky hands with v1: 60,395 same shanten, 41,612 explained by v1's bugs, 144 by our four-copy rule, 0 unexplained. Speed: about 1,000 turns a second when trying every discard, on one thread.

**What we found in v1 (Claude's summary for me to edit):**
- It accepts E S W, or three different dragons, as a set.
- With 3 sets and two pairs it says 1 away and waits for nothing. The hand is ready.
- Thirteen Wonders scores 8 but never counts as a win.

**My explain-back:**
- 3 sets, E E and R R: ready, "E and R" win.
- 5b 5b 5b on the table, 3b 4b in hand: "there's already 3 5s but there's one more 5". The three on the table are locked, but the fourth 5b could still complete 3b 4b 5b.
- Why not change our code to match v1? I didn't understand at first. After the homework example, I decided to follow the rules PDF completely (ADR 0019).

**Next:** `scoring.py`, following the PDF.

## 2026-12-23: Scoring and reward design
**Question / hypothesis:** How does a winning hand turn into points and money, and why does the AI need this to be right?
**What I did:** Chose the scoring rules (ADR 0020): the PDF's main payment table, instant payments on, a receipt, and 1 extra point for a fully concealed hand. Branch `phase-1-scoring`, tests first. Claude wrote the code.
**Result:** 72 new tests pass. A one-off script (not committed) scored 17,882 random winning hands with both engines: 16,734 the same, 1,148 explained by v1's mistakes or a PDF rule, 0 unexplained. Payments were checked against the PDF's table, not v1.

**What we found in v1 (Claude's summary for me to edit):**
- Taking triplets out first caused most differences (855 on its own).
- Flower groups caused 266. With both of your own flowers plus a full group it also stops at 2 points where the PDF gives 3.
- It gives sequence-hand points even when all four sequences are on the table.

**What I learned about reward design (Claude's summary for me to edit):** the AI does whatever raises its score. "Win = 1" would teach rushing cheap hands. Money teaches speed, value and defence together.

**My explain-back:** skipped, my choice.

**Next:** `game.py`: turns, chow, pong, kong and winning.

## 2026-12-24: The referee, `game.py`
**Question / hypothesis:** How does the computer run a whole hand, and tell the AI what it may do?
**What I did:** Chose money as the only reward for now, with shaping as a Phase 4 test (ADR 0021), and how a hand is played (ADR 0022). Branch `phase-1-game`, tests first. Claude wrote the code.
**Result:** 38 new tests pass. To check the tests, Claude broke 18 rules in a rough draft, one at a time: 17 were caught, and one test was strengthened to catch the last. A one-off script (not committed) played 2,111 hands on `game.py` and the draft: 15 differed, all after the last playable tile was drawn, where the draft still used v1's looser rule. Claude wrote both, so they could share a mistake; the v1 comparison is still to come. Speed: about 124,000 hands an hour with random players, on one process.

**Summary (Claude's summary for me to edit):**
- The game stops at every decision. `legal_actions()` lists the allowed moves, which will become the action mask, and `step()` plays one.
- Everyone who can use a discard answers before anyone gets it. A win beats a pong or kong, which beats a chow.
- If I pass on a tile or discard it, I can't win or pong with that tile from someone else until my next turn.

**My decision:** winning on the last playable tile earns the extra point even when someone discards it. The PDF doesn't cover that case.

**My explain-back:** skipped, my choice.

**Not done yet:** a dangerous discard still pays the normal way, so no training on this yet.

**Next:** dangerous discards, where one player pays for everyone.

## 2026-12-24: Dangerous discards
**Question / hypothesis:** When should one player pay for everyone, and what does that teach the AI?
**What I did:** Chose my table's rule over the PDF's where they differ (ADR 0023). Branch `phase-1-dangerous-discards`, tests first. Claude wrote the code.
**Result:** 34 new tests pass, 244 in total. Claude broke 23 parts of the new code, one at a time: 22 were caught, and a test was added for the last. v1 has no code for this rule, so it can't be compared.

**My decisions:**
- If the winner draws the winning tile, everyone pays, even if someone fed them earlier. The PDF makes the feeder pay for everyone.
- If I throw the winning tile and the table clearly shows a big hand, I pay for everything. The hand must really be that big hand.
- Concealed kongs count as showing, and robbing a kong counts as a throw.

**What I learned about reward design (Claude's summary for me to edit):** I first said that without this rule the AI would never throw the third dragon. It is the other way round: without it the mistake is shared by three players, so it looks cheap. The AI only fears what it pays for. Under my rule, feeding still costs no more than it costs the others, so the AI will fear throwing the winning tile more than feeding.

**My explain-back:** skipped, my choice.

**Next:** the 10,000-game comparison with v1, or the PettingZoo environment.

## 2026-12-24: 10,000 hands against v1
**Question / hypothesis:** Does the new engine play by the rules, and where it disagrees with v1, who is right?
**What I did:** Approved ADR 0024, branch `phase-1-v1-comparison`. Claude wrote `scripts/compare_v1.py`, which plays the same hands on both engines and repairs v1's worst bugs in memory.
**Result:** 9,743 of 10,000 hands ended the same. The other 257 are all explained by a v1 mistake or a rule choice; 0 are unexplained. To check the script, Claude planted 14 bugs in our engine, one at a time, and it noticed all 14.

**What we found in v1 (Claude's summary for me to edit):**
- After a pong or chow you also draw a tile. In 163 of its own games, 102 of 145 wins had too many tiles.
- Chow is wrong: with 4b 6b you can't take 5b.
- You can't win by zimo with sets on the table. I pointed out that a zimo still needs tai: all 171 refused zimos we checked had at least 1.
- Animals are paid twice.

Any AI trained on that game loop learned a different game.

**My decision:** the last-tile point is only for the last tile itself, not another tile thrown on the same turn.

**Not covered:** money, dangerous discards, and dealers other than seat 0. A PDF rule we misread could be wrong on both sides.

**My explain-back:** skipped, my choice.

**Next:** the PettingZoo environment: what the AI sees, its numbered actions and the mask.

## 2026-12-24: What the AI sees
**Question / hypothesis:** How does an AI play our game when it only understands numbers?
**What I did:** Merged the v1 comparison (PR #24). Learned what PettingZoo does, then approved ADR 0025: 74 actions, a 40 by 34 grid, discard counts, one hand per episode, and PettingZoo in CI. Branch `phase-1-environment`, tests first. Claude wrote the code.
**Result:** 316 tests pass, 72 of them new. PettingZoo's own checker passes. Claude planted 21 bugs, one at a time: the first tests missed 4, so tests were added until all 21 were caught. Speed: about 580,000 hands an hour with random players on 12 processes. The target was 100,000.

**Summary (Claude's summary for me to edit):**
- PettingZoo is like the host of a game night: it says whose turn it is, what they see and what they may do. It knows no rules.
- The AI sees only what I would see from that seat. A test swaps all the hidden tiles and checks that nothing changes.
- Money paid during the deal is not a reward, because nobody has decided anything yet.

**Left out for now:** the order of discards, which tile was just drawn, and tiles I missed (the mask blocks those).

**My explain-back:**
- Why the grid must not show another player's secret answer: not sure at first. Then, for an AI that trained seeing the next wall tile: "it would play badly because it cant see the next tile".
- If only the last mover got a reward, the player who threw the winning tile "would keep throwing them because it never gets punished".
- Reading move number 70 (a chow): skipped, my choice.

**Next:** Phase 2: a random player, a greedy player, and a fair way to compare them.

## 2026-12-24: Better or just lucky?
**Question / hypothesis:** How do we know one player is really better than another?
**What I did:** Finished Phase 1 and tagged it `v0.1.0`. Approved ADR 0026, branch `phase-2-evaluation`: a random player, a greedy player, and duplicate play. Tests first. Claude wrote the code.
**Result:** Greedy beats three random players by $7.88 a hand (95% CI 7.43 to 8.33) over 1,000 deals, a number fixed before the run. 341 tests pass. Claude planted 19 bugs, one at a time: the tests missed 1, so a test was added.

**Summary (Claude's summary for me to edit):**
- Greedy isn't AI. It follows rules and never learns.
- Each deal is played four times, so every seat gets the same tiles. In a trial that narrowed the range by only about 4%, less than expected.
- Two identical players score exactly $0, which shows the test doesn't favour a seat.
- With four greedy players, about three hands in four end with somebody throwing the winning tile. Greedy never defends.
- Profiling: about 90% of the time goes to counting how far a hand is from winning.

**My answer before starting:** is $30 over 10 hands enough? "no because 10 hands could just be luck".

**My explain-back:**
- Why every deal is played from all four seats: "to ensure that the seat position is not a variable affecting the results".
- Is an AI with +$1 and a range of −$0.50 to $2.50 better? I first compared it with greedy's $7.88, but that was against random players. Zero is inside the range, so we can't tell yet.
- +$2 (−$1 to $5) or +$1 ($0.60 to $1.40), which is shown to beat greedy? The second, "because the rewards are all in the positive range". The range says how sure we are, the average says how big the lead is.

**Next:** Phase 3: teach a network by copying.

## 2026-12-24: Copy first, then self-play
**Question / hypothesis:** Greedy only attacks. Isn't it a bad teacher? And aren't we training by self-play, like AlphaGo?
**What I did:** Talked through the plan for Phases 3 and 4. No code.

**What I pointed out:** "isnt greedy a bad teacher since it does not defend and only attacks". Yes: a copy learns its teacher's bad habits. With four greedy players, 303 of 400 hands ended with somebody throwing the winning tile.

**Summary (Claude's summary for me to edit):**
- Copying is only the head start. Self-play in Phase 4 is where the AI should get better than its teacher.
- The first AlphaGo, AlphaStar and Suphx also copied first. AlphaZero started from nothing, with far more computing power.
- Throwing the winning tile costs money, so self-play should teach defence. We'll check how often it happens before and after.

**My decision:** keep plain greedy as the teacher. Add hand-written defence only if self-play doesn't teach it.

**Next:** Phase 3: approve the decisions, then build the copying network.

## 2026-12-24: Learning by copying
**Question / hypothesis:** Can a network play as well as greedy just by copying its moves?
**What I did:** Approved ADR 0027, branch `phase-3-behaviour-cloning`. I chose the deeper network. Greedy played 30,000 hands, and two networks learned from the same 1.7 million choices. Tests first. Claude wrote the code.
**Result:** Both passed: the whole range is within $0.50 of zero against three greedy players, over 2,000 deals.

| Network | Matches greedy on unseen moves | Money per hand (95% CI) |
|---|---|---|
| Small, 96,336 weights | 97.67% | −$0.11 (−0.25 to 0.02) |
| ResNet, 3.1 million weights | 99.78% | $0.04 (−0.01 to 0.08) |

358 tests pass. Claude planted 15 bugs, one at a time: the first tests missed 3. One was training on the held-out hands. Two are now caught, and the third is harmless.

**Summary (Claude's summary for me to edit):**
- Small slips add up over a hand, so 93% was not nearly enough.
- The ResNet copies better, but the money ranges overlap, so we can't say it earns more. It is about 12 times slower per move.
- Neither network defends, because greedy doesn't.

**In my words so far:**
- ResNet "ensures info would not get lost going through multiple layers".
- Why hold hands back: "to test it on hands it has never seen".

**My explain-back:**
- Why force random moves: "to make it learn from moves that greedy never teaches". (The situations are new; the answer is still greedy's.)
- Would a network with 9 in 10 moves right get most 10-choice hands perfect? "no because slips add up". At first I said the demo's loss was random.
- What can losing $8 teach that copying can't? "to not throw dangerous tiles". At first I thought copying more hands could make it much better than greedy.
- Asked what a slip is. It's one choice where the network plays something different from greedy (study guide 15.2).

**Next:** Phase 4: self-play.

## 2026-12-25: Self-play begins
**Question / hypothesis:** Can the network get better than greedy by learning from money instead of copying?
**What I did:** Approved ADR 0028, branch `phase-4-self-play`. The small network played 800,000 hands against itself, older versions and greedy. Claude wrote the code. The PC fell asleep for five and a half hours in the middle, and the run carried on when it woke.
**Result:** On 1,500 practice deals against three greedy players (not the official test):

| Version | Money per hand (95% CI) | Wins | Throws winner |
|---|---|---|---|
| 0, the copy of greedy | −$0.10 (−0.25 to 0.05) | 24.3% | 18.1% |
| 20, the last | $1.15 (0.86 to 1.44) | 23.3% | 18.2% |

Claude planted 26 bugs, one at a time: the first tests missed 10, and 9 of those are now caught. The tenth is harmless as far as we know. Playing is 1.9 times faster after giving "is this a win?" its own quick answer, with 25,000 identical hands. An existing test caught a mistake in its first version: it accepted any 14th tile for Thirteen Wonders, which is too rare to show up in those hands.

**Summary (Claude's summary for me to edit):**
- Self-play worked: it earns more than greedy on practice deals. It still doesn't defend.
- Practice scores looked bad because the network experiments in practice.
- It experiments more and more. That is the first setting to test.
- I asked for the graphics card. It helps the deep network, but not the small one, where the rules take most of the time.

**In my words:**
- Why not play only itself: "it might overfit against itself since it is unable to do well against other opponents".
- Why the coach learns first: "because the coach knows nothing yet and would give bad advice".

**Next:** pool the deep network's questions on the graphics card, then test the experimenting setting.
