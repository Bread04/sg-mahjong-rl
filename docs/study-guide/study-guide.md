# merjong study guide

Plain words, pictures, and Mahjong examples for everything we build. Exercises 1–3 are in
[`index.html`](index.html). From Exercise 4 on, the guide lives here (ADR 0010). A printable PDF for
beginners covers Exercises 1–5 and Phases 1–4 so far: [`exercises-1-5.pdf`](exercises-1-5.pdf).

- [Part 1: The big picture](#part-1-the-big-picture)
- [Part 2: Glossary](#part-2-glossary): every term you need, grouped by topic
- [Part 3: Exercise 4, PPO](#part-3-exercise-4-ppo)
- [Part 4: Exercise 5, action masking](#part-4-exercise-5-action-masking)
- [Part 5: How the exercises build on each other](#part-5-how-the-exercises-build-on-each-other)
- [Part 6: Phase 1, the tiles and the wall](#part-6-phase-1-the-tiles-and-the-wall)
- [Part 7: Phase 1, reading a hand](#part-7-phase-1-reading-a-hand)
- [Part 8: Phase 1, scoring and reward design](#part-8-phase-1-scoring-and-reward-design)
- [Part 9: Phase 1, the referee](#part-9-phase-1-the-referee)
- [Part 10: Phase 1, dangerous discards](#part-10-phase-1-dangerous-discards)
- [Part 11: Phase 1, checking against v1](#part-11-phase-1-checking-against-v1)
- [Part 12: Phase 1, what the AI sees](#part-12-phase-1-what-the-ai-sees)
- [Part 13: Phase 2, better or just lucky?](#part-13-phase-2-better-or-just-lucky)
- [Part 14: Copy first, then self-play](#part-14-copy-first-then-self-play)
- [Part 15: Phase 3, learning by copying](#part-15-phase-3-learning-by-copying)
- [Part 16: Phase 4, self-play](#part-16-phase-4-self-play)

---

## Part 1: The big picture

Reinforcement learning (RL) is **learning by playing**. Nobody tells the computer the right move;
it tries moves, sees how things turn out, and does more of what worked.

```
            ┌──────────────── ACTION ────────────────┐
            │       "discard the 9-bamboo"           ▼
     ┌─────────────┐                          ┌─────────────┐
     │    AGENT    │                          │ ENVIRONMENT │
     │ (our player)│                          │ (the table) │
     └─────────────┘                          └─────────────┘
            ▲        "new tiles on the table"         │
            └────────── STATE  +  REWARD ─────────────┘
                                  "+0 now, +8 if you win later"

     Repeat thousands of times → the player's habits improve.
```

Everything else in this guide is detail about one of three questions:

```
   1. CREDIT:    which of my moves deserve the credit for how the hand ended?
   2. LEARNING:  how do I change my habits, given that credit?
   3. SAFETY:    how do I change them without wrecking what already works?
```

---

## Part 2: Glossary

Each term has a plain meaning, a Mahjong example, and where you met it (Ex = exercise).

### 2.1 The basics

| Term | Plain meaning | Mahjong example | Met in |
|---|---|---|---|
| **Agent** | The player we're training | Our computer Mahjong player | Ex 2 |
| **Environment (env)** | The game the agent plays in | The table, the wall, the other three players | Ex 2 |
| **State** | Everything in the game, hidden parts too | All four hands and the wall | Ex 2 |
| **Observation** | What the agent can see right now | Your hand, the discards, the melds on the table | Ex 2 |
| **Action** | One choice the agent can make | Discard 🀄, pung, chow, declare a win | Ex 2 |
| **Reward** | Points the game hands back after an action | +8 for a win, −8 for paying out | Ex 1 |
| **Step** | One action and the game's response | One discard | Ex 1 |
| **Episode** | One full game, start to finish | One hand, until someone wins or the wall runs out | Ex 1 |
| **Policy** | The agent's habits: a chance for each action, given the state | "In spots like this, discard 🀄 40% of the time" | Ex 2 |
| **Seed** | The number that fixes the luck of a training run | Which order the wall gets shuffled in | Ex 2 |

### 2.2 Credit: who deserves the points?

**Return**: all the points that came *after* a move, added up. A discard early in the hand gets
credit for the win at the end.

```
   move:      discard 🀃     discard 🀇     discard 🀙     WIN
   reward:        0             0             0          +8
   return:        8             8             8          +8   (with no discount)
```

**Discount (γ, "gamma")**: points far in the future count a bit less. With γ = 0.9, a win 3 moves
away is worth 8 × 0.9 × 0.9 × 0.9 ≈ 5.8 now.

```
   γ = 0.9:     5.8 ◄── 6.5 ◄── 7.2 ◄── 8      each step back, × 0.9
   γ = 0.999:   ≈ 8 all the way back            (LunarLander, Ex 4: the bonus comes late)
```

**Done flag**: the final whistle. After it, no points carry back across into the next game.

**Terminated vs truncated**: two ways a game can end, and they are not the same.

```
   TERMINATED  the game is really over        someone wins; the lander crashes
               → nothing more to score

   TRUNCATED   the rules cut it off           the session ends at midnight mid-hand
               → it still had value!          the lander is still flying at tick 1000
               → ask the critic for that value (bootstrapping)
```

**Value**: "how many points do I expect from *here*, given how I play?" One number per position.
A ready hand has high value; a scattered mess has low value.

**Advantage**: did a move turn out better or worse than expected?

```
   ADVANTAGE  =  what actually happened  −  what the critic expected

   expected +10, got +16   →  +6  "better than expected: do it more"
   expected +10, got  +2   →  −8  "worse than expected: do it less"
```

**TD error (δ, "delta")**: a one-step surprise. *Reward now + value of where I landed − value of
where I was.*

**GAE (λ, "lambda")**: adds up the surprises of later steps, shrinking them as they get further
away. λ is a dial:

```
   λ = 0     trust the critic: only the one-step surprise
   λ = 1     trust what really happened: the full return − value
   λ = 0.98  mostly what happened, softened a little by the critic (Ex 4)
```

**Normalise**: rescale the advantages to average 0 with a spread of 1, so every batch is graded on
the same scale ("same volume every time").

### 2.3 Learning: how the habits change

**Neural network**: a machine that turns numbers in into numbers out, using thousands of adjustable
knobs.

```
   8 numbers in  ──►  [ ⚙️⚙️⚙️⚙️⚙️ ~4,000 knobs ⚙️⚙️⚙️⚙️⚙️ ]  ──►  4 chances out
   (height, speed, tilt, ...)                              (one per button)
```

| Term | Plain meaning | Mahjong example |
|---|---|---|
| **Weights / parameters** | The knobs. They start random. | A beginner's random instincts |
| **Loss** | One number for "how badly did I do?"; learning makes it smaller | How far your guess of a hand's value was from the truth |
| **Gradient** | For each knob: which way to turn it to lower the loss | "Rate ready hands higher" |
| **Gradient descent** | Turn every knob a tiny bit in its gradient's direction, and repeat | Small adjustments after every session |
| **Learning rate (LR)** | How big each tiny turn is | Too big: you overreact to one hand. Too small: you never change. |
| **Optimizer (Adam)** | The tool that turns the knobs; Adam adapts the turn size per knob | |
| **Batch** | The moves studied together in one study session | Last night's hands |
| **Minibatch** | A slice of the batch, studied one slice at a time | 64 moves out of 16,384 |
| **Epoch** | One full pass over the batch | Reading all of last night's hands once |
| **Gradient clipping** | A cap on how hard any one study step can turn the knobs | |
| **Hyperparameter** | A setting *we* choose, not learned: γ, λ, LR, batch size... | House rules you fix before playing |

### 2.4 The algorithms

**REINFORCE (Ex 2)**: play whole games; make moves with a high return more likely. Very noisy,
because returns are mostly luck.

**Baseline (Ex 2)**: subtract an "expected" score, so moves are judged as better or worse *than
usual*. In Ex 2, only the version with the baseline learned.

**Q-value (Ex 3)**: a *price* for each action: "if I discard 🀄 here and play well afterwards, how
much will I collect?" Value prices a position; a Q-value prices a position *and* a move.

**DQN (Ex 3)**: learn prices, then always pick the highest-priced move.

```
   TD target (the answer key):   reward + γ × best price of the next position
                                  (just the reward, if the game ended)
```

**Target network (Ex 3)**: a frozen copy of the price-guesser, used to write the answer key. Without
it, the key moves with every lesson and prices run away (we saw 152, where 100 is the maximum
possible).

**Replay buffer (Ex 3)**: a notebook of old moves, studied at random. On CartPole it *hurt*: old
moves came from a worse, earlier player.

**Double DQN (Ex 3)**: one net picks the best next move, the other prices it. This fixes
over-optimistic prices ("always believing the tile you need is still in the wall").

**PPO (Ex 4)**: back to learning habits, with a critic for fair grades and a limit on how much any
habit can change per study session. See Part 3.

| Term | Plain meaning |
|---|---|
| **Actor** | The player: picks moves (the policy) |
| **Critic** | The coach: forecasts value, never picks a move |
| **Ratio** | How much likelier a move is *now* than when it was played: 15% ÷ 10% = 1.5 |
| **Clip** | The fence: a ratio can only go from 0.8 to 1.2 per study session |
| **Value clipping** | A fence on the *coach's* guesses, measured in points. CleanRL uses it; we don't (3.11) |
| **Entropy** | How spread out the chances are. High = still exploring; 0 = completely certain |
| **Entropy bonus** | A small reward for keeping options open, so the player doesn't lock in too early |

### 2.5 Concepts that keep coming back

| Term | Plain meaning | Mahjong example |
|---|---|---|
| **Exploration vs exploitation** | Try new moves to learn, or play the best-known move to score? | Try a risky new opening, or stick with what works |
| **ε-greedy (Ex 3)** | Pick a random move with chance ε; otherwise the best-known move | 5% of the time, discard something random just to see |
| **Bootstrapping** | Using your own guess as part of the answer | "The rest of this hand is worth about +40", from the coach |
| **On-policy** | Learn only from moves your *current* habits made (PPO) | Study only tonight's games |
| **Off-policy** | Learn from old moves, made by older habits (DQN's buffer) | Study games from when you were a beginner |
| **Deadly triad** | Bootstrapping + off-policy + a neural net together can spiral out of control | |
| **Non-stationary** | The thing you're learning keeps changing | Opponents change their style while you learn |
| **Rollout** | A stretch of play collected before studying | 16 tables × 1,024 moves |
| **Vectorised envs** | Many copies of the game running side by side | Playing 16 tables at once |
| **Action masking** | Give illegal moves zero chance before choosing | You can't discard a tile you don't hold |
| **Self-play** | The opponent is a copy of the agent, so it improves as the agent does (Phase 4) | Practising against yourself, one week older |
| **Overfitting to an opponent** | Getting good at beating one style and worse against others | You learn to beat your uncle, then lose to strangers |
| **Ablation** | Remove one part, to see what it was for | Play without the clip, see what breaks |
| **Reproducible** | Same seed, same result | Re-run a strange result exactly, to investigate it |
| **Confidence interval** | A range that probably holds the true answer | "Wins 55% ± 3%", not "won 4 of 7 tonight" |
| **Duplicate play (Phase 2)** | Play the same deal once from every seat, so better tiles help nobody | Everyone gets a turn with the lucky hand |
| **Behaviour cloning (Phase 3)** | Learn by copying another player's moves | Watching your aunt play and doing what she does |
| **League (Phase 4)** | A mix of opponents: its newest self, older versions and greedy | Playing family, old friends and strangers |
| **Version** | The same network, saved at one moment of its training | A saved game |
| **Slip** | One choice that differs from the teacher's | Throwing the 2 out of a finished 1-2-3 |
| **Distribution shift** | Real use looks different from practice | You only ever watched good hands, then get dealt a mess |
| **Held-out hands** | Hands kept back from practice, to test on | An exam with questions you haven't seen |
| **Overfitting (memorising)** | Doing well on practice hands but not on new ones | Remembering last week's hands instead of learning to play |
| **ResNet (Phase 3)** | A deep network whose layers add to what they are given, instead of replacing it | Adding notes beside your hand without covering the tiles |

### 2.6 The dashboard: reading a training run

```
   GAUGE                  WHAT IT ASKS                         HEALTHY (rough rule)
   ─────────────────────  ───────────────────────────────────  ─────────────────────
   mean_return_100        how well am I playing? (last 100)    going up
   explained_variance     how good is the coach? (1 = perfect) heads towards 0.8–1.0
   approx_kl              how much did my style change?        ~0.01–0.03
   clip_fraction          how many moves hit the fence?        ~5–20%
   entropy                am I still exploring?                falls slowly, not to 0
```

```
   KL and clip fraction:

   ┌─ BOTH NEAR ZERO ──┐   ┌── MEDIUM ────────┐   ┌── VERY HIGH ──────┐
   │ 😴 learning has   │   │ 🙂 healthy        │   │ 🎢 changing too    │
   │    stalled        │   │                  │   │    fast: collapses │
   └───────────────────┘   └──────────────────┘   └───────────────────┘
```

---

## Part 3: Exercise 4, PPO

**Goal:** land LunarLander gently, averaging ≥ 200 over the last 100 landings, on 3 seeds.
**Result:** met. All 3 seeds solved with a 2M-step budget.

### 3.1 The game

```
            🚀   ← 4 buttons: nothing / left engine / main engine / right engine
           /|\
            |       8 numbers in: position, speed, tilt, spin, two leg sensors
            ▼
   ─────🚩═══════🚩─────   land softly between the flags = big bonus
                            crash = big penalty; burning fuel costs a little
```

A landing takes 100–1,000 steps, and the big reward comes at the end. That makes it harder than
CartPole, and more like Mahjong.

### 3.2 Two learners: the player and the coach

```
   🎯 PLAYER (actor)                       🧮 COACH (critic)
   "which button / which discard?"         "how good is this position?"
   8 numbers → [knobs] → 4 chances         8 numbers → [knobs] → 1 number
   graded on: ADVANTAGE                    graded on: FORECAST ERROR
   "did my move beat the coach's guess?"   "how far off was my guess?"
```

Both start random and learn. Nobody writes rules for them.

**Why the coach can't be graded on advantage:** advantage = what happened − *the coach's guess*.
The coach would be marking its own exam with its own answers.

**Why a bad coach slows the player down but doesn't mislead it:** the coach judges the *position*,
not the move. Its error is the same whichever tile you discard, so across many hands it cancels
out. It adds noise, not a wrong direction.

We use **two separate brains** (ADR 0009): LunarLander's 8 inputs are too few for a shared brain to
help. Mahjong, with its big table to read, is where one shared brain pays off.

### 3.3 The practice loop

```
 STEP 1: PLAY. 16 tables at once, 1,024 moves at each table
 ┌──┐┌──┐┌──┐┌──┐┌──┐┌──┐┌──┐┌──┐┌──┐┌──┐┌──┐┌──┐┌──┐┌──┐┌──┐┌──┐
 └──┘└──┘└──┘└──┘└──┘└──┘└──┘└──┘└──┘└──┘└──┘└──┘└──┘└──┘└──┘└──┘
                       16 × 1,024 = 16,384 moves
                                │
 STEP 2: SCORE. Each move: "better or worse than the coach expected?" (GAE)
                                │
 STEP 3: STUDY. Shuffle, split into piles of 64, study every pile.
                Do that 4 times (4 epochs).
                                │
 STEP 4: Throw the moves away (on-policy) and go back to STEP 1.
```

**The bell rings mid-game.** The 1,024 moves aren't one game. Each table stops wherever it is, even
mid-landing, and carries on after studying. For the unfinished part, the coach guesses "how much
more from here". That's `last_value` in your `gae` function.

```
   ████████████████████████│ 🔔 │ ? ? ? ? ? ?
   moves 1..1,024 happened │    │ coach: "about +40 more from here"
```

### 3.4 The ratio and the clip

```
   RATIO = chance now ÷ chance when the move was played

   THEN 🀄 ██   10%    →    NOW 🀄 ███  15%     ratio = 1.5
```

The clip is a fence around 1.0. A move that reaches the fence stops being pushed this session,
because one lucky hand isn't enough evidence:

```
        0.8                 1.0                 1.2
   ──────┼═══════════════════╪═══════════════════┼──────
         │   allowed: change up to 20% a session  │

   ratio:  1.0 → 1.05 → 1.1 → 1.15 → 1.2 🛑 "enough for today"
```

### 3.5 The pessimistic min: cap good news, never hide bad news

PPO works out two scores per move and keeps the **smaller** one:

```
   score A = ratio × advantage           (no fence)
   score B = fenced ratio × advantage    (ratio pushed back inside 0.8–1.2)
```

| Situation | ratio | advantage | A | B | kept | effect |
|---|---|---|---|---|---|---|
| ① good move, boosted a lot | 1.5 | +1 | 1.5 | 1.2 | **B** | 🛑 fenced: don't get carried away |
| ② good move, made *less* likely | 0.5 | +1 | 0.5 | 0.8 | **A** | 🔧 no fence: fix the mistake |
| ③ bad move, cut a lot | 0.5 | −1 | −0.5 | −0.8 | **B** | 🛑 fenced |
| ④ bad move, made *more* likely | 1.5 | −1 | −1.5 | −1.2 | **A** | 🔧 no fence: fix the mistake |

If PPO kept the *bigger* score, situation ② would keep the fenced 0.8. The fence stops the push, so
**the mistake would never get fixed**.

### 3.6 Time limit is not a crash

```
   🚀💥 crash (terminated)       → the future is worth 0
   🚀⏰ still flying at tick 1000 → the future is worth something!
        reward += γ × coach's guess for the last position
```

If the time limit counted as a crash, the agent would learn that "hovering safely for a long time
is bad".

### 3.7 Action masking: no illegal moves

```
   Hand: 🀇 🀈 🀉 🀙 🀙 🀐 🀑 🀒 🀅 🀅 🀃 🀃 🀃 🀄
   Discard 🀊? ❌ not in your hand

   raw preferences:   🀇 0.10   🀊 0.30   🀄 0.20 ...
   after the mask:    🀇 0.14   🀊 0.00   🀄 0.29 ...
                                ▲ banned; the rest rescaled to add up to 100%
```

The mask must be applied **when playing and again when studying**. The ratio compares "chance now"
with "chance then", so both must be out of the same legal moves. LunarLander has no illegal moves;
the helper is built and tested now, for Exercise 5 and Mahjong.

### 3.8 The code, mapped (`exercises/rl_basics/ppo.py`)

| Code | Idea |
|---|---|
| `Agent.dist()` | 🎯 the player: a chance for each move, mask applied |
| `Agent.value()` | 🧮 the coach: points expected from here |
| `mask_logits()` | ❌ illegal moves get −1e9, so 0% chance |
| `policy_loss()` | ✂️ ratio, fence, pessimistic min |
| `value_loss()` | 🧮 the coach's forecast error; can also fence the coach (`value-clip` mode, 3.11) |
| `update()` | 📚 4 epochs × piles of 64; logs KL and clip fraction |
| `train()` | 🀄 play 16 × 1,024 → score with `gae` → study → repeat |

The four lines that carry the ideas:

```python
ratio = (new_logp - old_logp).exp()  # chance now ÷ chance then
clipped = ratio.clamp(1 - clip, 1 + clip) * adv  # the fence
return -torch.min(ratio * adv, clipped).mean()  # keep the pessimistic score
error = (pred - returns) ** 2  # the coach: forecast error
```

(Log-probabilities are used because `exp(log a − log b) = a ÷ b`, which is more precise for tiny
chances.)

### 3.9 Results

| Mode | Budget | seed 0 | seed 1 | seed 2 | Solved |
|---|---|---|---|---|---|
| full | 1M | ✅ 966,656 | ❌ 157, still climbing | ✅ 950,272 | 2 of 3 |
| no-clip | 1M | ✅ **442,368** | ❌ 117, fell to −703 | ✅ **376,832** | 2 of 3 |
| full | **2M** | ✅ 966,656 | ✅ 1,048,576 | ✅ 950,272 | **3 of 3** |

```
 full seed 1:      -42 → 8 → 81 → 102 → 109 → 122 → 144 → 157 → ... → 221 ✅
                   steady: never went backwards

 no-clip seed 1:  -196 → -554 → -703 → ... 125 → 83 → 15 → -36 → 117
                         ▲ 2.5–3.5× worse than random    ▲ collapsed
```

| Gauge | full | no-clip |
|---|---|---|
| Biggest KL per session | 0.008 | up to 2.0 |
| Clip fraction | ~4% | ~45% |

**What it means:**
- 🐇 **No-clip was twice as fast when it worked**, but one seed went wild. 🐢 With the clip, every
  run climbed steadily.
- Like the replay buffer in Ex 3, a safety feature cost speed on an easy game. In Mahjong, single
  hands mislead far more often, so the fence matters more. That's a reasoned guess from 3 seeds.
- `full` sat at the **timid** edge (KL ≤ 0.008, clip fraction ~4%), which fits how slowly it
  learned. Bigger steps with the fence on might give the best of both. That's untested.
- **Reproducible:** seeds 0 and 2 solved at exactly the same step in both budgets.
- **The GPU was slower** (study step 4.8s against 2.9s on the CPU): tiny brains and small piles
  mean each trip to the GPU costs more than the work. It pays off with Mahjong's bigger brains.

### 3.10 How this carries over to Mahjong

| LunarLander | Mahjong |
|---|---|
| 8 numbers in | hand, discards, melds, wind: hundreds of numbers |
| 4 buttons, all always legal | 34 discards + pung, chow, kong, win; most illegal at any moment → **masking** |
| two small brains | one shared brain with a big table-reader |
| little luck | huge luck → the **clip** and a good **critic** matter more |
| one player | four players who keep changing → PPO, not DQN |
| CPU is fastest | GPU becomes worth it |

### 3.11 Checking our PPO against CleanRL's

CleanRL is a widely used public version of PPO. Reading its code next to ours: the core maths matches
and nine details differ (full table in the [journal](../journal.md)). One looked odd, so we tested it
(ADR 0016): CleanRL also puts a fence on the **coach**, called value clipping.

```
   The coach guessed 0. The hand paid 32.

   no fence (ours):    0 ─────────────▶ can move a long way in one session
   fence of 0.2:       0 ▶ 0.2 🛑 stops learning from this hand until next session
```

The fence is 0.2 for both, but the units differ:

| | 0.2 of what? | Is it a sensible step? |
|---|---|---|
| Player | a ratio: about 20% of a move's chance | ✅ in any game |
| Coach | **points** | ❌ here: on LunarLander it starts out wrong by about 70 |

```python
clipped = old_pred + (pred - old_pred).clamp(-clip, clip)  # at most 0.2 points from the old guess
return torch.max(error, (clipped - returns) ** 2).mean()  # keep the pessimistic (bigger) error
```

**Prediction:** slower. **Result:** right on 3 of 3 seeds, and it never solved the game:

| Mode | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| full | ✅ 966,656 | ✅ 1,048,576 | ✅ 950,272 |
| value-clip | ❌ 107 after 2M | ❌ 105 after 2M | ❌ 97 after 2M |

- The coach took about three times as long to forecast well: explained variance reached 0.8 at
  740–790k steps, against 210–260k.
- The player's own rules didn't change, yet it got stuck near 100, because it learns from the coach's
  grades.
- The coach became accurate in the end (0.98) and the player still didn't move. Why is untested.
- **Three fixes:** raise the limit, shrink the scores (divide by 100), or have no fence on the coach.
  We keep no fence.
- This doesn't make CleanRL wrong: we tested one of its settings, inside our code, on a game with big
  scores. **Before copying a setting, ask what units it is in.**

### 3.12 Self-check

<details><summary>1. A discard had a 10% chance; after studying it has 15%. Ratio? With advantage +2, what does the clip do?</summary>

Ratio 1.5. The clip caps it at 1.2, so the credit is 2.4, not 3.0, and it stops pushing that move
for the rest of the session.
</details>

<details><summary>2. Why keep the smaller of the two scores?</summary>

It caps good news (one lucky hand can't flip your style) but never hides bad news. If PPO kept the
bigger one, a good move made less likely (situation ②) would sit behind the fence and never get
fixed.
</details>

<details><summary>3. What is the coach graded on, and why not advantage?</summary>

Forecast error: its guess against what really happened. Advantage contains the coach's own guess,
so grading it on advantage would be grading itself.
</details>

<details><summary>4. Why isn't a time limit treated like a crash?</summary>

The lander was still flying, and the position still had value. Counting it as 0 would teach the
agent that hovering safely is bad. So the coach's guess for the last position is added to the
reward.
</details>

<details><summary>5. No-clip was faster on 2 seeds. Why keep the clip for Mahjong?</summary>

The clip limits the damage from one lucky or unlucky hand. Mahjong's luck is far bigger than
LunarLander's, so single hands mislead more often, and without the fence the player can collapse,
as no-clip seed 1 did.
</details>

<details><summary>6. KL ≈ 0.0001 and clip fraction 0% for many sessions: what's happening?</summary>

Learning has stalled: the style isn't changing. Check the learning rate, and check entropy. If it's
near 0, the player has become certain and stopped exploring.
</details>

<details><summary>7. Why does PPO throw its moves away after studying, when DQN kept a notebook?</summary>

PPO is on-policy: the ratio compares against the habits that made the moves, so the moves must come
from (nearly) the current habits. Old moves from a much older player would make the ratio
meaningless. Ex 3 hinted at this too: stale moves misled DQN.
</details>

<details><summary>8. Mahjong hands pay from 1 to 100 points. Why is one fence on the coach hard to choose?</summary>

A fence of 0.2 is far too slow for a 100-point hand. A fence of 20 suits that hand but does nothing
for a 1-point hand. Shrinking the scores, or having no fence, avoids most of the problem.
</details>

---

## Part 4: Exercise 5, action masking

**Goal:** beat a random opponent at Connect Four more than 90% of the time, on 3 seeds.
**Result:** met, 97–98% on every seed. But it hardly ever blocks, and section 4.5 shows why.

### 4.1 The game, as the agent sees it

```
   . . . . . . .      84 numbers in = 42 squares x 2 questions:
   . . . . . . .        "is MY piece here?"   "is THEIR piece here?"
   . . . . . . .
   . . . O . . .      "My" means whoever is about to move, so one agent
   . . . X . . .      can play either side.
   . O . X . . .
                      plus a MASK: 1 = legal column, 0 = full column
```

Rewards: win **+1**, loss **−1**, everything else **0**. Same brains as Exercise 4, with new sizes:
84 → 64 → 64 → 7 column scores (player), and 84 → 64 → 64 → 1 forecast (coach).

### 4.2 The mask, with numbers

The middle column (4) is full, and it happens to be the favourite:

| Column | 1 | 2 | 3 | 4 (full) | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Before the mask | 6% | 6% | 16% | **44%** | 16% | 6% | 6% |
| After the mask | 11% | 11% | 29% | **0%** | 29% | 11% | 11% |

In Mahjong: you can only discard tiles you hold.

### 4.3 One step = my move + their reply

```
   agent plays ──► opponent replies ──► agent sees the new board
                         │
                         └── the reply wins the game?  the agent's move gets −1
```

The −1 lands on the agent's *last* move, its last chance to block. Record 0 instead, and a loss
looks like a draw: the agent would never learn that ignoring three in a row is dangerous. In
Mahjong, that is dealing in without being told you paid.

### 4.4 The code, mapped (`exercises/rl_basics/connect_four.py`)

| Code | Idea |
|---|---|
| `Table.step()` | my move, then their reply; returns my reward |
| `Table.observe()` | the board from my side, plus the mask |
| `train()` | Exercise 4's loop, remembering the mask next to each move |
| `evaluate()` | the test: favourite move every time, going first in every other game |
| `wilson()` | the 95% interval for a win rate |

```python
self.env.step(action)  # my move
if not self._over():
    self._reply()  # theirs, inside the same step
return self.env.rewards[self.seat], self._over()  # so a losing reply is MY −1
```

### 4.5 Results

| Mode | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| mask | 97.4% (96.2–98.2) | 97.1% (95.9–98.0) | 98.5% (97.5–99.1) |
| no-mask | 97.7% (96.6–98.5) | 97.5% (96.3–98.3) | 97.2% (96.0–98.1) |

**The mask made no clear difference here.** Without it, each run played about 1,000 illegal moves in
500,000 and mostly learned to avoid them. Columns rarely fill up in games this short.

**A high win rate hid a big gap.** The masked agents, in 1,000 of their own games per seed:

```
   can win right now      → takes the win     ██████████████████  ~92%
   opponent about to win  → blocks it         ██▌                 10–15%  (no better than chance)
```

A random opponent usually misses its winning move, so not blocking rarely costs anything. **An agent
only learns what its opponent punishes.** An opponent that attacks would teach it to block; that is
what self-play is for (Phase 4).

**We tried to fix it (ADR 0014).** We swapped in an opponent that never misses a winning move. Blocking
against it only rose from about 10% to 21%. That opponent finishes attacks but doesn't build them,
so it threatened only about 7 times per 100 games. A lesson has to be *punished* and *common*.

**Then we made threats common (ADR 0015).** A *builder* keeps extending its longest line. It threatened
about 49 times per 100 games, and the agents that practised on it learned to block it:

```
   blocks the builder        practised vs random   0-1%
                             practised vs builder  ████████████████  62-92%
   beats a random player     practised vs random   ███████████████████  97-99%
                             practised vs builder  ████████████████     81-85%  ← got worse
```

They learned *that opponent*, not defence in general: they block only about 1 in 5 of a random
player's threats. That is **overfitting to an opponent**, and it is why Phase 4 uses a *league* of
varied opponents.

### 4.6 See it for yourself

```
uv run python -m exercises.rl_basics.connect_four_ui
```

A local page where you play the agent and see its chances, the mask, the coach's forecast and each
move's advantage. The practice slider swaps in younger copies of the agent on the same board.

Press **Show a full column**. In that position all three trained agents put about 99% on a column
that is full. The mask always caught illegal moves in training, so they never learned to avoid
them: an agent trained with a mask needs its mask when it plays, too.

### 4.7 Self-check

<details><summary>1. The opponent wins right after your move. Which move gets the −1?</summary>

Your last one. It was your last chance to block.
</details>

<details><summary>2. Why did the agent learn to attack but not to block?</summary>

It rarely lost by ignoring a threat, so there was almost nothing to learn from. An opponent that
attacks would punish it every time.
</details>

<details><summary>3. 97% wins with the mask and 97% without. Is masking useless?</summary>

No. It made no clear difference in *this* game, where full columns are rare. We expect more from it
in Mahjong, where most moves are illegal, but that is untested.
</details>

<details><summary>4. Why report 95% intervals instead of just the win rate?</summary>

1,000 games still contain luck. The interval says where the true rate plausibly is; the target is
met because even its low end is above 90%.
</details>

---

## Part 5: How the exercises build on each other

```
 Ex 1  RETURNS & GAE     "who deserves credit?"           → return, γ, done, value, GAE
   │
 Ex 2  REINFORCE         "do more of what scored well"    → policy, baseline
   │                      noisy without a baseline
   │
 Ex 3  DQN               "price every move instead"       → Q-value, target net, replay
   │                      prices ran away without a frozen answer key;
   │                      2 of 3 seeds (accepted, ADR 0008)
   │
 Ex 4  PPO               habits + fair coach + a fence    → actor, critic, ratio, clip,
   │                      3 of 3 seeds at 2M steps           masking (built, not yet used)
   │
 Ex 5  PPO + MASKING     a real two-player board game     → mask, their reply is part of my step
   │                      97–98% against random, but it doesn't block
   ▼
 MAHJONG
```

---

## Part 6: Phase 1, the tiles and the wall

Phase 1 builds the Mahjong table itself. `src/sgmj/env/wall.py` builds on `tiles.py`. The rule
choices are in [ADR 0017](../decisions/0017-wall-and-deal.md).

### 6.1 Every tile gets a number (`src/sgmj/env/tiles.py`)

```
   0-8 bamboo   9-17 circles   18-26 characters   27-30 winds   31-33 dragons   34-45 flowers, animals
   └──────────── 34 regular types, 4 copies each = 136 ───────────────────┘      └ 12, one each ┘

   136 + 12 = 148 tiles
```

A number is enough to work out the rest. Tile 12: `12 // 9 = 1` → circles, `12 % 9 + 1 = 4` → the 4.

A hand is stored as **34 counters**, one per regular type:

```
   hand:    1b 1b 3b E
   counts:  [2, 0, 1, 0, ... , 1, ...]     two 1b, no 2b, one 3b ... one E
```

The order you picked the tiles up in doesn't matter, so counters hold all we need, and "do I have a
triplet?" becomes "is any counter 3 or more?". Bonus tiles never go in the counters; they sit beside the hand.

### 6.2 Same luck, different player

```
   score = luck of the tiles + skill          you only ever see the total

   different walls:  the gap between two players mixes luck and skill
   same wall:        the starting luck is equal, so the gap says more about skill
```

A **seed** is a number that names one exact shuffle: wall 42 is the same every time. Comparing players
on the same random events is called **common random numbers**. It doesn't remove all luck, because
play changes who draws what, so we will still average over many walls (Phase 2).

### 6.3 One row, two fingers

```
   [3b][E][7c][F1] ............ | last 15 tiles ...[9k]
   ^ front: normal draws                               ^ back: replacements

   remaining = back - front       either finger moving uses up a tile
   16 left → one more normal draw       15 left → stop
```

A replacement may still come from the last 15, for example when the last playable tile is a flower.

### 6.4 The code, mapped (`src/sgmj/env/wall.py`)

| Code | In plain words |
|---|---|
| `Wall.from_seed(seed)` | shuffle by recipe number `seed` |
| `draw()` | take from the front; an error once 15 are left |
| `draw_replacement()` | take from the back, after a bonus tile or a kong |
| `deal(wall, dealer)` | 14 tiles to the dealer, 13 to the others, bonus tiles included |
| `replace_bonus(...)` | set bonus tiles aside and replace them, dealer first |

The tests use **property testing**: instead of one example, hypothesis tries many seeds and checks
what must always be true, such as "no tile is ever lost or duplicated".

### 6.5 Self-check

<details><summary>1. Why <code>while is_bonus(tile)</code> and not <code>if</code>?</summary>

The replacement can be a bonus tile too. With `if`, it would stay in the hand in place of a normal tile.
</details>

<details><summary>2. 17 tiles are left. You draw a flower and replace it with a normal tile. Can the next player draw?</summary>

No. The flower and its replacement used two tiles, so 15 are left.
</details>

<details><summary>3. Why are <code>deal</code> and <code>replace_bonus</code> separate steps?</summary>

A set such as cat + rat pays double if it was dealt before any replacement. The gap between the two
steps is where we can check that.
</details>

<details><summary>4. Which tile is number 20?</summary>

`20 // 9 = 2` → characters (0 is bamboo, 1 is circles), and `20 % 9 + 1 = 3`. The 3 of characters.
</details>

### 6.6 Where v1 is wrong

We ran v1's code to compare. Its tile numbers and wall match ours, and its own checks pass, but:

| What v1 does | Example | Should be |
|---|---|---|
| Takes triplets out before sequences | 1b2b3b + three sequences + pair 1b1b scores 0 | 4 |
| Never rotates seat winds | player 0 is East even when someone else deals | the dealer is East |
| Flower groups hold two flowers for some seats, none for others | one flower per seat (34, 36, 38, 40) scores 1 | 2, by the rules page |

Passing checks only prove the cases someone thought of.

---

## Part 7: Phase 1, reading a hand

`src/sgmj/env/hand.py` answers: did I win, how far away am I, and which tiles would win? The choices are
in [ADR 0018](../decisions/0018-hand-wins-and-shanten.md).

### 7.1 Shanten: warmer or colder

```
    1   [1b 2b 3b] [4c 5c 6c] [R R R] [E E]  2k  9k     one good tile from ready
             │  draw 3k, throw 9k
    0   [1b 2b 3b] [4c 5c 6c] [R R R] [E E]  2k 3k      READY: 1k or 4k wins
             │  draw 4k
   -1   [1b 2b 3b] [4c 5c 6c] [R R R] [E E] [2k 3k 4k]  WIN
```

**Shanten = tiles missing from the nearest winning hand, minus 1.** Rewarding an agent for getting
closer is called **reward shaping**. It can teach rushing cheap hands, so whether to use it is a later decision.

### 7.2 The decisions, in pictures

```
 1. WHAT WINS?      4 sets + a pair      yes
                    Thirteen Wonders     yes   every 1, 9, wind and dragon + one duplicate
                    seven pairs          no    not in our rules page

 2. LOCKED SETS     table: [5b 5b 5b]    hand: 3b 4b ...
                    the 5b can't come back to make 3b 4b 5b

 3. TWO CHECKS      our answer ──┬── slow, simple solver (in the tests)
                                 └── v1: every difference must be a known v1 bug

 4. FOUR COPIES     [1b 1b 1b] + 1b + three sets
                    needs a FIFTH 1b, which doesn't exist → 1 away, not ready
```

### 7.3 The code, mapped

| Code | In plain words |
|---|---|
| `_missing_in_group` | for one suit: how many tiles am I short of 0, 1, 2, 3 or 4 sets, with or without a pair? |
| `sequences=False` for honors | winds and dragons never form a sequence |
| `_combine` | share the 4 sets and the pair between the suits in the cheapest way |
| `lru_cache` | remember suits already worked out; one draw changes only one suit |
| `waits` | try each tile and keep the ones that win |

### 7.4 What the checks showed

On 102,151 hands made to be tricky: 60,395 had the same shanten as v1, 41,612 differed because of v1's
bugs, 144 because of our four-copy rule, and 0 were unexplained.

### 7.5 Self-check

<details><summary>1. You have 3 sets, <code>E E</code> and <code>R R</code>. What is your shanten, and what do you wait for?</summary>

0, waiting for E or R. One pair becomes the fourth set and the other stays the pair.
</details>

<details><summary>2. Is <code>E S W</code> a set?</summary>

No. Winds and dragons only make sets of identical tiles.
</details>

<details><summary>3. Why not check against v1 only?</summary>

It has bugs, so matching it perfectly would mean copying them.
</details>

---

## Part 8: Phase 1, scoring and reward design

`src/sgmj/env/scoring.py` counts the points of a winning hand and works out who pays. The choices are in
[ADR 0020](../decisions/0020-scoring.md).

### 8.1 Reward design: you get what you pay for

```
   you choose the score  →  the AI plays many hands  →  it does more of what scored
          ▲                                                        │
          └──────────── wrong habits? the score was wrong ─────────┘
```

Two plans, with made-up numbers and ignoring losses:

```
                  chance to win   pays    reward "win = 1"    reward = money
   cheap, fast         50%         $4        0.5  ← picks        $2.00
   big, slow           20%        $32        0.2                 $6.40  ← picks
```

Money teaches speed, hand value and defence together, because it is the real goal. Its weakness: most of it
only arrives at the end of the hand. **Potential-based reward shaping** adds "warmer, colder" hints safely:
+1 for getting closer and −1 for moving away, so going back and forth earns nothing.

Our plan is to start with money only, then test training with and without hints in Phase 4
([ADR 0021](../decisions/0021-money-is-the-reward.md)).

### 8.2 From points to money

```
   points             1     2     3     4     5 (limit)
   normal payment    $1    $2    $4    $8   $16

   win on a discard:  discarder pays double, the other two pay normal
   self-drawn win:    all three pay double
   0 points:          not allowed to win
```

### 8.3 The receipt

`score()` returns every reason with its points, for example
`{"dragon triplets": 1, "half flush": 2, "animals": 1}`. `total_points()` adds them up and stops at 5.

If a hand can be split into sets in several ways, the split worth the most is used:

```
   1b1b1b 2b2b2b 3b3b3b + 2k3k4k + 5c5c
     as triplets:   3 triplets + 1 sequence      → 0
     as sequences:  1b2b3b three times + 2k3k4k  → sequence hand, 4  ← used
```

### 8.4 The code, mapped

| Code | In plain words |
|---|---|
| `Win` | everything about the win: tiles, sets on the table, bonus tiles, winds, how it was won |
| `_splits` | every way to read the hand as four sets and a pair |
| `score` | the receipt for the best split |
| `win_payments` | who pays what for the win |
| `bonus_payment` | instant money for cat + rat, rooster + centipede, your own flower pair, or a full set |

### 8.5 What the checks showed

On 17,882 random winning hands, 16,734 got the same points as v1 and 1,148 differed. Repairing v1's known
mistakes, or applying a rule from the PDF, explained every one. Payments were checked against the PDF's
table, not against v1.

### 8.6 Self-check

<details><summary>1. You win a 3-point hand on a discard. Who pays what?</summary>

The discarder pays $8 and the other two pay $4 each. You get $16.
</details>

<details><summary>2. Same hand, but you draw the tile yourself?</summary>

All three pay $8, so you get $24. If you never took a discard, there is also 1 extra point.
</details>

<details><summary>3. Why not reward the AI with "win = 1"?</summary>

It couldn't tell a cheap win from a big one, so it would always rush.
</details>

---

## Part 9: Phase 1, the referee

`src/sgmj/env/game.py` plays one hand, from the deal to a win or a draw. It is the referee: it doesn't play or
give advice. The choices are in [ADR 0022](../decisions/0022-the-game-loop.md).

### 9.1 Ask, answer, repeat

```
   deal ──► draw ──► win, kong or discard? ──► can anyone use the discard?
             ▲                                    │ no             │ yes
             └──────── next player ───────────────┘                ▼
                                                   the claimer takes it, then discards
                                                   (after a kong: draws a replacement first)
```

The game stops at every decision and waits. In RL words:

| The AI needs | The referee gives |
|---|---|
| the legal actions | `legal_actions()`, which will become the action mask |
| a way to act | `step(action)`; an illegal action is refused |
| the reward | `payments`: every payment, and when it happened |

### 9.2 Who gets the discard?

Ali discards 5b:

```
   Bala (next player)  "chow or pass?"   chow
   Siti                "pong or pass?"   pong   ← gets it
   Mei                 can't use it, so isn't asked

   win  >  pong or kong  >  chow (next player only)
```

Everyone answers before anyone gets the tile, and nobody sees the other answers. If two players can win, the
nearest in turn order does, except that Thirteen Wonders goes first.

### 9.3 Missed discards

Siti is waiting for 1k or 4k.

```
   Ali discards 4k    Siti passes
   Bala discards 4k   Siti may NOT win on it        mask: win = 0
   Siti's own turn    the block is lifted
   Mei discards 4k    Siti may win again            mask: win = 1
```

Throwing 4k away yourself blocks it in the same way. 1k is never blocked here, and drawing 4k yourself always
counts.

### 9.4 The code, mapped

| Code | In plain words |
|---|---|
| `_turn_options` | what you may do on your own turn |
| `_claims` | what you may do with someone else's discard |
| `_offer` | ask everyone who can use the tile, in turn order |
| `_settle` | everyone has answered: decide who gets it |
| `_make_kong` | lay down the kong, get paid, draw a replacement |
| `_receive` | add a drawn tile; set flowers and animals aside and replace them |

The key lines of `_settle`, shortened:

```python
if wins:
    winner = max(wins, key=lambda seat: "thirteen wonders" in wins[seat])
for kinds in (("pong", "kong"), ("chow",)):
```

`wins` is in turn order. Thirteen Wonders counts as 1 and any other win as 0, and on a tie `max` keeps the
first, which is the nearest player. The `for` line looks for a pong or kong before it looks for a chow.

### 9.5 What the checks showed

- 38 tests, most on **rigged walls**, where every tile is known in advance.
- **Testing the tests:** we broke 18 rules in a rough draft, one at a time. 17 were caught, and one test was
  strengthened to catch the last.
- In random games, every tile and every dollar is accounted for.
- About 124,000 hands an hour with random players, on one process.
- The full comparison with v1 is in Part 11.
- Dangerous discards came in the next PR: see Part 10.

### 9.6 Self-check

<details><summary>1. Bala wants to chow and Siti wants to pong the same tile. Why wait for both answers?</summary>

Bala is asked first, but a pong beats a chow. Giving Bala the tile straight away would rob Siti of it.
</details>

<details><summary>2. Siti passes on a winning 4k, and the next player discards another. Can she win on it?</summary>

No. The mask shows 0 for "win" until her next turn has started.
</details>

<details><summary>3. Does the mask tell the AI that a discard is dangerous?</summary>

No. The mask only says what is legal. Learning what is wise is the AI's job.
</details>

---

## Part 10: Phase 1, dangerous discards

Some discards make one player pay for everyone. The choices are in
[ADR 0023](../decisions/0023-dangerous-discards.md), which follows the owner's table where it differs from the
rules PDF.

### 10.1 The rule

```
   Mei wins
     ├── she drew the tile herself ─────────────► everyone pays
     └── Ali threw it
           ├── her table clearly showed a big hand ─► Ali pays for everything
           ├── fresh tile, fewer than 5 left ───────► Ali pays for everything
           └── otherwise ───────────────────────────► Ali pays double, the others pay normal
```

Thirteen Wonders is the exception: all three losers always pay double the limit.

### 10.2 What "clearly shows a big hand" means

| On the table | And the win |
|---|---|
| A finished limit hand, such as 3 dragon sets | anything |
| 4 or more certain points: own flowers, animals, dragon sets, seat or round wind sets | anything |
| 2 dragon sets, or 3 wind sets | on the third dragon, or the fourth wind |
| 3 or 4 sets | the whole hand is one suit, all honors, all green, or all 1s and 9s |

### 10.3 One hand, three endings

Mei has ponged R and G. She holds a pair of white dragons and a pair of 5b, so either one wins.

| How she wins | Points | Ali | Each of the others | Mei gets |
|---|---|---|---|---|
| Ali throws the white dragon | 5 | $64 | $0 | $64 |
| Ali throws 5b | 3 | $8 | $4 | $16 |
| She draws the white dragon | 5 | $32 | $32 | $96 |

### 10.4 Fresh tiles near the end

A tile is **fresh** if nobody has discarded it. A tile in a pong counts as discarded; a tile in a chow doesn't.

- Fewer than 5 playable tiles left, and a fresh discard wins: the thrower pays for everything.
- Fewer than 7 left, and a fresh discard is konged: the thrower pays the whole kong payment. If the replacement
  tile then wins, it was self-drawn, so everyone pays the win.

### 10.5 What this teaches the AI

The AI only fears what it pays for. If three players share the bill, a bad throw looks three times cheaper
than it should. Making the thrower pay everything puts the danger where the decision was made.

*Feeding* Mei a dragon, when she later draws her own win, costs the feeder no more than anyone else. So the AI
will learn to fear feeding less than throwing the winning tile. That matches the owner's table.

### 10.6 The code, mapped

| Code | In plain words |
|---|---|
| `shows_big_hand` (`scoring.py`) | could everyone see the hand was big, before the winning tile? |
| `pay_alone` (`scoring.py`) | one player pays the whole bill |
| `_is_fresh` (`game.py`) | is this discard fresh, this close to the end? |

### 10.7 Self-check

<details><summary>1. Mei shows three bamboo sets and wins on Ali's bamboo, but her pair is East. Who pays?</summary>

Everyone, the normal way. It is only a half flush, so it wasn't really the big hand it looked like.
</details>

<details><summary>2. Ali throws the third dragon, Mei pongs it, then she draws her own winning tile. Who pays?</summary>

Everyone pays the same: she drew it herself.
</details>

<details><summary>3. Why not just ban dangerous discards in the action mask?</summary>

Sometimes the risk is worth it, for example when you are one tile from a big hand. A ban would stop the AI from
ever learning when.
</details>

---

## Part 11: Phase 1, checking against v1

`scripts/compare_v1.py` plays the same hands on this engine and the old one. The choices are in
[ADR 0024](../decisions/0024-comparing-with-v1.md).

### 11.1 Differential testing

```
                 ┌──► our engine ──┐
   same tiles,   │                 ├──► same result?  ── yes ──► next hand
   same moves ───┤                 │         │
                 └──► v1 ──────────┘         no
                                             ▼
                              who is right? the rules PDF decides
```

A difference tells you that *someone* is wrong, not *who*.

### 11.2 v1 had to be repaired first

| v1 bug | What it did |
|---|---|
| Draws a tile after a pong or chow | hands of 15 to 18 tiles: 102 of its 145 wins had too many |
| Wrong chow check | with 4b 6b you can't chow 5b |
| No zimo with sets on the table | it refused 171 real wins in 800 hands, all worth at least 1 tai |

With these repaired in memory, the two engines can play whole hands side by side.

### 11.3 The result

| 10,000 hands | |
|---|---|
| Same ending | 9,743 |
| Different, with the reason found | 257 |
| Unexplained | **0** |

The biggest reason, 129 hands: v1 takes triplets out first.

```
   1b 1b 1b 2b 3b, plus three other sequences
     v1:    [1b 1b 1b]  2b 3b left over      → misses the sequence hand
     ours:  [1b 1b]  [1b 2b 3b]              → four sequences and a pair
```

### 11.4 Can we trust a zero?

A checker that never complains might be blind. So we planted 14 bugs in our own engine, one at a time, and the
comparison noticed all of them. The rarest needed 2,400 hands to show up.

It still can't show everything. Money and dangerous discards weren't compared, the dealer was always seat 0,
and a PDF rule we misread could be wrong on both sides.

### 11.5 Self-check

<details><summary>1. The two engines disagree on a hand. Is ours wrong?</summary>

Not necessarily. Either one could be. Look the case up in the rules PDF, or ask the owner where the PDF is silent.
</details>

<details><summary>2. Why plant bugs in our own engine?</summary>

To check the checker. If it can't notice a bug we know about, "0 unexplained" means nothing.
</details>

<details><summary>3. Why does it matter for the AI that v1 drew a tile after every claim?</summary>

The AI learns whatever game it plays. Free tiles make claiming look much better than it really is.
</details>

---

## Part 12: Phase 1, what the AI sees

`obs.py` turns the table into numbers, and `pz_env.py` lets AI code play. The choices are in
[ADR 0025](../decisions/0025-the-environment.md).

### 12.1 A host between the game and the AI

```
   game.py                pz_env.py                    AI code
   the rules              the host (PettingZoo)        picks a move

   "South may chow   ──►  whose turn: player_1    ──►  sees the grid,
    or pass"              grid, mask, reward           picks 69
   plays the chow    ◄──  69 = chow, middle       ◄──
```

PettingZoo is a standard way for a game and its players to talk. It knows no Mahjong and trains nothing.

### 12.2 State and observation

The **state** is everything: four hands and the wall. The **observation** is what one player can see. Mahjong is
**partially observable**: you must act without seeing it all.

| Mistake | What happens |
|---|---|
| Show too little | v1 hid the discards and sets, so its AI played blind |
| Show too much | the AI learns to use hidden tiles, then fails in a real game |

The leak test swaps every tile you can't see. Your grid and your legal moves must not change.

### 12.3 The grid: 40 rows, 34 columns

You are South with 4b 6b, and East has just thrown 5b:

```
                     1b 2b 3b 4b 5b 6b 7b ...
my hand               0  0  0  1  0  1  0
thrown by previous    0  0  0  0  1  0  0     ← East plays just before you
East's discards       0  1  0  0  1  0  0
```

Seats are relative: me, next, opposite, previous. So the AI learns one view of the table, not four.

### 12.4 74 numbered moves

| Numbers | Move |
|---|---|
| 0–33 | discard that tile |
| 34–67 | kong that tile |
| 68, 69, 70 | chow, with the offered tile as the low, middle or high one |
| 71, 72, 73 | pong, win, pass |

With 4b 6b and 5b on offer, only 69 (chow, middle) and 73 (pass) are on in the mask.

### 12.5 The reward

Money won or lost since your last decision (ADR 0021). Every player gets a reward, not only the one who moved.

Flowers and animals can pay during the deal. Nobody chose anything yet, so that money is not a reward.

### 12.6 The code, mapped

| Code | What it does |
|---|---|
| `observe` (`obs.py`) | fills the grid for one seat |
| `Game.offer` | the tile somebody still has to answer about |
| `action_number` (`pz_env.py`) | turns a move into its number |
| `MahjongEnv.reset` | the seed picks the wall, dealer and round wind |
| `MahjongEnv.step` | plays a number, then hands out the money |

### 12.7 What the checks showed

- PettingZoo's own checker passes, and now runs on every PR.
- We planted 21 bugs, one at a time. The first tests missed 4, so we added tests until all 21 were caught.
- Speed: about 580,000 hands an hour with random players on 12 processes. The target was 100,000.

### 12.8 A first look at a network playing

A throwaway demo, not kept in this repo: one small network played all four seats.

| | Untrained | After 35 seconds of practice |
|---|---|---|
| Hands somebody won, out of 200 | 10 | 159 |

It practised by **behaviour cloning**: copying about 218,000 moves from a simple rule-based player. On hands it had
never seen, it chose the same move 93% of the time. It has done no reinforcement learning, and its teacher ignored
what opponents were collecting. This was a quick look, not a proper evaluation: that is what Phase 2 builds.

### 12.9 Self-check

<details><summary>1. Our game wrongly lets you chow from the player opposite. Does PettingZoo's checker notice?</summary>

No. It checks the format, not the rules. Our own tests and the v1 comparison cover the rules.
</details>

<details><summary>2. You are deciding whether to pong. Another player has already secretly answered "win". Should your
grid show it?</summary>

No. At a real table you wouldn't know. An AI that trained with that hint would rely on it.
</details>

<details><summary>3. Why does the loser get a reward when they didn't move?</summary>

Otherwise they never learn that they lost.
</details>

---

## Part 13: Phase 2, better or just lucky?

`baselines.py` has two players that never learn, and `duplicate.py` compares players fairly. The choices are in
[ADR 0026](../decisions/0026-measuring-players.md).

### 13.1 The two players

| Player | How it decides |
|---|---|
| Random | any legal move |
| Greedy | win if it can; throw the tile that leaves it closest to winning; claim a tile only if that helps and the hand can still score |

Neither one is AI. Greedy is a list of rules, so it never changes, which makes it a good mark to measure against.

### 13.2 Same tiles, every seat

```
   one deal      hand 1:  [G] r  r  r
   (one wall)    hand 2:   r [G] r  r      G = greedy, r = random
                 hand 3:   r  r [G] r
                 hand 4:   r  r  r [G]
                           └── average = one number for this deal
```

The four hands share their tiles, so they are not four separate pieces of evidence. Each deal counts once.

### 13.3 The range

```
   margin = 1.96 × (how much deals differ) ÷ √(number of deals)
```

Because of the square root, halving the range takes **four times** as many deals. We fixed 1,000 deals before
running. Playing until the answer looks good lets luck choose when to stop.

### 13.4 Results

| One player against three others | Deals | Money per hand | 95% range | Wins | Throws the winning tile |
|---|---|---|---|---|---|
| Greedy against random | 1,000 | **+$7.88** | 7.43 to 8.33 | 66.2% | 0.1% |
| Random against greedy | 200 | −$3.56 | −4.12 to −2.99 | 0.1% | 26.1% |
| Greedy against greedy | 40 | $0.00 | exactly 0 | 25.0% | 20.0% |

The last row is a check: identical players must score exactly $0.

When four greedy players meet, about three hands in four end with somebody throwing the winning tile (303 of 400).
Greedy never defends. That is what a trained AI can do better.

### 13.5 Profiling: where does the time go?

A profiler times every function. About 90% of the time goes to `shanten`, because greedy tries every discard. The
full test takes about 25 seconds, so we left it alone. Measure first, and only speed up what matters.

### 13.6 The code, mapped

| Code | What it does |
|---|---|
| `random_player`, `greedy_player` (`baselines.py`) | make a player from a seed |
| `play_deal` (`duplicate.py`) | one deal, four hands |
| `scorecard` | the average and its range |
| `Game.thrower` | who gave the winning tile away |

Run it: `uv run python -m sgmj.eval.duplicate --challenger greedy --opponent random`

### 13.7 Self-check

<details><summary>1. A new AI scores +$1 a hand, with a range of −$0.50 to $2.50. Is it better?</summary>

We can't tell. Zero is inside the range, so it could be luck. Decide on a bigger number of deals and run again.
</details>

<details><summary>2. We play 1,000 deals, four hands each. Why not say we have 4,000 pieces of evidence?</summary>

The four hands use the same tiles, so they are related. Counting them separately can give the wrong range.
</details>

<details><summary>3. Why must greedy against three greedy players score exactly $0?</summary>

Everyone plays the same way, so all four hands are the same hand. Added over the four seats, one player's win is
the others' loss. Any other answer means the test favours a seat.
</details>

---

## Part 14: Copy first, then self-play

### 14.1 The plan

```
   Phase 3: COPY                          Phase 4: SELF-PLAY
   greedy plays, the network    ──►       the network plays copies of itself
   learns to make the same moves          and learns from money won and lost
```

Copying is a head start. Learning to be better than the teacher comes from self-play.

### 14.2 Isn't greedy a bad teacher?

It has a real weakness: it never defends, and a copy learns its teacher's bad habits too. We use it anyway:

- The teacher only has to show how to finish a hand. An untrained network finished 10 of 200.
- In self-play, throwing the winning tile costs money. That is where defence should come from.
- If self-play doesn't teach it, we can still add defence to the teacher later.

### 14.3 How other game AIs did it

| AI | Started by | Then |
|---|---|---|
| AlphaGo | copying human games | self-play |
| AlphaGo Zero, AlphaZero | nothing but the rules | self-play |
| AlphaStar | copying human games | a league of varied opponents |
| Suphx (Mahjong) | copying strong human players | self-play |
| Ours | copying greedy | self-play |

We don't start from nothing like AlphaZero because it used thousands of special chips, and because hidden tiles make
looking ahead much harder in Mahjong than in Go.

### 14.4 How we'll know it learned to defend

Compare how often it throws the winning tile before and after self-play. Check the win rate too: a player that never
tries to win also throws fewer winning tiles.

### 14.5 Self-check

<details><summary>1. The network copies greedy perfectly. Does it defend?</summary>

No. It copies the weakness as well. It needs self-play, or a better teacher, to learn that.
</details>

<details><summary>2. After self-play it throws the winning tile half as often, but it also wins half as often. Did it learn
to defend well?</summary>

Not clearly. It may just be giving up on hands. Money per hand, with its range, settles it.
</details>

---

## Part 15: Phase 3, learning by copying

The choices and results are in [ADR 0027](../decisions/0027-behaviour-cloning.md). To watch the small network learn, and
look inside the deep one, open [How the network learns](https://claude.ai/artifact/Ts2quPD9NxtH1hkghQRsxR) (private to
the owner).

### 15.1 The loop

```
   look at a hand ──► guess a move ──► compare with greedy's ──► nudge every knob ──┐
        ▲                                                                           │
        └───────────────── repeat about 9,500 times, 1,024 moves at a time ─────────┘
```

This is **behaviour cloning**. Greedy played 30,000 hands, which gave 1.7 million real choices to copy.

### 15.2 Slips add up

A **slip** is one choice where the network plays something different from greedy:

```
   Your hand:       1 2 3 bamboo    5 5 circles    East

   Greedy throws:   East            keeps 1-2-3 together
   Network throws:  2 bamboo        breaks the set   ← a slip
```

Every later choice starts from the hand the slip left behind:

```
   Greedy:   ✓ ─ ✓ ─ ✓ ─ ✓ ─ ✓ ─ ✓ ─ ✓    finishes its hand

   Network:  ✓ ─ ✓ ─ ✗
                      \
                       ? ─ ? ─ ? ─ ?       now playing a worse hand
```

Not every slip is costly. Throwing West instead of North may change nothing, while breaking a finished set hurts a lot.

A player makes about 14 real choices a hand, so the rough chance of a hand with no slip is:

| Matches greedy | A whole hand with no slip |
|---|---|
| 93% (the demo) | about 1 in 3 |
| 97.67% (small) | about 7 in 10 |
| 99.78% (ResNet) | about 97 in 100 |

Out of 10 hands, where ✓ means no slips and ✗ means at least one:

```
   93%     (demo)     ✓ ✓ ✓ ✓ ✗ ✗ ✗ ✗ ✗ ✗
   97.67%  (small)    ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✗ ✗ ✗
   99.78%  (ResNet)   ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓
```

It's like crossing a river on 14 stepping stones. If each step is 93% safe, any one step feels fine, but you get across
dry only about 1 time in 3. (Rough numbers: they treat every choice as equally hard.)

### 15.3 Showing it how to recover

Greedy never makes the network's mistakes, so the network would never see what to do after one. In 5% of choices we
force a random move, and greedy plays on from the mess. The saved answer is always greedy's, never the random move.

### 15.4 ResNet: keep it, and add to it

```python
x = layer(x)  # ordinary: replace what you had
x = x + layer(x)  # ResNet: keep it, and add to it
```

The shortcut helps the hand's information reach the last layer, and helps corrections travel back to the first. If we
stop the finished network early and ask for its move:

| Stopped after block | 0 | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| Matches greedy | 44% | 57% | 81% | 84% | 88% | 99.8% |

The early blocks were never trained to answer, so these are rough peeks.

### 15.5 Hands it has never seen

5% of hands are held back and never trained on. Scoring well on practised hands might only be memory. Whole hands are
held back, because two moves from one hand look almost the same.

### 15.6 The result

| Against three greedy players, 2,000 deals | Money per hand | 95% range | Within $0.50 of equal? |
|---|---|---|---|
| Small network | −$0.11 | −0.25 to 0.02 | yes |
| ResNet | $0.04 | −0.01 to 0.08 | yes |

Both pass. The ranges overlap, so we can't say the ResNet earns more, only that it copies better.

### 15.7 The code, mapped

| Code | What it does |
|---|---|
| `play_hand` (`collect.py`) | one greedy hand, with bumps |
| `split` (`collect.py`) | holds back whole hands |
| `Block` (`model.py`) | the shortcut |
| `train` (`bc.py`) | the loop, keeping the version best on unseen hands |
| `network_player` (`bc.py`) | lets a saved network sit at the table |

### 15.8 Self-check

<details><summary>1. Network A copies 97% of moves but loses $1 a hand. B copies 94% and breaks even. Which is better?</summary>

B. Money is what we care about. A's few slips may come at the moments that cost most.
</details>

<details><summary>2. Why save greedy's choice instead of the random bump?</summary>

The bump is there to make a mess, not to be copied. We want the network to learn how to play on from it.
</details>

<details><summary>3. The ResNet matches greedy 99.8% of the time. Will it defend?</summary>

No. Its teacher never does. That is what self-play is for.
</details>

---

## Part 16: Phase 4, self-play

The choices are in [ADR 0028](../decisions/0028-self-play.md). To watch a hand, the network and the code together, open
[Inside self-play](https://claude.ai/artifact/6JX1Yf6EQDmS9dV8sENyFt) (private to the owner).

### 16.1 The loop

```
   PLAY   2,000 hands  ──►  SCORE  better or worse than  ──►  STUDY  make good moves a
     ▲                             the coach expected?               bit likelier
     └──────────────────────────── 400 rounds ───────────────────────────┘
```

This is PPO, from Exercise 4. The teacher is now **money**, not greedy.

### 16.2 Who it plays against

| Share of hands | Opponents | Why |
|---|---|---|
| 50% | its newest self | a challenge that grows with it |
| 30% | older versions | so it doesn't forget how to beat them |
| 20% | greedy | a different style |

This mix is a **league**. Playing only itself, it could overfit to its own style, or go round in circles.

A **version** is the same network saved at a different moment. Version 0 is the copy of greedy from Phase 3.

### 16.3 The coach

- It guesses how much money is still to come. The surprise is what really happened minus that guess.
- It learns alone for the first 10 rounds. A new coach knows nothing, so its advice would be bad.
- It sees all four hands, which helps it tell bad luck from bad play. The player never sees them.

```python
surprise = rewards[t] + (values[t + 1] if going else 0.0) - values[t]
```

The coach expects $2. You throw a tile, somebody wins with it, and you lose $8. The surprise is −8 − 2 = **−10**.

### 16.4 The first run

The small network played 800,000 hands. On 1,500 practice deals against three greedy players:

| | Version 0 | Version 20 |
|---|---|---|
| Money per hand | −$0.10 ± 0.15 | **$1.15 ± 0.29** |
| Wins | 24.3% | 23.3% |
| Throws the winning tile | 18.1% | 18.2% |

It earns more without winning more often, and it has **not** learned to defend. This isn't the official test.

### 16.5 Why the practice scores looked bad

```
   Practice:  draws its moves by chance, to experiment   ──►  costs money
   Test:      plays its favourite move                   ──►  shows its skill
```

After round 240 its practice score was −$0.38, but its favourite moves earned $0.73 ± 0.42 on separate deals.

### 16.6 Making it faster

- Hands are played by nine workers at once. Rounds can't be: round 2 needs the network that round 1 improved.
- **Measure first.** Two thirds of playing time was one question, "how far is this hand from winning?", and the rules
  mostly needed only "is it a win?". A quick answer to that made playing 1.9 times faster, with identical hands.
- A graphics card is good at the same sums many times over, not at step-by-step rules. It will help the deep network.

### 16.7 The code, mapped

| Code | What it does |
|---|---|
| `play` (`self_play.py`) | 100 tables side by side, with the league |
| `CoachNet` (`model.py`) | the coach |
| `credit` (`ppo.py`) | shares out the money, as in Exercise 1 |
| `player_loss` (`ppo.py`) | the clip from Exercise 4 |
| `pull_at` (`ppo.py`) | the pull towards the copied habits, gone by halfway |

### 16.8 Self-check

<details><summary>1. Why may the coach see everyone's tiles, but not the player?</summary>

The coach is only used in training. The player must play real games, where the other hands are hidden.
</details>

<details><summary>2. Version 5 had the best practice score so far. Why not just pick it?</summary>

Its range overlapped the others, so it could be luck. Pick the best of many noisy scores and you mostly pick luck.
</details>

<details><summary>3. It throws the winning tile as often as before. Did self-play fail?</summary>

No. It earns more money, which is the goal. But it hasn't learned to defend, so there's still something to gain.
</details>
