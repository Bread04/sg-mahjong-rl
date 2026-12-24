# 0027: Learning by copying greedy

**Date:** 2026-12-24
**Status:** accepted

## Context

An untrained network finished 10 of 200 hands, so self-play would have little to learn from. Phase 3
gives it a head start by copying the greedy player (ADR 0026). A small demo network, trained outside this
repo on 3,300 hands, matched its teacher on 93% of moves and still lost $1.65 a hand to three greedy
players (95% CI −2.14 to −1.15). It had memorised its hands: more training did not help on new ones.

## Options

1. What counts as a pass, against three greedy players:
   - **A.** The whole 95% range lies between −$0.50 and +$0.50, over 2,000 deals.
   - **B.** The range includes $0. Playing fewer hands makes the range wider, so a weak network could pass.
2. How much to copy:
   - **A.** About 30,000 hands.
   - **B.** About 3,000 hands, with longer training.
3. Recovering from its own slips:
   - **A.** Force a random move now and then in greedy's games. The label is always greedy's own choice.
   - **B.** Let the network play and have greedy correct it (DAgger).
4. The network:
   - **A.** Small, like the demo.
   - **B.** A ResNet with about 20 layers and 3 million parameters.
5. Testing the network code:
   - **A.** On the owner's PC. CI doesn't install PyTorch.
   - **B.** In CI too.
6. The teacher:
   - **A.** Greedy as it is.
   - **B.** Greedy with some defence added first.

## Decision

1A, 2A, 3A first and 3B if it doesn't pass, 4B with a small network to compare, 5A, 6A.

## Why

- 1A can't be passed by playing fewer hands. It replaces the roadmap's "within CI of the rule bot".
- 3A is simple. A 5% bump rate, as in the demo.
- 4B is the owner's choice, for a stronger model in Phase 4. The small network trains on the same hands,
  so we can see whether depth helps.
- 6A: self-play should teach defence, because throwing the winning tile costs money. If it doesn't, we
  can still add defence to the teacher.

## Details

- Only real choices are copied. A decision with one legal move teaches nothing.
- Hands are split whole: the last 5% are never trained on. The version kept is the one that matches
  greedy best on those.
- Seeds below 1,000,000 are for training, the rest for evaluation (ADR 0026).
- Each saved network carries its settings, so it can be rebuilt and traced.

## Result

Both networks passed, so greedy's corrections (3B) were not needed. Each was tested once, against three
greedy players over 2,000 deals.

| Network | Weights | Matches greedy on held-out moves | Money per hand (95% CI) | Time per move, one core |
|---|---|---|---|---|
| Small | 96,336 | 97.67% | −$0.11 (−0.25 to 0.02) | 0.28 ms |
| ResNet | 3,097,136 | 99.78% | $0.04 (−0.01 to 0.08) | 3.45 ms |

The ResNet copies better. The two money ranges overlap, so this doesn't show that it earns more. It is
about 12 times slower per move on one core, which matters for self-play in Phase 4.

Each network was trained once, with one seed.
