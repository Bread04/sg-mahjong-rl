# Merjong-singapore-rl-learning-


A reinforcement-learning agent for **Singapore Mahjong**, built from first principles:
a fast multi-agent environment, a self-play PPO agent, and a statistically rigorous evaluation harness.

> Status: **Phase 3 is done**: a network that plays about as well as its teacher, the greedy player, by copying it.
> **Phase 4**, self-play, is under way: the first run improved on practice deals, and the official test comes at the end. Phase 1, the rules engine and environment, is tagged
> `v0.1.0`. Phase 0 (RL fundamentals) is done, with one target accepted as missed: DQN solved 2 of 3 seeds
> ([ADR 0008](docs/decisions/0008-exercise-3-result-accepted.md)). See [`docs/roadmap.md`](docs/roadmap.md).
>
> New to RL? Start with the [beginner's guide (PDF)](docs/study-guide/exercises-1-5.pdf).

## Why this is hard

- **4 players, imperfect information**: you can't see 3 hands or the wall.
- **Huge, sparse action space**: discard, chow, pong, kong and win, most of which are illegal at any moment.
- **High variance**: luck of the deal dominates single hands, so naive evaluation lies.

## Layout

```
src/sgmj/
  env/       rules engine + PettingZoo environment      (Phase 1)
  agents/    random and greedy players                    (Phase 2)
  eval/      duplicate-play evaluation harness           (Phase 2)
  rl/        model, behaviour cloning (Phase 3); PPO, league (Phase 4, next)
exercises/   Phase 0 RL-from-scratch exercises (CartPole -> LunarLander -> Connect Four)
tests/       pytest + hypothesis property tests
docs/        roadmap, decisions, lab journal, study guide
```

## Setup

```bash
uv sync                 # core + dev tools (fast, no torch)
uv sync --extra rl      # + CUDA torch, gymnasium, pettingzoo, tensorboard
uv run pre-commit install
uv run pytest
```

Check the GPU is visible:

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Results

Money per hand against three copies of the opponent. Each deal is played in all four seats.

| Player | Opponents | Deals | Money per hand (95% CI) |
|---|---|---|---|
| Greedy (fixed rules) | random | 1,000 | $7.88 (7.43 to 8.33) |
| Small network, 96,336 weights | greedy | 2,000 | −$0.11 (−0.25 to 0.02) |
| ResNet, 3.1M weights | greedy | 2,000 | $0.04 (−0.01 to 0.08) |

The networks learned by copying greedy, so breaking even was the goal
([ADR 0027](docs/decisions/0027-behaviour-cloning.md)). Each was trained once, with one seed. No result goes here
without a confidence interval from `sgmj.eval`.

To train and test the ResNet (needs the `rl` extra and an NVIDIA graphics card):

```bash
uv run python -m sgmj.rl.collect
uv run python -m sgmj.rl.bc --name big
uv run python -m sgmj.eval.duplicate --challenger runs/bc/big.pt --opponent greedy --deals 2000 --within 0.5
```
