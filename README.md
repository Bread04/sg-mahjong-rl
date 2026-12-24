# Merjong-singapore-rl-learning-


A reinforcement-learning agent for **Singapore Mahjong**, built from first principles:
a fast multi-agent environment, a self-play PPO agent, and a statistically rigorous evaluation harness.

> Status: **Phase 3**: a network that plays like its teacher. A 20-layer ResNet copied the greedy player
> and now breaks even against three of them: $0.04 a hand (95% CI −0.01 to 0.08, 2,000 deals played in
> all four seats). Greedy itself beats three random players by $7.88 a hand (95% CI 7.43 to 8.33, 1,000
> deals). Next is Phase 4, self-play. Phase 1, the rules engine and environment, is tagged `v0.1.0`. Phase 0 (RL fundamentals) is done, with
> one target accepted as missed: DQN solved 2 of 3 seeds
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
  agents/    random / greedy / rule-based baselines      (Phase 2)
  eval/      duplicate-play evaluation harness           (Phase 2)
  rl/        model, behaviour cloning, PPO, league       (Phases 3-4)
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

_Nothing yet, by design. No result goes here without a confidence interval from `sgmj.eval`._
