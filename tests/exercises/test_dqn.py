"""Tests for Exercise 3. Skipped where the rl extra isn't installed (CI never installs it)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

import numpy as np  # noqa: E402

from exercises.rl_basics import dqn as DQN  # noqa: E402

pytestmark = pytest.mark.exercise


def test_td_target_adds_discounted_best_next_q() -> None:
    # Best next price is 50 (not 10), so the key is 1 + 0.99 * 50.
    target = DQN.td_target(
        rewards=torch.tensor([1.0]),
        next_q=torch.tensor([[10.0, 50.0]]),
        dones=torch.tensor([0.0]),
        gamma=0.99,
    )
    assert torch.allclose(target, torch.tensor([50.5]))


def test_td_target_is_just_the_reward_when_the_game_ended() -> None:
    # The stick fell: there is no next situation, whatever the net guesses for it.
    target = DQN.td_target(
        rewards=torch.tensor([1.0]),
        next_q=torch.tensor([[10.0, 50.0]]),
        dones=torch.tensor([1.0]),
        gamma=0.99,
    )
    assert torch.allclose(target, torch.tensor([1.0]))


def test_double_dqn_prices_the_live_brains_pick_with_the_frozen_copy() -> None:
    # Frozen copy thinks Left = 84, Right = 81. Plain DQN would take its own max, 84.
    # The live brain picked Right (1), so Double DQN uses the frozen price of Right: 81.
    target = DQN.td_target(
        rewards=torch.tensor([1.0]),
        next_q=torch.tensor([[84.0, 81.0]]),
        dones=torch.tensor([0.0]),
        gamma=0.99,
        pick=torch.tensor([1]),
    )
    assert torch.allclose(target, torch.tensor([1.0 + 0.99 * 81.0]))


def test_epsilon_decays_linearly_then_stays_at_the_floor() -> None:
    assert DQN.epsilon(0) == 1.0
    assert DQN.epsilon(DQN.EPS_DECAY_STEPS // 2) == pytest.approx(0.525)
    assert DQN.epsilon(10 * DQN.EPS_DECAY_STEPS) == pytest.approx(DQN.EPS_END)


def test_replay_buffer_overwrites_the_oldest_when_full() -> None:
    buf = DQN.ReplayBuffer(capacity=3, obs_dim=1)
    for i in range(5):  # writes 0..4 into 3 slots: 0 and 1 are overwritten
        buf.add(np.array([i]), 0, float(i), np.array([i]), 0.0)
    assert len(buf) == 3
    _, _, rewards, _, _ = buf.sample(3, np.random.default_rng(0))
    assert sorted(rewards.tolist()) == [2.0, 3.0, 4.0]


def test_train_smoke(tmp_path: object) -> None:
    # Long enough to pass LEARN_START, so the learning step runs too.
    mean = DQN.train(seed=0, mode="full", total_steps=DQN.LEARN_START + 200, log_dir=str(tmp_path))
    assert 0 < mean <= 500
