"""Tests for Exercise 2. Skipped where the rl extra isn't installed (CI never installs it)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from exercises.rl_basics import reinforce as RF  # noqa: E402

pytestmark = pytest.mark.exercise


def test_advantages_are_normalised_and_detached() -> None:
    returns = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
    values = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0], requires_grad=True)
    adv = RF.advantages(returns, values, mode="baseline")
    assert abs(adv.mean().item()) < 1e-6
    assert abs(adv.std(unbiased=False).item() - 1.0) < 1e-4
    assert not adv.requires_grad  # policy loss can't reach the value net


def test_raw_uses_returns_unchanged() -> None:
    returns = torch.tensor([3.0, 2.0, 1.0])
    assert torch.equal(RF.advantages(returns, torch.zeros(3), mode="raw"), returns)


def test_scale_rescales_without_subtracting_a_baseline() -> None:
    returns = torch.tensor([3.0, 2.0, 1.0])
    adv = RF.advantages(returns, torch.zeros(3), mode="scale")
    assert abs(adv.std(unbiased=False).item() - 1.0) < 1e-4
    assert (adv > 0).all()  # still all positive: nothing is penalised


def test_train_smoke(tmp_path: object) -> None:
    mean = RF.train(seed=0, mode="baseline", max_episodes=3, log_dir=str(tmp_path))
    assert 0 < mean <= 500
