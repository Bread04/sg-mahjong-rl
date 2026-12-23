"""Tests for Exercise 4. Skipped where the rl extra isn't installed (CI never installs it)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")

from exercises.rl_basics import ppo as PPO  # noqa: E402

pytestmark = pytest.mark.exercise


def _loss_and_grad(ratio: float, adv: float, clip: float | None) -> tuple[float, float]:
    """Loss for one move, and how hard it pushes on the move's log-prob (0 = no update)."""
    new_logp = torch.tensor([float(torch.log(torch.tensor(ratio)))], requires_grad=True)
    loss = PPO.policy_loss(new_logp, torch.tensor([0.0]), torch.tensor([adv]), clip)
    loss.backward()
    assert new_logp.grad is not None
    return loss.item(), new_logp.grad.item()


def test_inside_the_band_the_loss_is_ratio_times_advantage() -> None:
    loss, grad = _loss_and_grad(ratio=1.1, adv=2.0, clip=0.2)
    assert loss == pytest.approx(-2.2)
    assert grad != 0.0


def test_good_move_already_up_20_percent_stops_updating() -> None:
    # A lucky win made this move 50% more likely already. The clip caps the credit at 1.2x and
    # stops the push: one lucky hand can't flip the whole style.
    loss, grad = _loss_and_grad(ratio=1.5, adv=1.0, clip=0.2)
    assert loss == pytest.approx(-1.2)
    assert grad == 0.0


def test_bad_move_already_down_20_percent_stops_updating() -> None:
    loss, grad = _loss_and_grad(ratio=0.5, adv=-1.0, clip=0.2)
    assert loss == pytest.approx(0.8)
    assert grad == 0.0


def test_good_move_made_less_likely_is_still_corrected() -> None:
    # The min is pessimistic: the clip never hides a mistake. The ratio fell to 0.5 for a good move,
    # so the unclipped term (0.5) is the smaller one and the update still pushes it back up.
    loss, grad = _loss_and_grad(ratio=0.5, adv=1.0, clip=0.2)
    assert loss == pytest.approx(-0.5)
    assert grad != 0.0


def test_no_clip_mode_gives_full_credit_however_far_it_moved() -> None:
    loss, grad = _loss_and_grad(ratio=1.5, adv=1.0, clip=None)
    assert loss == pytest.approx(-1.5)
    assert grad != 0.0


def _coach_loss_and_grad(
    pred: float, old: float, target: float, clip: float | None
) -> tuple[float, float]:
    p = torch.tensor([pred], requires_grad=True)
    loss = PPO.value_loss(p, torch.tensor([old]), torch.tensor([target]), clip)
    loss.backward()
    assert p.grad is not None
    return loss.item(), p.grad.item()


def test_value_clip_stops_the_coach_after_a_small_correction() -> None:
    # The coach said 0, the hand paid 32, and it has already moved to 1. That is past the 0.2 limit,
    # so it stops learning from this hand although it is still 31 points wrong.
    loss, grad = _coach_loss_and_grad(pred=1.0, old=0.0, target=32.0, clip=0.2)
    assert loss == pytest.approx((32 - 0.2) ** 2)
    assert grad == 0.0


def test_without_value_clip_the_coach_keeps_learning() -> None:
    loss, grad = _coach_loss_and_grad(pred=1.0, old=0.0, target=32.0, clip=None)
    assert loss == pytest.approx(31.0**2)
    assert grad != 0.0


def test_value_clip_still_corrects_a_coach_that_moved_the_wrong_way() -> None:
    loss, grad = _coach_loss_and_grad(pred=-1.0, old=0.0, target=32.0, clip=0.2)
    assert loss == pytest.approx(33.0**2)
    assert grad != 0.0


def test_mask_gives_illegal_moves_zero_chance() -> None:
    # Hand holds tiles 0 and 2 only; tile 1 (the raw favourite) is illegal to discard.
    logits = torch.tensor([[1.0, 5.0, 1.0]])
    mask = torch.tensor([[True, False, True]])
    probs = torch.softmax(PPO.mask_logits(logits, mask), dim=-1)
    assert probs[0, 1].item() == pytest.approx(0.0)
    assert probs[0, 0].item() == pytest.approx(0.5)  # the rest rescaled to add up to 1


def test_agent_with_a_mask_never_samples_an_illegal_move() -> None:
    torch.manual_seed(0)
    agent = PPO.Agent(obs_dim=3, n_actions=4)
    mask = torch.tensor([[False, True, False, True]]).expand(500, 4)
    actions = agent.dist(torch.zeros(500, 3), mask).sample()
    assert set(actions.tolist()) <= {1, 3}


def test_explained_variance_scores_the_coach() -> None:
    returns = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert PPO.explained_variance(returns, returns) == pytest.approx(1.0)  # perfect forecasts
    flat = torch.full((4,), 2.5)  # always guesses the average
    assert PPO.explained_variance(flat, returns) == pytest.approx(0.0)


def test_update_makes_the_better_move_likelier_and_moves_the_coach_toward_the_result() -> None:
    torch.manual_seed(0)
    agent = PPO.Agent(obs_dim=2, n_actions=2)
    opt = torch.optim.Adam(agent.parameters(), lr=1e-2)
    obs = torch.ones(64, 2)
    actions = torch.tensor([0, 1] * 32)
    with torch.no_grad():
        old_logp = agent.dist(obs).log_prob(actions)
        p0_before = agent.dist(obs[:1]).probs[0, 0].item()
        v_before = agent.value(obs[:1]).item()
    batch = {
        "obs": obs,
        "actions": actions,
        "logprobs": old_logp,
        "advantages": torch.tensor([1.0, -1.0] * 32),  # move 0 beat the coach, move 1 didn't
        "returns": torch.full((64,), 5.0),
    }
    PPO.update(agent, opt, batch, clip=0.2, epochs=4, minibatch=16)
    with torch.no_grad():
        assert agent.dist(obs[:1]).probs[0, 0].item() > p0_before
        assert abs(agent.value(obs[:1]).item() - 5.0) < abs(v_before - 5.0)
