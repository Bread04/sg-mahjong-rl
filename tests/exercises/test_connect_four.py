"""Tests for Exercise 5. Skipped where the rl extra isn't installed (CI never installs it)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pettingzoo")

from exercises.rl_basics import connect_four as C4  # noqa: E402

pytestmark = pytest.mark.exercise


def _always(column: int) -> C4.Opponent:
    return lambda obs, mask: column


def test_losing_on_the_opponents_reply_gives_minus_one_to_the_agents_last_move() -> None:
    # The opponent stacks column 0 and the agent never blocks it.
    table = C4.Table(_always(0))
    table.reset(agent_first=True)
    assert [table.step(a) for a in (1, 2, 1, 2)] == [(0, False), (0, False), (0, False), (-1, True)]


def test_winning_gives_plus_one() -> None:
    table = C4.Table(_always(0))
    table.reset(agent_first=True)
    assert [table.step(3) for _ in range(4)] == [(0, False), (0, False), (0, False), (1, True)]


def test_full_board_with_no_winner_gives_zero() -> None:
    table = C4.Table(_always(0))
    table.reset(agent_first=True)
    # A drawn board with only the top right square empty.
    board = [(c // 2 + r) % 2 + 1 for r in range(6) for c in range(7)]
    board[6] = 0
    table.env.board = board
    assert table.step(6) == (0, True)


def test_playing_a_full_column_loses_and_the_mask_warned_about_it() -> None:
    table = C4.Table(_always(3))
    table.reset(agent_first=True)
    for _ in range(3):
        table.step(3)
    _, mask = table.observe()
    assert mask.tolist() == [True, True, True, False, True, True, True]
    assert table.step(3) == (-1, True)


@pytest.mark.parametrize("agent_first", [True, False])
def test_the_agent_always_sees_its_own_pieces_first(agent_first: bool) -> None:
    table = C4.Table(_always(0))
    table.reset(agent_first=agent_first)
    table.step(3)
    obs, _ = table.observe()
    mine, theirs = obs.reshape(6, 7, 2).transpose(2, 0, 1)
    assert mine.sum() == mine[5, 3] == 1
    assert theirs.sum() == theirs[:, 0].sum() == (1 if agent_first else 2)


def test_random_opponent_only_plays_legal_columns() -> None:
    opponent = C4.random_opponent(np.random.default_rng(0))
    mask = np.array([False, True, False, False, True, False, False])
    assert {opponent(np.zeros(84), mask) for _ in range(100)} == {1, 4}


def test_evaluation_counts_every_game_and_a_masked_agent_never_plays_illegally() -> None:
    torch.manual_seed(0)
    result = C4.evaluate(C4.Agent(84, 7), use_mask=True, games=40, seed=0)
    assert result["win"] + result["draw"] + result["loss"] == 40
    assert result["illegal"] == 0


def test_wilson_interval() -> None:
    low, high = C4.wilson(90, 100)  # published worked value: 0.826 to 0.945
    assert (low, high) == pytest.approx((0.826, 0.945), abs=1e-3)
    assert C4.wilson(100, 100)[0] < 1.0  # 100 out of 100 still isn't certainty
