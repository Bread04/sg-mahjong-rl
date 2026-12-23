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


def test_winning_moves_agree_with_the_real_game() -> None:
    # On random boards, try every legal column in a second copy of the game and see which ones win.
    rng = np.random.default_rng(0)
    table, trial = C4.Table(_always(0)), C4.raw_env()
    found = 0
    for _ in range(25):
        table.env.reset()
        moves: list[int] = []
        while not table.env.terminations["player_0"]:
            obs, mask = table.observe()
            truth = []
            for column in np.flatnonzero(mask).tolist():
                trial.reset()
                for move in [*moves, column]:
                    trial.step(move)
                if trial.terminations["player_0"] and any(trial.rewards.values()):
                    truth.append(column)
            assert C4.winning_moves(obs, mask) == truth
            found += len(truth)
            moves.append(int(rng.choice(np.flatnonzero(mask))))
            table.env.step(moves[-1])
    assert found > 25  # the boards really did contain wins


def test_attacker_takes_a_win_and_otherwise_plays_any_legal_column() -> None:
    attacker = C4.attacker(np.random.default_rng(0))
    table = C4.Table(attacker)
    table.reset(agent_first=True)
    table.env.board = [0] * 35 + [2, 2, 2, 0, 1, 1, 0]  # the attacker (2) can win at column 3
    assert table.step(4) == (-1, True)
    mask = np.array([False, True, False, False, True, False, False])
    assert {attacker(np.zeros(84, np.float32), mask) for _ in range(100)} == {1, 4}


def test_builder_extends_its_longest_open_line_and_takes_wins() -> None:
    builder = C4.builder(np.random.default_rng(0))

    def choices(bottom_row: list[int]) -> set[int]:
        table = C4.Table(builder)
        table.reset(agent_first=True)
        table.env.board = [0] * 35 + bottom_row  # 1 = the builder, to move
        return {builder(*table.observe()) for _ in range(50)}

    assert choices([0, 1, 1, 1, 2, 0, 0]) == {0}  # takes the win
    assert choices([0, 0, 1, 1, 0, 0, 2]) == {0, 1, 4, 5}  # two become three, with room for four
    assert choices([1, 1, 2, 0, 0, 0, 0]) != {2}  # a row the other player cut off is worth nothing


@pytest.mark.parametrize(("blocks", "result"), [(True, "win"), (False, "loss")])
def test_evaluation_counts_threats_and_blocks(blocks: bool, result: str) -> None:
    class Stacker(C4.Agent):
        """Stacks column 1. If `blocks`, it plays column 0 once the opponent has three there."""

        def dist(self, obs, mask=None):  # type: ignore[no-untyped-def]
            theirs = obs.reshape(6, 7, 2)[:, 0]
            danger = theirs[:, 1].sum() == 3 and theirs[:, 0].sum() == 0
            return torch.distributions.Categorical(
                probs=torch.eye(7)[0 if blocks and danger else 1]
            )

    # Game 1: the agent goes first and wins the race. Game 2: it goes second and faces one threat.
    counts = C4.evaluate(Stacker(84, 7), True, games=2, seed=0, make_opponent=lambda _: _always(0))
    assert (counts["threat"], counts["block"]) == (1, int(blocks))
    assert counts[result] == (2 if blocks else 1)


def test_evaluation_counts_every_game_and_a_masked_agent_never_plays_illegally() -> None:
    torch.manual_seed(0)
    result = C4.evaluate(C4.Agent(84, 7), use_mask=True, games=40, seed=0)
    assert result["win"] + result["draw"] + result["loss"] == 40
    assert result["illegal"] == 0


def test_wilson_interval() -> None:
    low, high = C4.wilson(90, 100)  # published worked value: 0.826 to 0.945
    assert (low, high) == pytest.approx((0.826, 0.945), abs=1e-3)
    assert C4.wilson(100, 100)[0] < 1.0  # 100 out of 100 still isn't certainty
