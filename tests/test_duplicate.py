"""The fair test: same tiles, every seat, and a range (ADR 0026)."""

import numpy as np
import pytest

from sgmj.agents.baselines import greedy_player, random_player
from sgmj.eval.duplicate import Hand, Scorecard, compare, play_deal, scorecard


def hands(*money: float) -> list[Hand]:
    return [Hand(m, won=m > 0, threw_winner=m < -5) for m in money]


@pytest.mark.parametrize("player", [random_player, greedy_player])
def test_identical_players_score_exactly_zero_on_every_deal(player) -> None:
    for seed in range(3):
        played = play_deal(player, player, seed)
        assert len(played) == 4
        assert sum(hand.money for hand in played) == 0
        assert sum(hand.won for hand in played) in (0, 1)


def test_the_challenger_sits_in_every_seat_on_the_same_tiles() -> None:
    seen = []

    def spy(seed: int):
        def act(observation, mask):
            seen.append(observation)
            return int(np.flatnonzero(mask)[-1])

        return act

    play_deal(spy, random_player, 7)
    # Its own wind (row 37) takes all four values, the round wind (row 38) only one
    winds = {int(np.argmax(grid[37])) for grid in seen}
    assert winds == {27, 28, 29, 30}
    assert len({int(np.argmax(grid[38])) for grid in seen}) == 1


def test_scorecard_uses_one_number_per_deal() -> None:
    card = scorecard([hands(8, 0, 0, 0), hands(-8, 0, 0, 0), hands(4, 4, 4, 4)])
    # Deal averages are 2, -2 and 4: mean 4/3, sample deviation sqrt(28/3)
    assert card.money == pytest.approx(4 / 3)
    assert card.margin == pytest.approx(1.96 * np.sqrt(28 / 3) / np.sqrt(3))
    assert card.deals == 3
    assert card.win_rate == 5 / 12
    assert card.throw_rate == 1 / 12


def test_one_deal_has_no_range() -> None:
    with pytest.raises(ValueError, match="2 deals"):
        scorecard([hands(1, 2, 3, 4)])


def test_the_number_of_workers_does_not_change_the_result() -> None:
    alone = compare(greedy_player, random_player, deals=4, workers=1)
    assert compare(greedy_player, random_player, deals=4, workers=2) == alone
    assert compare(greedy_player, random_player, deals=4, workers=1, first_seed=5) != alone


def test_greedy_makes_money_against_random() -> None:
    assert compare(greedy_player, random_player, deals=12, workers=1).money > 0


def test_a_close_match_needs_the_whole_range_inside_the_limit() -> None:
    def card(money: float, margin: float) -> Scorecard:
        return Scorecard(deals=2, money=money, margin=margin, win_rate=0, throw_rate=0)

    assert card(-0.2, 0.25).within(0.5)
    assert not card(-0.3, 0.25).within(0.5)
    assert not card(0.3, 0.25).within(0.5)
    assert not card(0.0, 2.0).within(0.5)  # too few hands to say
