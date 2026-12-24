from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from sgmj.env.scoring import (
    Meld,
    Win,
    bonus_payment,
    collect_from_all,
    score,
    shows_big_hand,
    total_points,
    win_payments,
)
from sgmj.env.tiles import tiles_to_counts

E, S, W, N, R, G, WH = range(27, 34)
CAT, RAT, ROOSTER, CENTIPEDE = range(42, 46)


def win(tiles: list[int], winning_tile: int, **kwargs: Any) -> Win:
    """South's win on a discard in the East round, unless told otherwise."""
    defaults = {"seat_wind": S, "round_wind": E, "self_drawn": False}
    return Win(tiles_to_counts(tiles), winning_tile, **(defaults | kwargs))


# 1b2b3b 4c5c6c 7c8c9c 2k3k4k + 5b5b, won on 4k (waiting for 1k and 4k)
SEQUENCES = [0, 1, 2, 12, 13, 14, 15, 16, 17, 19, 20, 21, 4, 4]
# 1b1b1b 5c5c5c 9k9k9k 2k2k2k + 5b5b
TRIPLETS = [0, 0, 0, 13, 13, 13, 26, 26, 26, 19, 19, 19, 4, 4]
# 1b2b3b 5c5c5c 9k9k9k 2k3k4k + 5b5b: worth nothing by itself
PLAIN = [0, 1, 2, 13, 13, 13, 26, 26, 26, 19, 20, 21, 4, 4]
PONG_9K = Meld("pong", 26)
OPEN_PLAIN: dict[str, Any] = {"tiles": [0, 1, 2, 13, 13, 13, 19, 20, 21, 4, 4], "melds": (PONG_9K,)}


@pytest.mark.parametrize(
    ("case", "receipt"),
    [
        (win(PLAIN, 0), {}),
        # Sequence hand (page 13)
        (win(SEQUENCES, 21), {"sequence hand": 4}),
        (win(SEQUENCES, 21, bonus=(CAT,)), {"lesser sequence hand": 1, "animals": 1}),
        (win(SEQUENCES, 13), {}),  # 4c_6c waits for one tile only
        (win(SEQUENCES, 13, self_drawn=True), {"sequence hand": 4, "fully concealed": 1}),
        (win([*SEQUENCES[:12], W, W], 21), {"sequence hand": 4}),  # a pair of worthless winds
        (win([*SEQUENCES[:12], S, S], 21), {}),  # seat wind pair
        (win([*SEQUENCES[:12], R, R], 21), {}),
        # The pair 1b1b must not break 1b2b3b, which it does in v1
        (win([*SEQUENCES[:12], 0, 0], 21), {"sequence hand": 4}),
        # Triplets
        (win(TRIPLETS, 0), {"all triplets": 2}),
        (win(TRIPLETS, 0, self_drawn=True), {"hidden treasure": 5}),
        # Dragons and winds (pages 5 and 6)
        (win([0, 1, 2, R, R, R, 26, 26, 26, 19, 20, 21, 4, 4], 0), {"dragon triplets": 1}),
        (win([0, 1, 2, S, S, S, 26, 26, 26, 19, 20, 21, 4, 4], 0), {"seat wind": 1}),
        (win([0, 1, 2, E, E, E, 26, 26, 26, 19, 20, 21, 4, 4], 0), {"round wind": 1}),
        (
            win([0, 1, 2, E, E, E, 26, 26, 26, 19, 20, 21, 4, 4], 0, seat_wind=E),
            {"seat wind": 1, "round wind": 1},
        ),
        (win([0, 1, 2, W, W, W, 26, 26, 26, 19, 20, 21, 4, 4], 0), {}),
        (
            win([0, 1, 2, R, R, R, G, G, G, 19, 20, 21, WH, WH], 0),
            {"dragon triplets": 2, "three lesser scholars": 1},
        ),
        (
            win([0, 1, 2, E, E, E, S, S, S, W, W, W, N, N], 0),
            {"seat wind": 1, "round wind": 1, "four lesser blessings": 2, "half flush": 2},
        ),
        # Suits
        (win([0, 1, 2, 2, 3, 4, 6, 6, 6, 8, 8, 8, W, W], 0), {"half flush": 2}),
        (win([0, 1, 2, 2, 3, 4, 6, 6, 6, 8, 8, 8, 5, 5], 0), {"full flush": 4}),
        (win([1, 2, 3, 1, 2, 3, 5, 5, 5, 7, 7, 7, G, G], 1), {"pure green": 4}),
        (
            win([0, 0, 0, 17, 17, 17, 18, 18, 18, W, W, W, N, N], 0),
            {"all triplets": 2, "mixed terminals": 2},
        ),
        # Bonus tiles: 36 and 37 are South's flowers
        (win(PLAIN, 0, bonus=(34, 35)), {}),
        (win(PLAIN, 0, bonus=(36, 37)), {"own flowers": 2}),
        (win(PLAIN, 0, bonus=(34, 36, 38, 40)), {"own flowers": 1, "full flower group": 1}),
        (win(PLAIN, 0, bonus=(CAT, RAT, ROOSTER)), {"animals": 3}),
        (win(PLAIN, 0, bonus=(CAT, RAT, ROOSTER, CENTIPEDE)), {"animals": 5}),
        # How it was won
        (win(PLAIN, 0, self_drawn=True), {"fully concealed": 1}),
        (win(**OPEN_PLAIN, winning_tile=0, self_drawn=True), {}),
        (win(PLAIN, 0, last_tile=True), {"last tile": 1}),
        (win(PLAIN, 0, robbed_kong=True), {"robbing the kong": 1}),
        (
            win(**OPEN_PLAIN, winning_tile=0, self_drawn=True, replacement="flower"),
            {"replacement tile": 1},
        ),
        (  # page 16: a replacement that is also the last tile scores only once
            win(**OPEN_PLAIN, winning_tile=0, self_drawn=True, replacement="kong", last_tile=True),
            {"replacement tile": 1},
        ),
        # Limit hands
        (win([0, 8, 9, 17, 18, 26, E, S, W, N, R, G, WH, WH], WH), {"thirteen wonders": 5}),
        (win([R] * 3 + [G] * 3 + [WH] * 3 + [0, 1, 2, 4, 4], 0), {"three great scholars": 5}),
        (
            win([E] * 3 + [S] * 3 + [W] * 3 + [N] * 3 + [4, 4], 4),
            {"four great blessings": 5},
        ),
        (win([E] * 3 + [W] * 3 + [R] * 3 + [G] * 3 + [N, N], N), {"all honors": 5}),
        (win([0] * 3 + [8] * 3 + [9] * 3 + [17] * 3 + [18, 18], 0), {"pure terminals": 5}),
        (win([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 4], 4), {"nine gates": 5}),
        (win(PLAIN, 0, opening=True), {"opening win": 5}),
        (
            win(**OPEN_PLAIN, winning_tile=0, self_drawn=True, replacement="kong on kong"),
            {"kong on kong": 5},
        ),
        (
            win([4, 4], 4, melds=tuple(Meld("kong", t) for t in (0, 13, 26, 19))),
            {"four kongs": 5},
        ),
    ],
)
def test_receipts(case: Win, receipt: dict[str, int]) -> None:
    assert score(case) == receipt


def test_nine_gates_needs_the_right_13_tiles_before_winning() -> None:
    tiles = [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 4]
    assert "nine gates" not in score(win(tiles, 0))  # held 5b5b and only two 1b


def test_concealed_kong_keeps_the_hand_concealed() -> None:
    hidden = [0, 1, 2, 13, 13, 13, 19, 20, 21, 4, 4]
    closed = win(hidden, 0, self_drawn=True, melds=(Meld("kong", 26, concealed=True),))
    opened = win(hidden, 0, self_drawn=True, melds=(Meld("kong", 26),))
    assert score(closed) == {"fully concealed": 1}
    assert score(opened) == {}


def test_four_exposed_sequences_are_not_a_sequence_hand() -> None:
    # Page 13: waiting on the pair with everything else on the table doesn't count, even self-drawn.
    melds = tuple(Meld("chow", t) for t in (0, 12, 15, 19))
    assert score(win([4, 4], 4, melds=melds, self_drawn=True)) == {}


def test_the_best_split_is_used() -> None:
    # 1b1b1b2b2b2b3b3b3b is three triplets, or three sequences that complete a sequence hand.
    tiles = [0, 0, 0, 1, 1, 1, 2, 2, 2, 19, 20, 21, 13, 13]
    assert score(win(tiles, 21)) == {"sequence hand": 4}


def test_a_hand_that_has_not_won_is_an_error() -> None:
    with pytest.raises(ValueError):
        score(win([*PLAIN[:13], 8], 8))


def test_points_stop_at_the_limit() -> None:
    assert total_points({"full flush": 4, "sequence hand": 4}) == 5
    assert total_points({}) == 0


# Page 4: payment per loser for 1 to 5 points
@pytest.mark.parametrize(("points", "unit"), [(1, 1), (2, 2), (3, 4), (4, 8), (5, 16)])
def test_win_payments_match_the_rules_table(points: int, unit: int) -> None:
    assert win_payments(points, winner=0, discarder=2) == [4 * unit, -unit, -2 * unit, -unit]
    assert win_payments(points, winner=0, discarder=None) == [6 * unit] + [-2 * unit] * 3


def test_thirteen_wonders_makes_everyone_pay_double() -> None:
    assert win_payments(5, winner=1, discarder=2, wonders=True) == [-32, 96, -32, -32]


@pytest.mark.parametrize("points", [0, 6])
def test_impossible_points_are_an_error(points: int) -> None:
    with pytest.raises(ValueError):
        win_payments(points, winner=0, discarder=1)


def test_the_winner_cannot_discard_to_themselves() -> None:
    with pytest.raises(ValueError):
        win_payments(1, winner=0, discarder=0)


@pytest.mark.parametrize(
    ("before", "after", "dealt", "each_pays"),
    [
        ((), (CAT, RAT), True, 4),
        ((CAT,), (CAT, RAT), False, 2),
        ((), (CAT, ROOSTER), True, 0),
        ((ROOSTER,), (ROOSTER, CENTIPEDE), False, 2),
        ((CAT, RAT, ROOSTER), (CAT, RAT, ROOSTER, CENTIPEDE), False, 2 + 4),
        ((), (CAT, RAT, ROOSTER, CENTIPEDE), True, 4 + 4 + 4),  # page 7, note 1.4
        ((36,), (36, 37), False, 2),  # South's own two flowers
        ((), (36, 37), True, 4),
        ((34,), (34, 35), False, 0),  # East's flowers do nothing for South
        ((34, 36, 38), (34, 36, 38, 40), False, 4),  # a full colour
        ((CAT, RAT), (CAT, RAT, 34), False, 0),  # already paid
    ],
)
def test_bonus_payment(
    before: tuple[int, ...], after: tuple[int, ...], dealt: bool, each_pays: int
) -> None:
    assert bonus_payment(before, after, seat_wind=S, dealt=dealt) == each_pays


@given(st.integers(0, 3), st.integers(0, 12))
def test_collecting_is_zero_sum(seat: int, amount: int) -> None:
    money = collect_from_all(seat, amount)
    assert sum(money) == 0
    assert money[seat] == 3 * amount


@pytest.mark.parametrize("shift", [0, 9, 18])
def test_the_suit_does_not_matter(shift: int) -> None:
    tiles = [(t + shift) % 27 for t in SEQUENCES]
    assert score(win(tiles, (21 + shift) % 27)) == {"sequence hand": 4}


def shown(hidden: list[int], winning_tile: int, *melds: Meld, **kwargs: Any) -> bool:
    return shows_big_hand(win(hidden, winning_tile, melds=melds, **kwargs))


def pongs(*tiles: int) -> tuple[Meld, ...]:
    return tuple(Meld("pong", t) for t in tiles)


@pytest.mark.parametrize(
    ("case", "big"),
    [
        # Certain points: 4 is enough. `win` is South in the East round.
        (shown([0, 1, 2, 19, 20, 21, 4, 4], 0, *pongs(R, S), bonus=(36, 37)), True),
        (shown([0, 1, 2, 19, 20, 21, 4, 4], 0, *pongs(R, S), bonus=(36,)), False),
        (shown([0, 1, 2, 19, 20, 21, 4, 4], 0, *pongs(R, W), bonus=(36, 37)), False),  # W: nothing
        (shown(PLAIN, 0, bonus=(CAT, RAT, ROOSTER, CENTIPEDE)), True),
        (shown(PLAIN, 0, bonus=(36, CAT)), False),
        # A dragon set still hidden in the hand isn't showing
        (shown([R, R, R, 0, 1, 2, 19, 20, 21, 4, 4], 0, *pongs(S), bonus=(36, 37)), False),
        # Dragons and winds
        (shown([WH, WH, WH, 0, 1, 2, 4, 4], WH, *pongs(R, G)), True),
        (shown([WH, WH, 0, 1, 2, 19, 20, 21], WH, *pongs(R, G)), True),  # as the pair
        (shown([WH, WH, WH, 0, 1, 2, 4, 4], 0, *pongs(R, G)), False),  # the dragon was hidden
        (shown([0, 1, 2, 4, 4], 0, *pongs(R, G, WH)), True),  # a limit hand is on the table
        (shown([4, 4], 4, *(Meld("kong", t) for t in (0, 10, 20, W))), True),  # four kongs
        (shown([N, N, 0, 1, 2], N, *pongs(E, S, W)), True),
        (shown([4, 4, 0, 1, 2], 0, *pongs(W, N, S)), False),
        # One suit: 3 sets showing, and the whole hand must match
        (shown([1, 2, 3, 4, 4], 1, *pongs(0, 6, 8)), True),
        (shown([1, 2, 3, W, W], 1, *pongs(0, 6, 8)), False),  # only a half flush
        (shown([1, 2, 3, 3, 4, 5, 4, 4], 1, *pongs(0, 8)), False),  # only 2 sets showing
        # All honors, all green, all 1s and 9s
        (shown([G, G, G, R, R], R, *pongs(E, W, N)), True),
        (shown([1, 2, 3, 7, 7], 1, *pongs(5, G), Meld("chow", 1)), True),
        (shown([8, 8, 8, 9, 9], 9, *pongs(0, 17, 26)), True),
        (shown([8, 8, 8, W, W], 8, *pongs(0, 17, 26)), False),
    ],
)
def test_when_the_table_clearly_shows_a_big_hand(case: bool, big: bool) -> None:
    assert case is big


def test_one_player_can_pay_for_everyone() -> None:
    assert win_payments(3, winner=1, discarder=0, pays_for_all=True) == [-16, 16, 0, 0]
