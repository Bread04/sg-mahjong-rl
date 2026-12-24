"""One hand of Mahjong, played on rigged walls so every tile is known (ADR 0019, ADR 0022)."""

import re
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sgmj.env.game import Action, Game
from sgmj.env.scoring import Meld
from sgmj.env.tiles import counts_to_tiles, is_bonus, tile_name
from sgmj.env.wall import ALL_TILES, RESERVED_TILES, Wall

TILE = {tile_name(t): t for t in range(46)}
WIN, PASS = Action("win"), Action("pass")

# 13 tiles each, waiting for 1k or 4k
READY_EAST = "123b 555c EEE 23k 55b"  # 1 point: East is the round wind
READY_RED = "789b 666c RRR 23k 99c"  # 1 point: a dragon triplet
READY_NOTHING = "123b 555c 999k 23k 55b"  # 0 points


def tiles(text: str) -> list[int]:
    """'123b EE Wh F1' -> tile numbers. F is a flower and A an animal, as in `tile_name`."""
    found = []
    for ranks, suit, other in re.findall(r"(\d+)([bck])|(Wh|[ESWNRG]|[FA]\d)", text):
        found += [TILE[other]] if other else [TILE[rank + suit] for rank in ranks]
    return found


def tile(text: str) -> int:
    (only,) = tiles(text)
    return only


def do(kind: str, text: str) -> Action:
    return Action(kind, tile(text))  # type: ignore[arg-type]


def rig(hands: dict[int, str], draws: str = "", back: str = "", last: str = "", dealer: int = 0):
    """A game with chosen hands (topped up with spare tiles), next draws, and replacements.

    `last` is the last playable tile. Unused bonus tiles are parked in the last 15.
    """
    dealt = [tiles(hands.get(seat, "")) for seat in range(4)]
    spare = list(ALL_TILES)
    for t in [*sum(dealt, []), *tiles(draws), *tiles(back), *tiles(last)]:
        spare.remove(t)
    parked = [t for t in spare if is_bonus(t)]
    spare = [t for t in spare if not is_bonus(t)]
    np.random.default_rng(0).shuffle(spare)
    for seat, hand in enumerate(dealt):
        while len(hand) < (14 if seat == dealer else 13):
            hand.append(spare.pop())
    front = sum(dealt, []) + tiles(draws)
    while len(front) < 148 - RESERVED_TILES - len(tiles(last)):
        front.append(spare.pop())
    return Game(Wall(front + tiles(last) + parked + spare + tiles(back)[::-1]), dealer=dealer)


def started(hands: dict[int, str], draws: str = "", quiet: str = "NNNN", dealer: int = 0, **more):
    """A rigged game after one quiet round, so a win no longer counts as an opening win.

    The dealer acts next, holding the first tile of `draws`.
    """
    first, *others = re.findall(r"\d[bck]|N", quiet)
    hands = hands | {dealer: hands.get(dealer, "") + first}
    # The dealer's 14th tile must be the quiet one, so top the hand up to 14 around it.
    game = rig(hands, " ".join(others) + draws, dealer=dealer, **more)
    discard(game, first)
    for _ in others:
        discard_drawn(game)
    assert game.current == dealer
    return game


def options(game: Game) -> dict[int, list[Action]]:
    """What each player asked about the latest discard may do, without touching the game."""
    game = deepcopy(game)
    asked = {}
    while not game.done and PASS in game.legal_actions():
        asked[game.current] = game.legal_actions()
        game.step(PASS)
    return asked


def answer(game: Game, claims: dict[int, Action]) -> None:
    """Everyone asked passes, except the players in `claims`."""
    claims = dict(claims)
    while not game.done and PASS in game.legal_actions():
        game.step(claims.pop(game.current, PASS))
    assert not claims, "a claiming player was never asked"


def discard(game: Game, text: str, claims: dict[int, Action] | None = None) -> None:
    game.step(do("discard", text))
    answer(game, claims or {})


def discard_drawn(game: Game) -> None:
    discard(game, tile_name(game.wall.tiles[game.wall.front - 1]))


# --- Turns ---


@pytest.mark.parametrize("dealer", range(4))
def test_dealer_starts_with_14_tiles_and_must_act(dealer: int) -> None:
    game = Game(Wall.from_seed(1), dealer=dealer)
    assert game.current == dealer
    assert [h.sum() for h in game.hands] == [14 if s == dealer else 13 for s in range(4)]
    can_discard = {a.tile for a in game.legal_actions() if a.kind == "discard"}
    assert can_discard == set(counts_to_tiles(game.hands[dealer]))


def test_an_unclaimed_discard_passes_the_turn() -> None:
    game = started({}, draws="9b 8c")
    discard(game, "9b")
    assert game.current == 1
    assert game.discards[0][-1] == tile("9b")
    assert game.hands[1].sum() == 14
    assert do("discard", "8c") in game.legal_actions()


def test_illegal_actions_are_refused() -> None:
    game = started({}, draws="9b")
    for action in (PASS, do("discard", "N"), do("pong", "9b")):
        with pytest.raises(ValueError):
            game.step(action)


def test_a_hand_nobody_wins_is_a_draw() -> None:
    game = Game(Wall.from_seed(0))
    while not game.done:
        actions = game.legal_actions()
        game.step(PASS if PASS in actions else next(a for a in actions if a.kind == "discard"))
    assert game.winner is None
    assert game.wall.is_exhausted
    assert "win" not in {p.reason for p in game.payments}
    with pytest.raises(ValueError):
        game.step(PASS)


# --- Claiming a discard ---


def test_only_the_next_player_may_chow() -> None:
    game = started({1: "3467b", 2: "3467b"}, draws="5b")
    game.step(do("discard", "5b"))
    asked = options(game)
    chows = {a for a in asked[1] if a.kind == "chow"}
    assert chows == {do("chow", "3b"), do("chow", "4b"), do("chow", "5b")}  # the lowest tile
    assert not [a for a in asked.get(2, []) if a.kind == "chow"]


def test_after_a_chow_you_discard_without_drawing() -> None:
    game = started({1: "34b 9999c"}, draws="5b")  # four 9c, but a kong of your own needs a draw
    left = game.wall.remaining
    discard(game, "5b", {1: do("chow", "3b")})
    assert game.current == 1
    assert game.melds[1] == [Meld("chow", tile("3b"))]
    assert game.hands[1].sum() == 11
    assert game.wall.remaining == left
    assert tile("5b") not in game.discards[0]
    assert {a.kind for a in game.legal_actions()} == {"discard"}


def test_a_pong_beats_a_chow_and_skips_players() -> None:
    game = started({1: "34b", 2: "55b 9c"}, draws="5b")
    discard(game, "5b", {1: do("chow", "3b"), 2: do("pong", "5b")})
    assert game.current == 2
    assert game.melds[1] == []
    assert game.melds[2] == [Meld("pong", tile("5b"))]
    discard(game, "9c")
    assert game.current == 3


def test_a_win_beats_a_pong() -> None:
    game = started({1: "44k", 3: READY_EAST}, draws="4k")
    discard(game, "4k", {1: do("pong", "4k"), 3: WIN})
    assert game.done
    assert game.winner == 3
    assert game.receipt == {"round wind": 1}
    assert game.money == [-2, -1, -1, 4]


def test_two_winners_the_next_in_turn_order_wins() -> None:
    game = started({0: READY_EAST, 3: READY_RED}, draws="9b 4k")
    discard(game, "9b")
    discard(game, "4k", {0: WIN, 3: WIN})  # seat 1 discards, so seat 3 comes before seat 0
    assert game.winner == 3
    assert game.money == [-1, -2, -1, 4]


def test_thirteen_wonders_wins_ahead_of_turn_order() -> None:
    hands = {1: "123b 555c WhWh 234k 55b", 2: "19b 19c 199k ESWNRG"}
    game = started(hands, draws="Wh", quiet="8b 8b 8b 8b")
    discard(game, "Wh", {1: WIN, 2: WIN})
    assert game.winner == 2
    assert game.money == [-32, -32, 96, -32]


def test_a_hand_worth_nothing_may_not_win() -> None:
    game = started({1: READY_NOTHING}, draws="4k 4k")
    game.step(do("discard", "4k"))
    assert WIN not in options(game).get(1, [])
    answer(game, {})
    assert WIN in game.legal_actions()  # drawing it yourself adds the fully concealed point


# --- Sacred and missed discards ---


def test_a_missed_win_is_blocked_until_your_next_turn() -> None:
    game = started({2: READY_EAST}, draws="4k 4k 9b 4k")
    game.step(do("discard", "4k"))
    assert WIN in options(game)[2]
    answer(game, {})  # seat 2 passes
    game.step(do("discard", "4k"))
    assert WIN not in options(game).get(2, [])
    answer(game, {})
    discard(game, "9b")  # seat 2's own turn
    game.step(do("discard", "4k"))
    assert WIN in options(game)[2]


def test_your_own_discard_is_blocked_but_other_winning_tiles_are_not() -> None:
    game = started({2: READY_EAST}, draws="9b 9b 4k 4k 1k")
    discard(game, "9b")
    discard(game, "9b")
    discard(game, "4k")  # seat 2 throws away its own winning tile
    game.step(do("discard", "4k"))
    assert WIN not in options(game).get(2, [])
    answer(game, {})
    game.step(do("discard", "1k"))
    assert WIN in options(game)[2]


def test_a_missed_pong_is_blocked_too() -> None:
    game = started({2: "88b"}, draws="8b 8b")
    game.step(do("discard", "8b"))
    assert do("pong", "8b") in options(game)[2]
    answer(game, {})
    game.step(do("discard", "8b"))
    assert do("pong", "8b") not in options(game).get(2, [])


# --- Kongs ---


def test_a_concealed_kong_pays_4_each_and_draws_from_the_back() -> None:
    game = started({0: "5555c"}, draws="9b", back="1k")
    before = game.hands[0][tile("1k")]
    game.step(do("kong", "5c"))
    assert game.money == [12, -4, -4, -4]
    assert game.melds[0] == [Meld("kong", tile("5c"), concealed=True)]
    assert game.hands[0][tile("1k")] == before + 1
    assert game.current == 0
    assert PASS not in game.legal_actions()


def test_a_kong_from_a_discard_pays_2_each() -> None:
    game = started({2: "777c"}, draws="7c")
    discard(game, "7c", {2: do("kong", "7c")})
    assert game.money == [-2, -2, 6, -2]
    assert game.melds[2] == [Meld("kong", tile("7c"))]
    assert game.current == 2
    assert game.hands[2].sum() == 11


def about_to_add_a_kong() -> Game:
    """Seat 2 has ponged 7c and just drawn the fourth. Seat 3 is waiting for 4c or 7c."""
    hands = {2: "77c 9b", 3: "123b 56c EEE 234k 55b"}
    game = started(hands, draws="7c 1b 1b 1b 7c")
    discard(game, "7c", {2: do("pong", "7c")})
    discard(game, "9b")
    for _ in range(3):
        discard(game, "1b")
    assert game.current == 2
    game.step(do("kong", "7c"))
    return game


def test_a_kong_added_to_a_pong_pays_2_each() -> None:
    game = about_to_add_a_kong()
    answer(game, {})  # seat 3 could have robbed it
    assert game.money == [-2, -2, 6, -2]
    assert game.melds[2] == [Meld("kong", tile("7c"))]
    assert game.current == 2


def test_robbing_a_kong_cancels_its_payment() -> None:
    game = about_to_add_a_kong()
    answer(game, {3: WIN})
    assert game.winner == 3
    assert game.receipt == {"round wind": 1, "robbing the kong": 1}
    assert game.hands[2][tile("7c")] == 0  # the tile moved to the winner
    assert game.money == [-2, -2, -4, 8]  # seat 2 pays double, as if it had discarded the tile


def test_only_thirteen_wonders_can_rob_a_concealed_kong() -> None:
    hands = {0: "9999k", 1: "123b 555c EEE 78k 55b", 2: "19b 19c 1k ESWNRG WhWh"}
    game = started(hands, draws="6b", quiet="8b 8b 8b 8b")
    game.step(do("kong", "9k"))
    assert options(game) == {2: [WIN, PASS]}
    answer(game, {2: WIN})
    assert game.money == [-32, -32, 96, -32]


def test_two_kongs_in_a_row_then_a_win_is_a_limit_hand() -> None:
    game = started({0: "5555c 777c 123b 23k 5b"}, draws="5b", back="7c 4k")
    game.step(do("kong", "5c"))
    game.step(do("kong", "7c"))
    game.step(WIN)
    assert game.receipt == {"kong on kong": 5}


def test_kongs_by_two_different_players_are_not_in_a_row() -> None:
    game = started({0: "5555c", 1: "777c 123b EEE 23k 55b"}, draws="9b", back="7c 4k")
    game.step(do("kong", "5c"))
    discard(game, "7c", {1: do("kong", "7c")})
    game.step(WIN)
    assert game.receipt == {"round wind": 1, "replacement tile": 1}


# --- Flowers and animals ---


def test_a_drawn_bonus_tile_is_replaced_and_can_win_the_hand() -> None:
    game = started({1: READY_EAST}, draws="9b A1", back="4k")
    discard(game, "9b")
    assert game.bonus[1] == [tile("A1")]
    game.step(WIN)
    points = {"round wind": 1, "animals": 1, "replacement tile": 1, "fully concealed": 1}
    assert game.receipt == points
    assert game.money == [-16, 48, -16, -16]


def test_a_pair_of_animals_pays_at_once() -> None:
    game = started({}, draws="A1 9b 9b 9b A2")
    assert game.money == [0, 0, 0, 0]
    discard(game, tile_name(counts_to_tiles(game.hands[0])[0]))
    for _ in range(3):
        discard(game, "9b")
    assert game.money == [6, -2, -2, -2]


def test_a_pair_that_was_dealt_pays_double() -> None:
    game = rig({1: "A1 A2"})
    assert game.money == [-4, 12, -4, -4]


SEVEN_FLOWERS = "F1 F2 F3 F4 F5 F6 F7"


def test_drawing_all_eight_flowers_wins() -> None:
    game = started({1: SEVEN_FLOWERS}, draws="9b F8")
    discard(game, "9b")
    assert game.winner == 1
    assert game.receipt == {"eight flowers": 5}
    assert list(game.payments[-1].money) == [-32, 96, -32, -32]


def test_the_eighth_flower_is_robbed_from_whoever_draws_it() -> None:
    game = started({1: SEVEN_FLOWERS}, draws="F8")
    assert game.winner == 1
    assert list(game.payments[-1].money) == [-32, 64, -16, -16]


# --- What the game must tell the scoring ---


def test_dealer_can_win_with_the_dealt_hand() -> None:
    game = rig({0: "123b 555c EEE 234k 55b"})
    game.step(WIN)
    assert game.receipt == {"opening win": 5}


def test_winning_on_the_dealers_first_discard_is_an_opening_win() -> None:
    game = rig({0: "4k", 2: READY_EAST})
    discard(game, "4k", {2: WIN})
    assert game.receipt == {"opening win": 5}


def test_winning_on_your_first_draw_is_an_opening_win() -> None:
    game = rig({0: "N", 1: READY_EAST}, draws="4k")
    discard(game, "N")
    game.step(WIN)
    assert game.receipt == {"opening win": 5}


def test_winning_on_a_discard_before_your_first_draw_is_an_opening_win() -> None:
    game = rig({0: "N", 3: READY_EAST}, draws="4k")
    discard(game, "N")
    discard(game, "4k", {3: WIN})
    assert game.receipt == {"opening win": 5}


def test_a_claimed_set_ends_the_chance_of_an_opening_win() -> None:
    game = rig({0: "N", 1: "NN 4k", 3: READY_EAST})
    discard(game, "N", {1: do("pong", "N")})
    discard(game, "4k", {3: WIN})
    assert game.receipt == {"round wind": 1}


def test_winning_with_the_last_playable_tile() -> None:
    game = started({0: READY_EAST}, last="4k")
    while not game.wall.is_exhausted:
        discard_drawn(game)
    game.step(WIN)
    points = {"seat wind": 1, "round wind": 1, "last tile": 1, "fully concealed": 1}
    assert game.receipt == points


def test_the_last_tile_point_also_counts_when_that_tile_is_discarded() -> None:
    # Seat 1 is waiting for 1k or 4k, and seat 0 draws the last playable tile.
    for keep, points in (("4k", {"round wind": 1, "last tile": 1}), ("9b", {"round wind": 1})):
        game = started({0: "1k", 1: READY_EAST}, last=keep)
        while not game.wall.is_exhausted:
            discard_drawn(game)
        # Only the last tile itself earns the point, not another tile thrown on the last turn.
        discard(game, "4k" if keep == "4k" else "1k", {1: WIN})
        assert game.receipt == points


def test_seat_winds_follow_the_dealer() -> None:
    # Seat 2 deals, so it is East and seat 3 is South. In v1, seat 0 is always East.
    game = started({3: "123b 555c SSS 23k 55b"}, draws="4k", dealer=2)
    discard(game, "4k", {3: WIN})
    assert game.receipt == {"seat wind": 1}


def test_a_first_draw_win_counts_even_after_someone_else_claims_a_set() -> None:
    game = rig({0: "N", 1: "NN 9c", 3: READY_EAST}, draws="9b 4k")
    discard(game, "N", {1: do("pong", "N")})
    discard(game, "9c")
    discard(game, "9b")
    game.step(WIN)
    assert game.receipt == {"opening win": 5}


def test_a_player_whose_only_discard_was_claimed_has_still_discarded() -> None:
    game = rig({0: READY_EAST + "N", 1: "NN 9c"}, draws="9b 9b 4k")
    discard(game, "N", {1: do("pong", "N")})
    for text in ("9c", "9b", "9b"):
        discard(game, text)
    game.step(WIN)
    assert game.receipt == {"seat wind": 1, "round wind": 1, "fully concealed": 1}


# --- Dangerous discards (ADR 0023) ---


def showing_two_dragon_sets(draws: str) -> Game:
    """Seat 1 has ponged R and G, and is waiting for Wh or 5b. `draws` come next, from seat 0."""
    game = started({1: "RR GG WhWh 234k 55b 9c 9c"}, draws="R 1c 1c G 1c 1c" + draws)
    for dragon in ("R", "G"):
        discard(game, dragon, {1: do("pong", dragon)})
        for text in ("9c", "1c", "1c"):
            discard(game, text)
    return game


def test_throwing_the_winning_tile_into_a_clear_big_hand_pays_for_everyone() -> None:
    game = showing_two_dragon_sets("Wh")
    discard(game, "Wh", {1: WIN})
    assert game.money == [-64, 64, 0, 0]


def test_a_hand_that_is_not_clearly_big_is_paid_the_normal_way() -> None:
    game = showing_two_dragon_sets("5b")
    discard(game, "5b", {1: WIN})
    assert game.receipt == {"dragon triplets": 2, "three lesser scholars": 1}
    assert game.money == [-8, 16, -4, -4]


def test_everyone_pays_a_self_drawn_win_however_big_it_looks() -> None:
    game = showing_two_dragon_sets("2c Wh")
    discard(game, "2c")
    game.step(WIN)
    assert game.money == [-32, 96, -32, -32]


def draw_until(game: Game, left: int) -> int:
    """Play quietly until `left` playable tiles remain. Returns the seat about to discard."""
    while game.wall.remaining - RESERVED_TILES > left:
        discard_drawn(game)
    return game.current


SPARE = " 8c 8c 8c 8c 6c 6c 6c"  # drawn after the tile we care about


@pytest.mark.parametrize(("left", "pays_for_all"), [(4, True), (5, False)])
def test_a_fresh_winning_tile_near_the_end(left: int, pays_for_all: bool) -> None:
    hands = {1: READY_EAST, 2: "444k"}  # seat 2 hides the other three, so 4k is never seen
    game = started(hands, last="4k" + SPARE[: 3 * left])
    thrower = draw_until(game, left)
    discard(game, "4k", {1: WIN})
    expected = [0 if pays_for_all else -1] * 4
    expected[1], expected[thrower] = 4, -4 if pays_for_all else -2
    assert game.money == expected


@pytest.mark.parametrize(
    ("claim", "is_fresh"), [(None, False), (do("pong", "4k"), False), (do("chow", "4k"), True)]
)
def test_what_makes_a_tile_fresh(claim: Action | None, is_fresh: bool) -> None:
    # Seat 0 throws a 4k early: nobody takes it, or seat 1 pongs or chows it.
    hands = {1: "44k 56k 9c", 3: READY_EAST}
    left = 2 if claim is None else 1  # a claim shifts the turns, and seat 3 mustn't draw the 4k
    game = started(hands, draws="4k", last="4k 8c 8c"[: 2 + 3 * left])
    if claim is None:
        discard(game, "4k")
    else:
        discard(game, "4k", {1: claim})
        discard(game, "9c")
    thrower = draw_until(game, left)
    discard(game, "4k", {3: WIN})
    expected = [0 if is_fresh else -1] * 4
    expected[3], expected[thrower] = 4, -4 if is_fresh else -2
    assert game.money == expected


@pytest.mark.parametrize(("left", "pays_for_all"), [(6, True), (7, False)])
def test_a_fresh_kong_near_the_end(left: int, pays_for_all: bool) -> None:
    game = started({0: "777c 123b EEE 23k 55b"}, last="7c" + SPARE[: 3 * left], back="4k")
    thrower = draw_until(game, left)
    discard(game, "7c", {0: do("kong", "7c")})
    expected = [0 if pays_for_all else -2] * 4
    expected[0], expected[thrower] = 6, -6 if pays_for_all else -2
    assert game.money == expected
    game.step(WIN)  # on the replacement tile: self-drawn, so everyone pays the win
    assert len({game.payments[-1].money[seat] for seat in (1, 2, 3)}) == 1


def test_thirteen_wonders_is_always_paid_by_everyone() -> None:
    hands = {1: "19b 19c 199k ESWNRG", 2: "WhWhWh"}
    game = started(hands, quiet="8b 8b 8b 8b", last="Wh")
    draw_until(game, 0)
    discard(game, "Wh", {1: WIN})
    assert game.money == [-32, 96, -32, -32]


# --- Always true, whatever the players do ---


def play_randomly(seed: int, dealer: int, check: bool = False) -> tuple[Game, list[Action]]:
    game, rng, history = Game(Wall.from_seed(seed), dealer=dealer), np.random.default_rng(seed), []
    while not game.done:
        actions = game.legal_actions()
        history.append(actions[rng.integers(len(actions))])
        game.step(history[-1])
        if check:
            assert sum(game.money) == 0
    return game, history


@settings(max_examples=50, deadline=None)
@given(st.integers(0, 2**32 - 1), st.integers(0, 3))
def test_random_games_end_with_every_tile_and_dollar_accounted_for(seed: int, dealer: int) -> None:
    game, history = play_randomly(seed, dealer, check=True)
    assert game.money == [sum(p.money[seat] for p in game.payments) for seat in range(4)]
    turns = [p.turn for p in game.payments]
    assert turns == sorted(turns)

    # The winner ends up holding the winning tile, so this is true after a win too.
    seen = Counter(game.wall.tiles[game.wall.front : game.wall.back])
    for seat in range(4):
        seen.update(counts_to_tiles(game.hands[seat]))
        seen.update(game.bonus[seat] + game.discards[seat])
        for meld in game.melds[seat]:
            steps = {"chow": (0, 1, 2), "pong": (0, 0, 0), "kong": (0, 0, 0, 0)}[meld.kind]
            seen.update(meld.tile + step for step in steps)
    assert seen == Counter(ALL_TILES)

    replay = Game(Wall.from_seed(seed), dealer=dealer)
    for action in history:
        replay.step(action)
    assert replay.payments == game.payments


def test_who_threw_the_winning_tile() -> None:
    game = started({1: READY_EAST}, draws="1k")
    assert game.thrower is None
    discard(game, "1k", {1: WIN})
    assert (game.winner, game.thrower) == (1, 0)

    robbed = about_to_add_a_kong()
    answer(robbed, {3: WIN})
    assert robbed.thrower == 2  # a robbed kong counts as a throw (ADR 0023)

    zimo = started({0: READY_EAST}, draws="1k")
    zimo.step(WIN)
    assert (zimo.winner, zimo.thrower) == (0, None)
