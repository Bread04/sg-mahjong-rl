"""What the AI sees, its numbered actions and its reward (ADR 0025)."""

from copy import deepcopy

import numpy as np
import pytest
from pettingzoo.test import api_test, seed_test

from sgmj.env.game import PASS, WIN, Action, Game
from sgmj.env.obs import observe
from sgmj.env.pz_env import NUM_ACTIONS, MahjongEnv, action_number
from sgmj.env.tiles import is_bonus
from sgmj.env.wall import Wall
from tests.test_game import about_to_add_a_kong, discard, do, rig, started, tile, tiles

# The first row of each fact in the grid
HAND, OFFER, ROB, DISCARDS, CHOWS, PONGS, HIDDEN_KONGS = 0, 1, 4, 5, 9, 13, 17
OWN_FLOWERS, GROUP_1, GROUP_2, ANIMALS, SEAT_WIND, ROUND_WIND, LEFT = 21, 25, 29, 33, 37, 38, 39


def marked(row: np.ndarray) -> dict[int, float]:
    """The columns of a row that aren't zero."""
    return {int(t): float(row[t]) for t in np.flatnonzero(row)}


def counts(text: str) -> dict[int, float]:
    held = tiles(text)
    return {t: float(held.count(t)) for t in held}


def random_positions(seed: int, every: int = 7):
    """A hand of random moves, stopping at every few decisions."""
    rng = np.random.default_rng(seed)
    game = Game(Wall.from_seed(seed), dealer=seed % 4)
    step = 0
    while not game.done:
        if step % every == 0:
            yield game
        actions = game.legal_actions()
        game.step(actions[rng.integers(len(actions))])
        step += 1


# --- The grid ---


def test_my_hand_and_an_offered_tile() -> None:
    game = started({1: "46b"}, draws="5b")
    game.step(do("discard", "5b"))
    assert game.current == 1
    grid = observe(game, 1)
    assert grid.shape == (40, 34)
    assert marked(grid[HAND]) == {t: float(n) for t, n in enumerate(game.hands[1]) if n}
    # Rows are next, opposite, previous. Seat 0 plays just before seat 1.
    assert [marked(grid[OFFER + i]) for i in range(3)] == [{}, {}, counts("5b")]
    assert not grid[ROB].any()


def test_nothing_is_on_offer_on_your_own_turn() -> None:
    game = started({}, draws="9b 8c")
    discard(game, "9b")
    assert game.offer is None
    assert not observe(game, 1)[OFFER : ROB + 1].any()


def test_discards_and_sets_are_seen_from_each_seat() -> None:
    game = started({2: "RR"}, draws="R")
    discard(game, "R", {2: do("pong", "R")})
    for seat in range(4):
        grid = observe(game, seat)
        for other in range(4):
            row = (other - seat) % 4
            thrown = game.discards[other]
            assert marked(grid[DISCARDS + row]) == {t: thrown.count(t) for t in thrown}
            assert marked(grid[PONGS + row]) == (counts("RRR") if other == 2 else {})
            assert not grid[CHOWS + row].any()


def test_a_chow_shows_its_three_tiles() -> None:
    game = started({1: "46b"}, draws="5b")
    discard(game, "5b", {1: do("chow", "4b")})
    assert marked(observe(game, 1)[CHOWS]) == counts("456b")
    assert marked(observe(game, 0)[CHOWS + 1]) == counts("456b")


def test_a_concealed_kong_has_its_own_row() -> None:
    game = started({0: "RRR"}, draws="R")
    game.step(do("kong", "R"))
    grid = observe(game, 3)
    assert marked(grid[HIDDEN_KONGS + 1]) == counts("RRRR")
    assert not grid[PONGS + 1].any()


def test_an_open_kong_shows_four_tiles() -> None:
    game = started({2: "RRR"}, draws="R")
    discard(game, "R", {2: do("kong", "R")})
    assert marked(observe(game, 0)[PONGS + 2]) == counts("RRRR")


def test_repeated_discards_and_the_round_wind() -> None:
    game = Game(Wall.from_seed(3), round_wind=tile("W"))
    game.discards[1] += tiles("9b E 9b")
    grid = observe(game, 0)
    assert marked(grid[DISCARDS + 1]) == counts("99b E")
    assert marked(grid[ROUND_WIND]) == counts("W")


def test_a_kong_you_can_rob_is_flagged() -> None:
    game = about_to_add_a_kong()
    assert game.current == 3
    grid = observe(game, 3)
    assert (grid[ROB] == 1).all()
    assert marked(grid[OFFER + 2]) == counts("7c")  # seat 2 plays just before seat 3


def test_bonus_tiles_winds_and_tiles_left() -> None:
    game = rig({0: "F1 F2 F3 A1 A2", 2: "F5"}, back="1b 2b 3b 4b 5b 6b")
    # Seat 0 (East) owns F1 and F2, seat 2 (West) owns F5. F1, F3 and F5 are one group.
    held = {0: (2, 2, 1, 2), 2: (1, 1, 0, 0)}
    for seat in range(4):
        grid = observe(game, seat)
        for other in range(4):
            rows = [
                first + (other - seat) % 4 for first in (OWN_FLOWERS, GROUP_1, GROUP_2, ANIMALS)
            ]
            expected = held.get(other, (0, 0, 0, 0))
            assert [set(grid[row]) for row in rows] == [{float(n)} for n in expected]
        assert marked(grid[SEAT_WIND]) == counts("ESWN"[seat])
        assert marked(grid[ROUND_WIND]) == counts("E")
        assert set(grid[LEFT]) == {np.float32((148 - 53 - 6 - 15) / 133)}


@pytest.mark.parametrize("seed", range(12))
def test_hidden_tiles_never_change_what_you_see(seed: int) -> None:
    """Swap every tile this player can't see. The grid and the legal moves must stay the same."""
    rng = np.random.default_rng(seed)
    for game in random_positions(seed):
        me = game.current
        other = deepcopy(game)
        wall = other.wall
        spots = [i for i in range(wall.front, wall.back) if not is_bonus(wall.tiles[i])]
        rivals = [seat for seat in range(4) if seat != me]
        pool = [wall.tiles[i] for i in spots]
        for seat in rivals:
            pool += [t for t in range(34) for _ in range(game.hands[seat][t])]
        pool = rng.permutation(pool).tolist()
        for i in spots:
            wall.tiles[i] = pool.pop()
        for seat in rivals:
            size = int(game.hands[seat].sum())
            other.hands[seat] = np.bincount([pool.pop() for _ in range(size)], minlength=34).astype(
                np.int8
            )
        assert not pool
        assert np.array_equal(observe(game, me), observe(other, me))
        assert game.legal_actions() == other.legal_actions()


def test_earlier_answers_are_not_shown() -> None:
    game = started({1: "46b", 2: "55b"}, draws="5b")
    game.step(do("discard", "5b"))
    seen = []
    for answer in game.legal_actions():
        other = deepcopy(game)
        other.step(answer)
        assert other.current == 2
        seen.append(observe(other, 2))
    assert len(seen) > 1
    assert all(np.array_equal(grid, seen[0]) for grid in seen)


# --- The actions ---


@pytest.mark.parametrize(
    ("action", "offered", "number"),
    [
        (do("discard", "1b"), None, 0),
        (do("discard", "Wh"), None, 33),
        (do("kong", "1b"), None, 34),
        (do("kong", "Wh"), "Wh", 67),
        (do("chow", "5b"), "5b", 68),  # 5b is the low tile of 567
        (do("chow", "4b"), "5b", 69),
        (do("chow", "3b"), "5b", 70),
        (do("pong", "5b"), "5b", 71),
        (WIN, None, 72),
        (PASS, "5b", 73),
    ],
)
def test_action_numbers(action: Action, offered: str | None, number: int) -> None:
    assert action_number(action, None if offered is None else tile(offered)) == number


@pytest.mark.parametrize("seed", range(5))
def test_the_mask_is_exactly_the_legal_moves(seed: int) -> None:
    env = MahjongEnv()
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    while not env.game.done:
        mask = env.last()[0]["action_mask"]
        assert mask.shape == (NUM_ACTIONS,)
        assert mask.sum() == len(env.game.legal_actions()) > 0  # no two moves share a number
        for agent in env.agents:
            if agent != env.agent_selection:
                assert not env.observe(agent)["action_mask"].any()
        env.step(int(rng.choice(np.flatnonzero(mask))))


def test_a_number_plays_the_move_it_stands_for() -> None:
    env = MahjongEnv()
    env.reset(seed=0)
    env.start(started({1: "46b"}, draws="5b"))
    env.step(tile("5b"))
    assert env.agent_selection == "player_1"
    env.step(69)
    assert [(m.kind, m.tile) for m in env.game.melds[1]] == [("chow", tile("4b"))]


def test_an_illegal_number_is_refused() -> None:
    env = MahjongEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError, match="not legal"):
        env.step(73)


# --- The reward and the end ---


@pytest.mark.parametrize("seed", range(30))
def test_rewards_add_up_to_the_money(seed: int) -> None:
    env = MahjongEnv()
    env.reset(seed=seed)
    env.action_space("player_0").seed(seed)
    dealt = env.game.money
    collected = [0.0] * 4
    for agent in env.agent_iter():
        obs, reward, terminated, _, _ = env.last()
        collected[int(agent[-1])] += reward
        env.step(None if terminated else env.action_space("player_0").sample(obs["action_mask"]))
    assert collected == [end - start for end, start in zip(env.game.money, dealt, strict=True)]
    assert env.agents == []


def test_the_seed_picks_the_dealer_and_the_round_wind() -> None:
    env = MahjongEnv()
    seen = set()
    for seed in range(200):
        env.reset(seed=seed)
        assert env.agent_selection == f"player_{env.game.dealer}"
        seen.add((env.game.dealer, env.game.round_wind))
    assert len(seen) == 16


def test_a_reset_without_a_seed_deals_a_new_hand() -> None:
    env = MahjongEnv()
    env.reset(seed=0)
    first = env.game.wall.tiles
    env.reset()
    assert env.game.wall.tiles != first


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_pettingzoo_checker() -> None:
    api_test(MahjongEnv(), num_cycles=2000)
    seed_test(MahjongEnv, num_cycles=300)
