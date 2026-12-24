"""The random and greedy players (ADR 0026)."""

import numpy as np
import pytest

from sgmj.agents.baselines import greedy_player, random_player
from sgmj.env.game import PASS, WIN, Action, Game
from sgmj.env.hand import shanten
from sgmj.env.pz_env import MahjongEnv, action_number
from tests.test_game import READY_EAST, discard, do, started, tile
from tests.test_pz_env import random_positions


def choice(game: Game, player=greedy_player) -> int:
    env = MahjongEnv()
    env.start(game)
    seen = env.last()[0]
    return player(0)(seen["observation"], seen["action_mask"])


def number(game: Game, action: Action) -> int:
    return action_number(action, game.offer.tile if game.offer else None)


def offered(hand: str, thrown: str, seat: int = 1) -> Game:
    """`seat` must answer about a tile the dealer has just thrown."""
    game = started({seat: hand}, draws=thrown)
    game.step(do("discard", thrown))
    while game.current != seat:
        game.step(PASS)
    return game


@pytest.mark.parametrize("seed", range(4))
def test_greedy_throws_a_tile_that_leaves_it_closest_to_winning(seed: int) -> None:
    for game in random_positions(seed, every=5):
        actions = game.legal_actions()
        if game.offer is not None or WIN in actions:
            continue
        hand, sets = game.hands[game.current], len(game.melds[game.current])
        after = {}
        for t in np.flatnonzero(hand):
            hand[t] -= 1
            after[int(t)] = shanten(hand, sets)
            hand[t] += 1
        assert after[choice(game)] == min(after.values())


def test_greedy_wins_when_it_can() -> None:
    game = offered(READY_EAST, "1k")
    assert choice(game) == number(game, WIN)


def test_greedy_throws_a_lone_wind_before_a_useful_tile() -> None:
    game = started({0: "123b 456c 789k 55k 34b"}, draws="W")
    assert choice(game) == tile("W")


@pytest.mark.parametrize("scoring", ["R", "S", "E"])  # a dragon, its own wind, the round wind
def test_greedy_pongs_a_scoring_tile_that_helps(scoring: str) -> None:
    game = offered(f"{scoring}{scoring} 123b 456c 78k 9c 1k 5b", scoring)
    assert choice(game) == number(game, do("pong", scoring))


def test_greedy_leaves_a_wind_that_scores_nothing() -> None:
    game = offered("WW 123b 456c 78k 9c 1k 5b", "W")
    assert do("pong", "W") in game.legal_actions()
    assert choice(game) == number(game, PASS)


def test_greedy_skips_a_claim_that_leaves_the_hand_worthless() -> None:
    game = offered("46b 123c 789c 55k 19k W", "5b")
    assert do("chow", "4b") in game.legal_actions()
    game.bonus[1].clear()
    assert choice(game) == number(game, PASS)


@pytest.mark.parametrize("bonus", ["F3", "A1"])  # F3 is South's own flower
def test_greedy_makes_that_claim_when_a_bonus_tile_scores(bonus: str) -> None:
    game = offered("46b 123c 789c 55k 19k W", "5b")
    game.bonus[1][:] = [tile(bonus)]
    assert choice(game) == number(game, do("chow", "4b"))


def test_someone_elses_flower_does_not_score() -> None:
    game = offered("46b 123c 789c 55k 19k W", "5b")
    game.bonus[1][:] = [tile("F1")]
    assert choice(game) == number(game, PASS)


def test_greedy_skips_a_claim_that_does_not_help() -> None:
    game = offered("RRR 456b 123c 789c W", "5b")  # breaking up 456b gains nothing
    assert do("chow", "4b") in game.legal_actions()
    assert choice(game) == number(game, PASS)


def test_greedy_remembers_its_sets_on_the_table() -> None:
    game = started({2: "RR 123b 456c 78k 55k S"}, draws="R")
    discard(game, "R", {2: do("pong", "R")})
    assert choice(game) == tile("S")


def test_random_is_repeatable_and_uses_every_legal_move() -> None:
    seen = np.zeros((40, 34), np.float32)
    mask = np.zeros(74, np.int8)
    mask[[3, 40, 73]] = 1
    first, second = random_player(1), random_player(1)
    moves = [first(seen, mask) for _ in range(100)]
    assert moves == [second(seen, mask) for _ in range(100)]
    assert set(moves) == {3, 40, 73}
