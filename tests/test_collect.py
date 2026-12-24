"""Greedy's games, saved for a network to copy (ADR 0027). Needs no PyTorch, so CI runs it."""

import numpy as np
import pytest

from sgmj.agents.baselines import greedy_player
from sgmj.env.obs import observe
from sgmj.rl.collect import collect, pack, play_hand, split, unpack
from tests.test_pz_env import random_positions


def test_packing_loses_nothing() -> None:
    for game in random_positions(1):
        grid = observe(game, game.current)
        packed = pack(grid)
        assert packed.dtype == np.uint8
        assert np.array_equal(unpack(packed), grid)


@pytest.mark.parametrize("bump", [0.0, 0.3, 1.0])
def test_the_saved_move_is_always_what_greedy_would_do(bump: float) -> None:
    greedy = greedy_player(0)
    grids, masks, moves = play_hand(seed=3, bump=bump)
    assert len(grids) == len(masks) == len(moves) > 0
    for grid, mask, move in zip(grids, masks, moves, strict=True):
        assert mask.sum() > 1  # a forced move teaches nothing
        assert move == greedy(unpack(grid), mask)


def test_a_bump_changes_the_hand() -> None:
    assert not np.array_equal(play_hand(3, bump=0.3)[2], play_hand(3, bump=0.0)[2])


def test_the_same_seed_gives_the_same_hand() -> None:
    for first, second in zip(play_hand(5, bump=0.3), play_hand(5, bump=0.3), strict=True):
        assert np.array_equal(first, second)


def test_collect_saves_every_hand_once(tmp_path) -> None:
    collect(tmp_path, hands=5, bump=0.05, workers=1, per_file=2)
    files = sorted(tmp_path.glob("*.npz"))
    assert len(files) == 3
    hands = np.concatenate([np.load(f)["hand"] for f in files])
    assert sorted(set(hands.tolist())) == [0, 1, 2, 3, 4]
    moves = np.concatenate([np.load(f)["move"] for f in files])
    assert np.array_equal(moves, np.concatenate([play_hand(s, bump=0.05)[2] for s in range(5)]))


def test_evaluation_deals_are_never_collected(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("sgmj.rl.collect.FIRST_EVALUATION_SEED", 2)
    collect(tmp_path / "allowed", hands=2)
    with pytest.raises(ValueError, match="evaluation"):
        collect(tmp_path / "refused", hands=3)


def test_held_out_hands_are_whole_and_last() -> None:
    hand = np.repeat(np.arange(100), 7)
    held_out = split(hand)
    assert set(hand[held_out]) == {95, 96, 97, 98, 99}
    assert set(hand[~held_out]) == set(range(95))
