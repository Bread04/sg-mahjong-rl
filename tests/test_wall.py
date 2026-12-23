from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from sgmj.env.tiles import is_bonus
from sgmj.env.wall import ALL_TILES, RESERVED_TILES, Wall, deal, replace_bonus

seeds = st.integers(0, 2**32 - 1)
dealers = st.integers(0, 3)


def test_full_set_is_148_tiles() -> None:
    counts = Counter(ALL_TILES)
    assert len(ALL_TILES) == 148
    assert all(counts[t] == (1 if is_bonus(t) else 4) for t in range(46))


@given(seeds)
def test_same_seed_gives_the_same_full_wall(seed: int) -> None:
    wall = Wall.from_seed(seed)
    assert wall.tiles == Wall.from_seed(seed).tiles
    assert Counter(wall.tiles) == Counter(ALL_TILES)


def test_different_seeds_give_different_walls() -> None:
    assert Wall.from_seed(42).tiles != Wall.from_seed(43).tiles


def test_wall_rejects_a_wrong_set_of_tiles() -> None:
    with pytest.raises(ValueError):
        Wall(ALL_TILES[:-1])
    with pytest.raises(ValueError):
        Wall([0, *ALL_TILES[:-1]])  # right length, but five 1-bamboos


@given(seeds, st.lists(st.booleans(), max_size=148))
def test_no_tile_is_lost_or_duplicated(seed: int, from_front: list[bool]) -> None:
    wall = Wall.from_seed(seed)
    drawn = []
    for front in from_front:
        if wall.is_exhausted:
            break
        drawn.append(wall.draw() if front else wall.draw_replacement())
    assert wall.remaining == 148 - len(drawn)
    assert Counter(drawn) + Counter(wall.tiles[wall.front : wall.back]) == Counter(ALL_TILES)


def test_normal_draws_stop_at_the_last_15() -> None:
    wall = Wall(ALL_TILES)
    drawn = [wall.draw() for _ in range(148 - RESERVED_TILES)]
    assert drawn == ALL_TILES[:-15]
    assert wall.is_exhausted
    with pytest.raises(ValueError):
        wall.draw()


def test_a_replacement_uses_up_a_playable_tile() -> None:
    # The rules' example: replacing the 18th-last tile counts as the 17th-last, so one more is left.
    wall = Wall(ALL_TILES)
    while wall.remaining > 17:
        wall.draw()
    wall.draw_replacement()
    assert not wall.is_exhausted
    wall.draw()
    assert wall.is_exhausted


def test_last_playable_tile_can_still_be_replaced() -> None:
    # ADR 0017, 1A: the replacement comes out of the last 15.
    wall = Wall(ALL_TILES)
    while not wall.is_exhausted:
        wall.draw()
    assert wall.draw_replacement() == ALL_TILES[-1]
    assert wall.remaining == 14


def test_replacement_from_an_empty_wall_is_an_error() -> None:
    wall = Wall(ALL_TILES)
    for _ in range(148):
        wall.draw_replacement()
    with pytest.raises(ValueError):
        wall.draw_replacement()


@given(seeds, dealers)
def test_deal_then_replace(seed: int, dealer: int) -> None:
    wall = Wall.from_seed(seed)
    sizes = [14 if seat == dealer else 13 for seat in range(4)]

    dealt = deal(wall, dealer)
    assert [len(h) for h in dealt] == sizes
    assert wall.remaining == 148 - 53

    hands, bonus = replace_bonus(wall, dealt, dealer)
    assert [len(h) for h in hands] == sizes
    assert not any(is_bonus(t) for h in hands for t in h)
    assert all(is_bonus(t) for b in bonus for t in b)
    left = wall.tiles[wall.front : wall.back]
    assert Counter(t for part in [*hands, *bonus, left] for t in part) == Counter(ALL_TILES)


def test_dealer_replaces_first_and_repeats_until_clean() -> None:
    # Everyone holds one flower. The wall's back gives the dealer an animal first, then 1-bamboo.
    wall = Wall(_wall_ending_with([3, 2, 1, 0, 45]))
    dealt = [[34], [35], [36], [37]]
    hands, bonus = replace_bonus(wall, dealt, dealer=2)
    assert hands == [[2], [3], [0], [1]]
    assert bonus == [[34], [35], [36, 45], [37]]


def _wall_ending_with(ending: list[int]) -> list[int]:
    rest = list(ALL_TILES)
    for t in ending:
        rest.remove(t)
    return rest + ending
