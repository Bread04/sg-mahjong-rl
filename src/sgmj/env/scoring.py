"""Points (tai) for a winning hand, and who pays whom (choices: ADR 0019, ADR 0020, ADR 0023)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from sgmj.env.hand import WONDERS, is_winning, waits
from sgmj.env.tiles import ANIMALS, FLOWERS, HandCounts, is_honor, is_suited, suit_of
from sgmj.env.wall import NUM_SEATS

MIN_POINTS = 1  # a hand worth less than this may not win
LIMIT = 5
CLEARLY_BIG = 4  # certain points on the table that make any discard to that player dangerous

EAST = 27
WINDS = frozenset(range(27, 31))
DRAGONS = frozenset(range(31, 34))
GREEN = frozenset({1, 2, 3, 5, 7, 32})  # 2, 3, 4, 6, 8 bamboo and the green dragon
TERMINALS = frozenset(t for t in WONDERS if is_suited(t))
SUIT_TILES = tuple(frozenset(range(start, start + 9)) for start in (0, 9, 18))
NINE_GATES = (3, 1, 1, 1, 1, 1, 1, 1, 3)

# Bonus sets. Flowers come in seat pairs: 34, 35 are East's, one of each colour.
ANIMAL_PAIRS = (frozenset({42, 43}), frozenset({44, 45}))  # cat + rat, rooster + centipede
FLOWER_GROUPS = (frozenset(FLOWERS[0::2]), frozenset(FLOWERS[1::2]))

# Instant payments, in dollars from each other player
PAIR_PAYMENT = 2
FULL_SET_PAYMENT = 4
KONG_PAYMENT = 2
CONCEALED_KONG_PAYMENT = 4

Receipt = dict[str, int]


@dataclass(frozen=True)
class Meld:
    """A set of three (or a kong). `tile` is the lowest one."""

    kind: Literal["chow", "pong", "kong"]
    tile: int
    concealed: bool = False


@dataclass(frozen=True)
class Win:
    hand: HandCounts  # hidden tiles, including the winning tile
    winning_tile: int
    seat_wind: int
    round_wind: int
    self_drawn: bool
    melds: tuple[Meld, ...] = ()  # sets on the table, and concealed kongs
    bonus: tuple[int, ...] = ()
    replacement: Literal["flower", "kong", "kong on kong"] | None = None
    last_tile: bool = False
    robbed_kong: bool = False
    opening: bool = False  # heavenly, earthly or humanly hand


def score(win: Win) -> Receipt:
    """Every reason this hand scores, with its points. Add them up with `total_points`."""
    if not is_winning(win.hand, len(win.melds)):
        raise ValueError("this hand has not won")
    if not win.melds and all(win.hand[t] for t in WONDERS):
        return {"thirteen wonders": LIMIT}
    # A hand can sometimes be split into sets in several ways: use the best one.
    receipts = [_score_split(win, sets, pair) for sets, pair in _splits(win)]
    return max(receipts, key=lambda receipt: sum(receipt.values()))


def total_points(receipt: Receipt) -> int:
    return min(sum(receipt.values()), LIMIT)


def _splits(win: Win) -> Iterator[tuple[list[Meld], int]]:
    """Every way to read the hand as four sets and a pair."""
    counts = win.hand.tolist()
    for pair in range(len(counts)):
        if counts[pair] >= 2:
            counts[pair] -= 2
            for sets in _hidden_sets(counts):
                yield [*win.melds, *sets], pair
            counts[pair] += 2


def _hidden_sets(counts: list[int]) -> Iterator[list[Meld]]:
    """The lowest tile must be in a triplet or start a sequence, so try both."""
    low = next((t for t, count in enumerate(counts) if count), None)
    if low is None:
        yield []
        return
    options: list[tuple[Literal["chow", "pong"], tuple[int, ...]]] = [("pong", (low,) * 3)]
    if is_suited(low) and low % 9 <= 6:
        options.append(("chow", (low, low + 1, low + 2)))
    for kind, tiles in options:
        rest = counts.copy()
        for t in tiles:
            rest[t] -= 1
        if min(rest) >= 0:
            for others in _hidden_sets(rest):
                yield [Meld(kind, low, concealed=True), *others]


def _score_split(win: Win, sets: list[Meld], pair: int) -> Receipt:
    triplets = {s.tile for s in sets if s.kind != "chow"}
    tiles = triplets | {pair}
    tiles |= {s.tile + step for s in sets if s.kind == "chow" for step in range(3)}
    all_triplets = len(triplets) == 4
    concealed = all(m.concealed for m in win.melds)

    limits = {
        "opening win": win.opening,
        "kong on kong": win.replacement == "kong on kong",
        "four kongs": sum(m.kind == "kong" for m in win.melds) == 4,
        "hidden treasure": all_triplets and concealed and win.self_drawn,
        "nine gates": _is_nine_gates(win),
        "three great scholars": triplets >= DRAGONS,
        "four great blessings": triplets >= WINDS,
        "all honors": all(is_honor(t) for t in tiles),
        "pure terminals": all(is_suited(t) and t in WONDERS for t in tiles),
    }
    if any(limits.values()):
        return {name: LIMIT for name, earned in limits.items() if earned}

    points = {
        "dragon triplets": len(triplets & DRAGONS),
        "seat wind": int(win.seat_wind in triplets),
        "round wind": int(win.round_wind in triplets),
        "three lesser scholars": int(tiles >= DRAGONS),
        "four lesser blessings": 2 * (tiles >= WINDS),
        "all triplets": 2 * all_triplets,
        "mixed terminals": 2 * (all_triplets and tiles <= set(WONDERS)),
        **_suit_points(tiles),
        **_sequence_points(win, triplets, pair),
        **_bonus_points(win),
        "replacement tile": int(win.replacement is not None),
        "last tile": int(win.last_tile and win.replacement is None),
        "robbing the kong": int(win.robbed_kong),
        "fully concealed": int(concealed and win.self_drawn),
    }
    return {name: value for name, value in points.items() if value}


def _is_nine_gates(win: Win) -> bool:
    """1112345678999 in one suit before the winning tile. Sets on the table are allowed."""
    counts = win.hand.tolist()
    counts[win.winning_tile] -= 1
    for meld in win.melds:
        if meld.kind == "kong":
            return False
        for step in range(3):
            counts[meld.tile + (step if meld.kind == "chow" else 0)] += 1
    return any(tuple(counts[i : i + 9]) == NINE_GATES for i in (0, 9, 18))


def _suit_points(tiles: set[int]) -> Receipt:
    suits = {suit_of(t) for t in tiles if is_suited(t)}
    if len(suits) != 1:
        return {}
    if not any(is_honor(t) for t in tiles):
        return {"full flush": 4}
    return {"pure green": 4} if tiles <= GREEN else {"half flush": 2}


def _sequence_points(win: Win, triplets: set[int], pair: int) -> Receipt:
    # With all four sets on the table the player can only be waiting for the pair (page 13).
    if triplets or len(win.melds) == 4:
        return {}
    if pair in DRAGONS or pair in (win.seat_wind, win.round_wind):
        return {}
    if not win.self_drawn:
        before = win.hand.copy()
        before[win.winning_tile] -= 1
        if len(waits(before, len(win.melds))) < 2:
            return {}
    return {"lesser sequence hand": 1} if win.bonus else {"sequence hand": 4}


def _own_flowers(seat_wind: int) -> frozenset[int]:
    first = FLOWERS[2 * (seat_wind - EAST)]
    return frozenset({first, first + 1})


def _bonus_points(win: Win) -> Receipt:
    held = set(win.bonus)
    animals = len(held & set(ANIMALS))
    return {
        "own flowers": len(held & _own_flowers(win.seat_wind)),
        "full flower group": sum(held >= group for group in FLOWER_GROUPS),
        "animals": animals + (animals == len(ANIMALS)),
    }


def shows_big_hand(win: Win) -> bool:
    """Could everyone see that this winner's hand was big, before the winning tile? (ADR 0023)"""
    sets = {m.tile for m in win.melds if m.kind != "chow"}
    if sets >= DRAGONS or sets >= WINDS or sum(m.kind == "kong" for m in win.melds) == 4:
        return True  # a limit hand is already on the table
    certain = len(sets & DRAGONS) + (win.seat_wind in sets) + (win.round_wind in sets)
    if certain + sum(_bonus_points(win).values()) >= CLEARLY_BIG:
        return True
    for group in (DRAGONS, WINDS):
        if len(sets & group) == len(group) - 1 and win.winning_tile in group - sets:
            return True
    whole_hand = {t for t, count in enumerate(win.hand) if count}
    whole_hand |= {m.tile + step for m in win.melds for step in _steps(m)}
    families = (*SUIT_TILES, WINDS | DRAGONS, GREEN, TERMINALS)
    return len(win.melds) >= 3 and any(whole_hand <= family for family in families)


def _steps(meld: Meld) -> range:
    return range(3) if meld.kind == "chow" else range(1)


def collect_from_all(seat: int, amount: int) -> list[int]:
    """Money change by seat when every other player pays `amount`."""
    return [amount * (NUM_SEATS - 1) if s == seat else -amount for s in range(NUM_SEATS)]


def win_payments(
    points: int,
    winner: int,
    discarder: int | None,
    wonders: bool = False,
    pays_for_all: bool = False,
) -> list[int]:
    """Money change by seat. `discarder` is None for a self-drawn win.

    `pays_for_all` makes the discarder pay the other two losers' share as well.
    """
    if not MIN_POINTS <= points <= LIMIT:
        raise ValueError(f"a win is worth {MIN_POINTS} to {LIMIT} points, not {points}")
    if winner == discarder:
        raise ValueError("the winner can't be the discarder")
    normal: int = 2 ** (points - 1)
    if discarder is None or wonders:
        return collect_from_all(winner, 2 * normal)
    if pays_for_all:
        return pay_alone(winner, discarder, 4 * normal)
    money = collect_from_all(winner, normal)
    money[discarder] -= normal
    money[winner] += normal
    return money


def pay_alone(winner: int, payer: int, amount: int) -> list[int]:
    """Money change by seat when one player pays the whole bill."""
    return [amount if s == winner else -amount if s == payer else 0 for s in range(NUM_SEATS)]


def bonus_payment(
    before: Sequence[int], after: Sequence[int], seat_wind: int, dealt: bool = False
) -> int:
    """What each other player pays for bonus sets completed between `before` and `after`.

    `dealt` means the set was there before any tile was replaced: pairs then pay double.
    """
    pair = PAIR_PAYMENT * (2 if dealt else 1)
    payments = [(tiles, pair) for tiles in (*ANIMAL_PAIRS, _own_flowers(seat_wind))]
    payments += [(tiles, FULL_SET_PAYMENT) for tiles in (frozenset(ANIMALS), *FLOWER_GROUPS)]
    return sum(pay for tiles, pay in payments if set(after) >= tiles and not set(before) >= tiles)
