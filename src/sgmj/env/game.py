"""One hand of Mahjong, from the deal to a win or a draw (rules and choices: ADR 0019, ADR 0022).

The game stops at every decision. `current` is who must decide, `legal_actions()` is what they may
do, and `step(action)` plays it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sgmj.env.hand import is_winning
from sgmj.env.scoring import (
    CONCEALED_KONG_PAYMENT,
    EAST,
    KONG_PAYMENT,
    LIMIT,
    MIN_POINTS,
    Meld,
    Receipt,
    Win,
    bonus_payment,
    collect_from_all,
    score,
    total_points,
    win_payments,
)
from sgmj.env.tiles import COPIES_PER_TILE, FLOWERS, is_bonus, is_suited, suit_of, tiles_to_counts
from sgmj.env.wall import NUM_SEATS, Wall, deal, replace_bonus


@dataclass(frozen=True)
class Action:
    kind: Literal["win", "kong", "pong", "chow", "discard", "pass"]
    tile: int | None = None  # for a chow, the lowest tile of the sequence


@dataclass(frozen=True)
class Payment:
    reason: Literal["win", "kong", "bonus"]
    money: tuple[int, ...]  # change by seat
    turn: int


WIN, PASS = Action("win"), Action("pass")


class Game:
    def __init__(self, wall: Wall, dealer: int = 0, round_wind: int = EAST) -> None:
        self.wall = wall
        self.dealer = dealer
        self.round_wind = round_wind
        self.melds: list[list[Meld]] = [[] for _ in range(NUM_SEATS)]
        self.discards: list[list[int]] = [[] for _ in range(NUM_SEATS)]  # without claimed tiles
        self.payments: list[Payment] = []
        self.turn = 0
        self.done = False
        self.winner: int | None = None
        self.receipt: Receipt = {}

        self._seat = dealer  # whose turn it is
        self._drawn: int | None = None  # None after a chow or pong: then you can only discard
        self._last_tile: int | None = None  # the last playable tile, once drawn from the front
        self._replacement: Literal["flower", "kong", "kong on kong"] | None = None
        # Tiles each player discarded or passed on since their last turn: no win or pong with those
        self._blocked: list[set[int]] = [set() for _ in range(NUM_SEATS)]
        # The tile on offer, the kong it is meant for (if any), who still has to answer, the answers
        self._offered = -1
        self._kong: Meld | None = None
        self._asked: list[tuple[int, list[Action]]] = []
        self._answers: dict[int, Action] = {}

        dealt = deal(wall, dealer)
        hands, self.bonus = replace_bonus(wall, dealt, dealer)
        self.hands = [tiles_to_counts(hand) for hand in hands]
        self._drawn = hands[dealer][-1]
        for seat in self._from(dealer):
            held = [t for t in dealt[seat] if is_bonus(t)]
            self._pay_bonus(seat, [], held, dealt=True)
            self._pay_bonus(seat, held, self.bonus[seat])
            if self._flower_count(seat) == len(FLOWERS):
                self._win_with_flowers(seat, None)

    @property
    def current(self) -> int:
        """The seat that must decide now."""
        return self._asked[0][0] if self._asked else self._seat

    @property
    def money(self) -> list[int]:
        """Money won or lost so far, by seat."""
        return [sum(p.money[seat] for p in self.payments) for seat in range(NUM_SEATS)]

    def seat_wind(self, seat: int) -> int:
        return EAST + (seat - self.dealer) % NUM_SEATS

    def legal_actions(self) -> list[Action]:
        if self.done:
            return []
        return self._asked[0][1] if self._asked else self._turn_options()

    def step(self, action: Action) -> None:
        if action not in self.legal_actions():
            raise ValueError(f"{action} is not legal now")
        if self._asked:
            seat, _ = self._asked.pop(0)
            self._answers[seat] = action
            if not self._asked:
                self._settle()
            return

        seat = self._seat
        if action.kind == "win":
            receipt = self._winning_receipt(seat)
            assert receipt is not None
            self._finish(seat, receipt, None)
            return
        assert action.tile is not None
        if action.kind == "discard":
            self.hands[seat][action.tile] -= 1
            self.discards[seat].append(action.tile)
            self._blocked[seat].add(action.tile)
            self._replacement = None
            self._offer(action.tile)
        else:
            concealed = bool(self.hands[seat][action.tile] == COPIES_PER_TILE)
            self._offer(action.tile, Meld("kong", action.tile, concealed))

    # --- What a player may do ---

    def _turn_options(self) -> list[Action]:
        """On your own turn."""
        seat, hand = self._seat, self.hands[self._seat]
        held = [t for t in range(len(hand)) if hand[t]]
        options = []
        if self._drawn is not None:
            if self._winning_receipt(seat) is not None:
                options.append(WIN)
            ponged = {m.tile for m in self.melds[seat] if m.kind == "pong"}
            options += [
                Action("kong", t) for t in held if hand[t] == COPIES_PER_TILE or t in ponged
            ]
        return options + [Action("discard", t) for t in held]

    def _claims(self, seat: int) -> list[Action]:
        """What `seat` may do with the tile on offer. Empty if nothing."""
        hand, tile = self.hands[seat], self._offered
        blocked = tile in self._blocked[seat]
        options = []
        if not blocked and self._winning_receipt(seat, tile) is not None:
            options.append(WIN)
        if self._kong is None:
            if hand[tile] == 3:
                options.append(Action("kong", tile))
            if hand[tile] >= 2 and not blocked:
                options.append(Action("pong", tile))
            if seat == (self._seat + 1) % NUM_SEATS and is_suited(tile):
                for low in range(max(tile - 2, 0), tile + 1):
                    run = range(low, low + 3)
                    if (
                        is_suited(run[-1])
                        and suit_of(low) == suit_of(run[-1])
                        and all(hand[t] for t in run if t != tile)
                    ):
                        options.append(Action("chow", low))
        return [*options, PASS] if options else []

    def _winning_receipt(self, seat: int, claimed: int | None = None) -> Receipt | None:
        """The points if `seat` wins now, with its own draw or a claimed tile. None if it can't."""
        hand, winning_tile = self.hands[seat], self._drawn
        if claimed is not None:
            hand, winning_tile = hand.copy(), claimed
            hand[claimed] += 1
        if winning_tile is None or not is_winning(hand, len(self.melds[seat])):
            return None
        self_drawn = claimed is None
        nothing_claimed = all(m.concealed for melds in self.melds for m in melds)
        receipt = score(
            Win(
                hand,
                winning_tile,
                self.seat_wind(seat),
                self.round_wind,
                self_drawn,
                melds=tuple(self.melds[seat]),
                bonus=tuple(self.bonus[seat]),
                replacement=self._replacement if self_drawn else None,
                last_tile=winning_tile == self._last_tile,
                robbed_kong=claimed is not None and self._kong is not None,
                opening=nothing_claimed and not self.discards[seat],
            )
        )
        if claimed is not None and self._kong is not None and self._kong.concealed:
            return receipt if "thirteen wonders" in receipt else None
        return receipt if total_points(receipt) >= MIN_POINTS else None

    # --- What happens next ---

    def _offer(self, tile: int, kong: Meld | None = None) -> None:
        """Ask everyone who can use a discard, or rob a kong, in turn order."""
        self._offered, self._kong, self._answers = tile, kong, {}
        others = self._from(self._seat)[1:]
        self._asked = [(seat, claims) for seat in others if (claims := self._claims(seat))]
        if not self._asked:
            self._settle()

    def _settle(self) -> None:
        """Everyone has answered: a win beats a pong or kong, which beats a chow."""
        tile, giver, kong = self._offered, self._seat, self._kong
        wins = {
            seat: receipt
            for seat, answer in self._answers.items()
            if answer == WIN and (receipt := self._winning_receipt(seat, tile)) is not None
        }
        if wins:
            # Answers are in turn order, and `max` keeps the first of equals.
            winner = max(wins, key=lambda seat: "thirteen wonders" in wins[seat])
            if kong is None:
                self.discards[giver].pop()
            else:
                self.hands[giver][tile] -= 1
            self.hands[winner][tile] += 1
            self._finish(winner, wins[winner], giver)
            return

        for seat in self._answers:
            self._blocked[seat].add(tile)
        self._kong = None
        if kong is not None:
            self._make_kong(giver, kong)
            return
        for kinds in (("pong", "kong"), ("chow",)):
            for seat, answer in self._answers.items():
                if answer.kind in kinds:
                    self.discards[giver].pop()
                    self._take_discard(seat, answer)
                    return
        if self.wall.is_exhausted:
            self.done = True
            return
        self._start_turn(self._from(giver)[1])
        tile = self.wall.draw()
        if self.wall.is_exhausted:
            self._last_tile = tile
        self._receive(self._seat, tile)

    def _start_turn(self, seat: int) -> None:
        self.turn += 1
        self._seat = seat
        self._blocked[seat].clear()

    def _take_discard(self, seat: int, claim: Action) -> None:
        assert claim.tile is not None
        self._start_turn(seat)
        if claim.kind == "kong":
            self._make_kong(seat, Meld("kong", claim.tile))
            return
        meld = Meld("chow" if claim.kind == "chow" else "pong", claim.tile)
        self.hands[seat][self._offered] += 1
        for step in range(3):
            self.hands[seat][meld.tile + (step if meld.kind == "chow" else 0)] -= 1
        self.melds[seat].append(meld)
        self._drawn = None

    def _make_kong(self, seat: int, kong: Meld) -> None:
        self.hands[seat][kong.tile] = 0
        self.melds[seat] = [m for m in self.melds[seat] if m != Meld("pong", kong.tile)] + [kong]
        payment = CONCEALED_KONG_PAYMENT if kong.concealed else KONG_PAYMENT
        self._pay("kong", collect_from_all(seat, payment))
        again = self._replacement in ("kong", "kong on kong")
        self._replacement = "kong on kong" if again else "kong"
        self._receive(seat, self.wall.draw_replacement())

    def _receive(self, seat: int, tile: int) -> None:
        """Add a drawn tile to the hand. Bonus tiles are set aside and replaced."""
        while is_bonus(tile):
            if tile in FLOWERS:
                for other in self._from(seat)[1:]:
                    if self._flower_count(other) == len(FLOWERS) - 1:
                        self.bonus[other].append(tile)
                        self._win_with_flowers(other, seat)
                        return
            before = list(self.bonus[seat])
            self.bonus[seat].append(tile)
            self._pay_bonus(seat, before, self.bonus[seat])
            if self._flower_count(seat) == len(FLOWERS):
                self._win_with_flowers(seat, None)
                return
            self._replacement = "flower"
            tile = self.wall.draw_replacement()
        self.hands[seat][tile] += 1
        self._drawn = tile

    # --- Money and winning ---

    def _pay(self, reason: Literal["win", "kong", "bonus"], money: list[int]) -> None:
        self.payments.append(Payment(reason, tuple(money), self.turn))

    def _pay_bonus(
        self, seat: int, before: Sequence[int], after: Sequence[int], dealt: bool = False
    ) -> None:
        amount = bonus_payment(before, after, self.seat_wind(seat), dealt)
        if amount:
            self._pay("bonus", collect_from_all(seat, amount))

    def _win_with_flowers(self, seat: int, drawer: int | None) -> None:
        """All eight flowers win, whatever the hand. `drawer` is set if the eighth was robbed."""
        self._finish(seat, {"eight flowers": LIMIT}, drawer)

    def _finish(self, winner: int, receipt: Receipt, discarder: int | None) -> None:
        wonders = "thirteen wonders" in receipt
        self._pay("win", win_payments(total_points(receipt), winner, discarder, wonders))
        self.winner, self.receipt, self.done = winner, receipt, True

    def _flower_count(self, seat: int) -> int:
        return sum(t in FLOWERS for t in self.bonus[seat])

    def _from(self, seat: int) -> list[int]:
        """All seats in turn order, starting with `seat`."""
        return [(seat + step) % NUM_SEATS for step in range(NUM_SEATS)]
