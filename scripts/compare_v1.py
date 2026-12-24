"""Play the same hands on this engine and on v1, and explain every difference (ADR 0024).

    python scripts/compare_v1.py "path/to/MJ ML Project/sg-mahjong" --hands 10000

Both engines start from the same dealt hands and wall, and the same moves are played in both. v1's
known bugs are repaired in a copy that exists only in memory: the v1 folder is never changed.
"""

from __future__ import annotations

import argparse
import sys
import types
from collections import Counter
from collections.abc import Iterator
from functools import lru_cache
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from sgmj.env.game import PASS, WIN, Action, Game
from sgmj.env.hand import shanten
from sgmj.env.scoring import MIN_POINTS, total_points
from sgmj.env.wall import RESERVED_TILES, Wall

LIMIT = 5
WONDERS = (0, 8, 9, 17, 18, 26, *range(27, 34))
Split = tuple[list[int], int]  # tiles of the triplets, number of sequences


# --- A small win checker that neither engine uses ---


def hidden_sets(counts: list[int]) -> Iterator[Split]:
    """Every way to split `counts` into triplets and sequences."""
    low = next((t for t, count in enumerate(counts) if count), None)
    if low is None:
        yield [], 0
        return
    if counts[low] >= 3:
        for pongs, chows in hidden_sets(minus(counts, low, low, low)):
            yield [low, *pongs], chows
    if low < 27 and low % 9 <= 6 and counts[low + 1] and counts[low + 2]:
        for pongs, chows in hidden_sets(minus(counts, low, low + 1, low + 2)):
            yield pongs, chows + 1


def minus(counts: list[int], *tiles: int) -> list[int]:
    rest = list(counts)
    for t in tiles:
        rest[t] -= 1
    return rest


def splits(hidden: list[int], melds: list[dict[str, Any]]) -> list[Split]:
    """Every way to read a hand as four sets and a pair, keeping sets on the table as they are."""
    if sum(hidden) + 3 * len(melds) != 14:
        return []
    table = [m["tile"] for m in melds if m["type"] != "chow"]
    chowed = len(melds) - len(table)
    return [
        (table + pongs, chowed + chows)
        for pair in range(34)
        if hidden[pair] >= 2
        for pongs, chows in hidden_sets(minus(hidden, pair, pair))
    ]


def is_wonders(hidden: list[int]) -> bool:
    return sum(hidden) == 14 and all(hidden[t] for t in WONDERS) and sum(map(bool, hidden)) == 13


def real_win(hidden: list[int], melds: list[dict[str, Any]]) -> bool:
    return bool(splits(hidden, melds)) or (not melds and is_wonders(hidden))


# --- v1, with its bugs repaired in memory ---


def right_chow(player: Any, tile: int) -> list[tuple[int, ...]]:
    lows = [low for low in range(max(tile - 2, 0), tile + 1) if low + 2 < 27 and low % 9 <= 6]
    others = [tuple(t for t in range(low, low + 3) if t != tile) for low in lows if tile < 27]
    return [pair for pair in others if all(player.hand[t] for t in pair)]


def load_v1(folder: str) -> types.SimpleNamespace:
    sys.dont_write_bytecode = True
    sys.path.insert(0, folder)
    import engine.fans as fans
    import engine.shanten_utils as shanten_utils
    from engine.payout import EarningsTracker
    from engine.player import Player

    # Same answers, only faster: v1 works these out again and again.
    slow = shanten_utils._results_for_tiles
    cached = lru_cache(maxsize=None)(lambda tiles: tuple(set(slow(list(tiles)))))
    shanten_utils._results_for_tiles = lambda tiles: cached(tuple(tiles))

    source = Path(folder, "engine/game.py").read_text(encoding="utf-8-sig")
    top = "        while True:\n            player = self.players[current]"
    limit = "            if is_draw(self.wall, self.front):\n                label"
    first = "            if is_banker_first and current == self.banker:"
    skip = "            if skip_draw:\n                skip_draw = False\n            elif"
    repairs = [
        # 1. After a claim, discard without drawing.
        (top, "        skip_draw = False\n" + top),
        (limit, limit.replace("if is_draw", "if not skip_draw and is_draw")),
        (first, first.replace("            if", skip)),
        *(
            (line, line + "                skip_draw = True\n")
            for line in (f"                current = {c}_claim\n" for c in ("kong", "pong", "chow"))
        ),
        # 2. A zimo is allowed with sets on the table.
        (
            "            if shan == -1:\n                can_win",
            "            if is_winning(full):\n                can_win",
        ),
    ]
    for old, new in repairs:
        if source.count(old) != 1:
            raise SystemExit(f"v1 has changed, can't repair: {old!r}")
        source = source.replace(old, new)
    module = types.ModuleType("engine.game_repaired")
    module.__package__ = "engine"
    sys.modules[module.__name__] = module
    exec(compile(source, "engine/game_repaired.py", "exec"), module.__dict__)
    Player.can_chow = right_chow  # 3. Chow the right tiles.
    return types.SimpleNamespace(game=module, fans=fans, Player=Player, Tracker=EarningsTracker)


SCORING_REPAIRS = {
    "split": "takes triplets out first, and mixes in the sets on the table",
    "sequence": "sequence hand: miscounts the waits, or allows four sets on the table",
    "flowers": "flower groups: wrong tiles, and at most 2 points",
    "last tile": "gives the last-tile point for any tile discarded on the last turn",
    "opening": "doesn't know the first-draw opening win",
}


def v1_points(v1: Any, win: dict[str, Any], repairs: frozenset[str]) -> int:
    """v1's own scoring code, with the named mistakes repaired."""
    fans, hidden, melds, options = v1.fans, win["hidden"], win["melds"], dict(win["options"])
    names = ("_get_sets", "_tenpai_waits", "_is_all_chow", "RED_FLOWERS", "BLUE_FLOWERS")
    saved = {name: getattr(fans, name) for name in names}
    extra = 0
    try:
        if "opening" in repairs:
            if win["opening"]:
                return LIMIT
            options |= {"heavenly": False, "earthly": False, "humanly": False}
        if "last tile" in repairs:
            options["last_tile"] = win["last tile"]
        if "flowers" in repairs:
            groups = ({34, 36, 38, 40}, {35, 37, 39, 41})
            extra = sum(group <= set(win["bonus"]) for group in groups)
            fans.RED_FLOWERS = fans.BLUE_FLOWERS = set()
        if "sequence" in repairs:
            if len(melds) == 4:
                fans._is_all_chow = lambda *args: False
            before = minus(hidden, win["tile"]) if win["tile"] is not None else hidden
            waits = [t for t in range(34) if real_win(plus(before, t), melds)]
            fans._tenpai_waits = lambda _: waits
        best = 0
        for split in (
            splits(hidden, melds) if "split" in repairs and not is_wonders(hidden) else [None]
        ):
            if split is not None:
                fans._get_sets = lambda _, split=split: split
            points = fans.count_fans(
                win["full"], win["bonus"], win["seat"], win["round"], **options
            )
            best = max(best, points)
        return min(best + extra, LIMIT)
    finally:
        for name, value in saved.items():
            setattr(fans, name, value)


def plus(counts: list[int], tile: int) -> list[int]:
    more = list(counts)
    more[tile] += 1
    return more


ALL_REPAIRS = frozenset(SCORING_REPAIRS)


def explain_points(v1: Any, win: dict[str, Any], v1_total: int, ours: int) -> str:
    """The fewest scoring mistakes that turn v1's points into ours."""
    if v1_points(v1, win, ALL_REPAIRS) != ours:
        return f"UNEXPLAINED points: v1 {v1_total}, ours {ours}"
    for size in range(1, len(ALL_REPAIRS) + 1):
        for names in combinations(SCORING_REPAIRS, size):
            if v1_points(v1, win, frozenset(names)) == ours:
                return "points: v1 " + "; and ".join(SCORING_REPAIRS[n] for n in names)
    return f"UNEXPLAINED points: v1 {v1_total}, ours {ours}"


class Unexplained(Exception):
    pass


def play(v1: Any, seed: int) -> tuple[str, Counter[str]]:
    """Play one hand on both engines. Returns how it ended, and the differences met on the way."""
    rng = np.random.default_rng(seed)
    ours = Game(Wall.from_seed(seed), dealer=0, round_wind=27 + seed % 4)
    if ours.done:
        return "ended during the deal (eight flowers)", Counter()

    theirs = v1.game.SingaporeMahjong.__new__(v1.game.SingaporeMahjong)
    vars(theirs).update(
        banker=0, round_wind=ours.round_wind, collect_snapshots=False, turn_number=0,
        during_deal=False,
        tracker=v1.Tracker(), wall=ours.wall.tiles[ours.wall.front : ours.wall.back], front=0,
        players=[v1.Player(seat) for seat in range(4)], earnings=dict.fromkeys(range(4), 0),
        earnings_log=[], snapshots=[], _first_turn_of_dealer=True, _players_have_drawn=set(),
        _any_exposed_meld=False, _first_goaround_done=False,
    )  # fmt: skip
    for player in theirs.players:
        player.hand = ours.hands[player.idx].tolist()
        player.flowers = [t for t in ours.bonus[player.idx] if t < 42]
        player.animals = [t for t in ours.bonus[player.idx] if t >= 42]
    both = BothEngines(v1, ours, theirs, rng)
    theirs.policies = [both] * 4
    try:
        result = theirs.play()
        return both.compare_endings(result), both.notes
    except Unexplained as difference:
        return f"UNEXPLAINED {difference}", both.notes
    except EightFlowers:
        return "eight flowers win here, v1 plays on", both.notes


class EightFlowers(Exception):
    pass


class BothEngines:
    """Acts as all four v1 players. Checks that both engines agree, then plays one move in both."""

    def __init__(self, v1: Any, ours: Game, theirs: Any, rng: np.random.Generator) -> None:
        self.v1, self.ours, self.theirs, self.rng = v1, ours, theirs, rng
        self.notes: Counter[str] = Counter()
        self.discarded: set[int] = set()
        self.giver = 0  # who discarded or konged the tile on offer
        self.robbing = self.kong_asked = self.konged = self.win_asked = False
        self.blocked: list[set[int]] = []
        self.chow = PASS
        self.last_tile: int | None = None  # the last playable tile, if drawn from the front
        self.wall_size, self.was_exhausted = len(theirs.wall), False
        self.scored: dict[str, Any] = {}
        original = v1.fans.count_fans

        def remember(full: list[int], *args: Any, **options: Any) -> int:
            self.scored = {"full": list(full), "options": options}
            return int(original(full, *args, **options))

        v1.game.count_fans = remember

    # --- What v1 asks its players ---

    def choose_kong(self, state: Any) -> int | None:
        actions = self.my_turn(state)
        kongs = sorted(a.tile for a in actions if a.kind == "kong" and a.tile is not None)
        self.same("kongs on your own turn", kongs, sorted(state.kong_candidates))
        self.kong_asked = True
        if WIN in actions or self.rng.random() < 0.2:
            return None
        self.konged, self.giver = True, state.player_idx
        self.robbing = state.hand[kongs[0]] < 4
        self.blocked = [set(tiles) for tiles in self.ours._blocked]
        self.ours.step(Action("kong", kongs[0]))
        return kongs[0]

    def choose_win(self, state: Any) -> bool:
        allowed = WIN in self.my_turn(state)
        self.judge_win(state, None, theirs=True, ours=allowed)
        self.win_asked = True
        if allowed and self.rng.random() < 0.95:
            self.ours.step(WIN)
            return True
        return False

    def choose_discard(self, state: Any) -> int:
        actions, seat = self.my_turn(state), state.player_idx
        if WIN in actions and not self.win_asked:
            self.judge_win(state, None, theirs=False, ours=True)
        if any(a.kind == "kong" for a in actions) and (self.konged or not self.kong_asked):
            self.notes[
                "v1 offers one kong a turn, and none on the dealer's first or after a claim"
            ] += 1
        self.kong_asked = self.konged = self.win_asked = False
        sets = len(self.ours.melds[seat])
        options = []
        for action in actions:
            if action.kind == "discard" and action.tile is not None:
                after = self.ours.hands[seat].copy()
                after[action.tile] -= 1
                options.append((shanten(after, sets), self.rng.random(), action.tile))
        tile = min(options)[2]
        self.giver, self.robbing = seat, False
        self.discarded.add(seat)
        self.blocked = [set(tiles) for tiles in self.ours._blocked]
        self.ours.step(Action("discard", tile))
        return tile

    def choose_claim(self, state: Any) -> int:
        seat, tile = state.player_idx, state.offered_tile
        if self.robbing:
            self.settle_until(seat)
        actions = self.claims_now(seat)
        kinds = {a.kind for a in actions} - {"pass"}
        if self.robbing:  # v1 only asks players who can rob, and doesn't fill in `can_win`
            v1_kinds = {"win"}
        else:
            next_player = seat == (self.giver + 1) % 4
            allowed = {
                "win": state.can_win,
                "kong": state.hand[tile] >= 3,
                "pong": state.can_pong,
                "chow": state.can_chow and next_player,
            }
            v1_kinds = {kind for kind, ok in allowed.items() if ok}
        if tile in self.blocked[seat] and v1_kinds - kinds:
            self.same("claims", sorted(v1_kinds - kinds - {"win", "pong"}), [])
            self.notes["v1 has no missed-discard rule"] += 1
            v1_kinds -= {"win", "pong"}
        if ("win" in kinds) != ("win" in v1_kinds):
            self.judge_win(state, tile, theirs="win" in v1_kinds, ours="win" in kinds)
            actions = [a for a in actions if a != WIN]
        self.same("claims", sorted(kinds - {"win"}), sorted(v1_kinds - {"win"}))
        if not self.claims_now(seat):
            return 0
        claims = [a for a in actions if a != PASS]
        choice = PASS
        if WIN in claims and self.rng.random() < 0.95:
            choice = WIN
        elif [a for a in claims if a != WIN] and self.rng.random() < 0.45:
            rest = [a for a in claims if a != WIN]
            choice = self.chow = rest[self.rng.integers(len(rest))]
        self.ours.step(choice)
        return {"pass": 0, "win": 1, "kong": 2, "pong": 3, "chow": 4}[choice.kind]

    def choose_chow_combo(self, state: Any) -> tuple[int, ...]:
        low = self.chow.tile
        assert low is not None
        return tuple(t for t in range(low, low + 3) if t != state.offered_tile)

    # --- Checks ---

    def same(self, what: str, ours: Any, theirs: Any) -> None:
        if ours != theirs:
            raise Unexplained(f"{what}: ours {ours}, v1 {theirs}")

    def claims_now(self, seat: int) -> list[Action]:
        actions = self.ours.legal_actions()
        return actions if PASS in actions and self.ours.current == seat else []

    def settle_until(self, seat: int | None) -> None:
        """Pass for players that our engine asks and v1 doesn't, checking why v1 doesn't."""
        while PASS in self.ours.legal_actions() and self.ours.current != seat:
            other = self.ours.current
            if WIN not in self.ours.legal_actions():
                raise Unexplained("a claim that v1 never asked about")
            state = self.theirs._build_state(self.theirs.players[other], self.ours._offered)
            self.judge_win(state, self.ours._offered, theirs=False, ours=True)
            self.ours.step(PASS)

    def my_turn(self, state: Any) -> list[Action]:
        """Both engines must agree on everything on the table."""
        self.settle_until(None)
        if self.ours.done and "eight flowers" in self.ours.receipt:
            raise EightFlowers
        seat = state.player_idx
        self.same("the hand is over", self.ours.done, False)
        self.same("whose turn it is", self.ours.current, seat)
        self.same(
            "the tiles left", self.ours.wall.remaining, len(self.theirs.wall) - self.theirs.front
        )
        for player in self.theirs.players:
            i = player.idx
            self.same("the hand", self.ours.hands[i].tolist(), player.hand)
            self.same("the bonus tiles", sorted(self.ours.bonus[i]), sorted(player.bonus_tiles))
            table = [(m.kind, m.tile, m.concealed) for m in self.ours.melds[i]]
            v1_table = [
                (m["type"], m["tile"] if "tile" in m else m["tiles"][0], m["concealed"])
                for m in player.melds
            ]
            self.same("the sets on the table", sorted(table), sorted(v1_table))
        self.watch_the_wall()
        return self.ours.legal_actions()

    def watch_the_wall(self) -> None:
        wall, front = self.theirs.wall, self.theirs.front
        exhausted = len(wall) - front <= RESERVED_TILES
        if exhausted and not self.was_exhausted and len(wall) == self.wall_size:
            self.last_tile = wall[front - 1]
        self.wall_size, self.was_exhausted = len(wall), exhausted

    def describe_win(
        self, player: Any, tile: int | None, hidden: list[int], self_drawn: bool
    ) -> dict[str, Any]:
        claimed_from = [player] if self_drawn else self.theirs.players
        claimed = any(not m["concealed"] for p in claimed_from for m in p.melds)
        is_last = self_drawn or tile == self.last_tile
        return {
            "hidden": hidden,
            "melds": player.melds,
            "bonus": player.bonus_tiles,
            "seat": player.seat_wind,
            "round": self.ours.round_wind,
            "tile": tile,
            "opening": player.idx not in self.discarded and not claimed,
            "last tile": self.last_tile is not None and is_last,
        }

    def judge_win(self, state: Any, tile: int | None, theirs: bool, ours: bool) -> None:
        """If only one engine allows a win, the small win checker decides who is right."""
        if theirs == ours:
            return
        player = self.theirs.players[state.player_idx]
        hidden = plus(player.hand, tile) if tile is not None else list(player.hand)
        win = self.describe_win(player, tile, hidden, tile is None)
        full = player.full_hand_for_scoring()
        replaced = self.ours._replacement is not None and tile is None
        win["full"] = plus(full, tile) if tile is not None else full
        win["options"] = {
            "self_draw": tile is None,
            "won_on_replacement": replaced,
            "last_tile": win["last tile"] and not replaced,
            "rob_kong": self.robbing,
            "winning_tile": tile,
            "is_fully_concealed": player.is_fully_concealed,
            "num_kongs": player.kong_count,
        }
        is_real = real_win(hidden, player.melds)
        points = v1_points(self.v1, win, ALL_REPAIRS) if is_real else 0
        if ours != (is_real and points >= MIN_POINTS):
            raise Unexplained(f"win: ours {ours}, but real={is_real} with {points} points")
        if theirs and not is_real:
            self.notes["v1 accepts a win that isn't four sets and a pair"] += 1
        elif theirs:
            self.notes["v1 accepts a win worth 0 points"] += 1
        else:
            self.notes["v1 refuses a real win worth 1 point or more"] += 1

    def compare_endings(self, result: Any) -> str:
        while PASS in self.ours.legal_actions():
            self.ours.step(PASS)
        self.watch_the_wall()
        if result.winner is None:
            self.same("the hand is over", self.ours.done, True)
            self.same("the winner", self.ours.winner, None)
            return "same: a draw"
        player = self.theirs.players[result.winner]
        win = self.describe_win(player, result.winning_tile, list(player.hand), result.self_draw)
        win |= self.scored
        if not self.ours.done:  # after a claimed kong, v1 wins without asking
            allowed = WIN in self.ours.legal_actions()
            if not allowed:
                if real_win(player.hand, player.melds):
                    raise Unexplained("v1 won after a kong, ours doesn't allow it")
                self.notes["v1 accepts a win that isn't four sets and a pair"] += 1
                return "v1 ended the hand with a win that isn't real"
            self.ours.step(WIN)
        self.same("the winner", self.ours.winner, result.winner)
        ours, v1_total = total_points(self.ours.receipt), min(result.fan, LIMIT)
        if ours == v1_total:
            return "same: winner and points"
        reason = explain_points(self.v1, win, v1_total, ours)
        if reason.startswith("UNEXPLAINED"):
            return f"{reason} {self.ours.receipt}"
        self.notes[reason] += 1
        return "same winner, points differ"


def run(job: tuple[str, range]) -> list[tuple[int, str, Counter[str]]]:
    folder, seeds = job
    v1 = load_v1(folder)
    original = v1.fans.count_fans
    results = []
    for seed in seeds:
        v1.fans.count_fans = original
        results.append((seed, *play(v1, seed)))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("v1", help="v1's sg-mahjong folder")
    parser.add_argument("--hands", type=int, default=10_000)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.hands)
    jobs = [(args.v1, seeds[i :: args.processes]) for i in range(args.processes)]
    with Pool(args.processes) as pool:
        results = [result for part in pool.map(run, jobs) for result in part]

    endings = Counter(
        ending.split(":")[0] if "UNEXP" in ending else ending for _, ending, _ in results
    )
    notes = sum((notes for _, _, notes in results), Counter[str]())
    hands_with = Counter(note for _, _, notes in results for note in notes)
    print(f"{len(results)} hands\n\nHow they ended")
    for ending, count in endings.most_common():
        print(f"{count:7}  {ending}")
    print("\nDifferences explained by a v1 mistake (times, hands)")
    for note, count in notes.most_common():
        print(f"{count:7} {hands_with[note]:6}  {note}")
    unexplained = [(seed, ending) for seed, ending, _ in results if "UNEXPLAINED" in ending]
    print(f"\nUnexplained: {len(unexplained)}")
    for seed, ending in sorted(unexplained)[:20]:
        print(f"  seed {seed}: {ending}")
    sys.exit(bool(unexplained))


if __name__ == "__main__":
    main()
