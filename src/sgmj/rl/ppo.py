"""PPO self-play: learn from money won and lost (ADR 0028). The method is Exercise 4's.

Run:   uv run python -m sgmj.rl.ppo --name first --start runs/bc/small.pt
Watch: uv run tensorboard --logdir runs/ppo
"""

from __future__ import annotations

import argparse
import copy
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from sgmj.rl.bc import load, to_grid
from sgmj.rl.model import CoachNet, PolicyNet
from sgmj.rl.self_play import GREEDY, OLDER, Array, Job, Played, play

FIRST_SEED = 10_000_000_000  # practice deals, far above the evaluation ones
DOLLARS = 10.0  # the coach thinks in tens of dollars, to keep its numbers small


@dataclass(frozen=True)
class SelfPlay:
    rounds: int = 400  # each round: play, score, study
    hands: int = 2_000  # per round
    tables: int = 100  # played side by side by one worker
    against_self: float = 0.5
    against_older: float = 0.3  # the rest are against greedy
    saves: int = 20  # versions kept, spread evenly over the run
    coach_first: int = 10  # rounds where only the coach learns
    pull: float = 0.1  # towards the network it started from, gone by halfway
    coach_sees_all: bool = True
    coach_channels: int = 64
    coach_blocks: int = 2
    epochs: int = 3
    batch: int = 1024
    learning_rate: float = 1e-4
    coach_rate: float = 1e-3
    clip: float = 0.2
    lam: float = 0.95
    curiosity: float = 0.01  # the entropy bonus: keep trying other moves
    seed: int = 0
    device: str = "cuda"


class Batch(NamedTuple):
    grid: Tensor
    hidden: Tensor
    mask: Tensor
    move: Tensor
    logp: Tensor
    gain: Tensor  # how much better than the coach expected
    target: Tensor  # what the coach should have said


def credit(rewards: Array, values: Array, last: Array, lam: float) -> Array:
    """GAE, as in Exercise 1. No discount: a dollar at the end of a hand is still a dollar."""
    gains = np.zeros(len(rewards))
    after = 0.0
    for t in reversed(range(len(rewards))):
        going = not last[t]  # credit must not cross into the next hand
        surprise = rewards[t] + (values[t + 1] if going else 0.0) - values[t]
        gains[t] = after = surprise + (lam * after if going else 0.0)
    return gains


def player_loss(new: Tensor, old: Tensor, gain: Tensor, clip: float) -> Tensor:
    """PPO's clipped loss: no extra credit once a move's chance has changed by more than `clip`."""
    ratio = (new - old).exp()
    return -torch.min(ratio * gain, ratio.clamp(1 - clip, 1 + clip) * gain).mean()


def pull_at(round_: int, settings: SelfPlay) -> float:
    return settings.pull * max(0.0, 1 - 2 * round_ / settings.rounds)


def coach_view(batch: Batch, sees_all: bool) -> Tensor:
    hidden = batch.hidden.float()
    return torch.cat([to_grid(batch.grid), hidden if sees_all else hidden * 0], dim=1)


class Learner:
    def __init__(self, player: PolicyNet, settings: SelfPlay) -> None:
        self.settings = settings
        self.player = player.to(settings.device).train()
        self.start = copy.deepcopy(self.player).requires_grad_(False)
        coach = CoachNet(settings.coach_channels, settings.coach_blocks)
        self.coach = coach.to(settings.device)
        self.player_steps = torch.optim.Adam(self.player.parameters(), settings.learning_rate)
        self.coach_steps = torch.optim.Adam(self.coach.parameters(), settings.coach_rate)

    def score(self, played: Played) -> tuple[Batch, float]:
        """Compare what happened with what the coach expected. Also returns how well it guessed."""
        on = self.settings.device
        grid, hidden, mask, move = (torch.from_numpy(c).to(on) for c in played[:4])
        logp = torch.from_numpy(played.logps).float().to(on)
        batch = Batch(grid, hidden, mask, move, logp, logp, logp)
        with torch.no_grad():
            parts = (Batch(*p) for p in zip(*(c.split(8192) for c in batch), strict=True))
            guesses = [self.coach(coach_view(p, self.settings.coach_sees_all)) for p in parts]
        values = torch.cat(guesses).double().cpu().numpy()
        gains = credit(played.rewards / DOLLARS, values, played.last, self.settings.lam)
        targets = gains + values
        gain, target = (torch.from_numpy(x).float().to(on) for x in (gains, targets))
        explained = 1 - gains.var() / targets.var()  # 1 is perfect, 0 is a guess at the average
        return batch._replace(gain=gain, target=target), float(explained)

    def study(self, batch: Batch, pull: float, coach_only: bool) -> dict[str, float]:
        s = self.settings
        notes = []
        for _ in range(s.epochs):
            for rows in torch.randperm(len(batch.move), device=s.device).split(s.batch):
                b = Batch(*(column[rows] for column in batch))
                miss = (self.coach(coach_view(b, s.coach_sees_all)) - b.target).square().mean()
                self._step(self.coach, self.coach_steps, miss)
                if coach_only:
                    continue
                scores = self.player(to_grid(b.grid), b.mask).log_softmax(1)
                new = scores.gather(1, b.move[:, None]).squeeze(1)
                gain = (b.gain - b.gain.mean()) / (b.gain.std() + 1e-8)
                # An illegal move's log chance is -inf. Times its chance of 0 that is nan, so use 0
                logs = scores.masked_fill(~b.mask, 0.0)
                spread = -(scores.exp() * logs).sum(1).mean()
                loss = player_loss(new, b.logp, gain, s.clip) - s.curiosity * spread
                if pull:
                    with torch.no_grad():
                        first = self.start(to_grid(b.grid), b.mask).log_softmax(1)
                    first_logs = first.masked_fill(~b.mask, 0.0)
                    drift = (first.exp() * (first_logs - logs)).sum(1).mean()
                    loss = loss + pull * drift
                self._step(self.player, self.player_steps, loss)
                with torch.no_grad():
                    log_ratio = new - b.logp
                    change = log_ratio.exp() - 1
                    kl, clipped = (change - log_ratio).mean(), (change.abs() > s.clip).float()
                notes.append(torch.stack([kl, clipped.mean(), spread.detach()]))
        if not notes:
            return {}
        means = torch.stack(notes).mean(0).tolist()
        return dict(zip(("change", "clipped", "curiosity"), means, strict=True))

    @staticmethod
    def _step(net: nn.Module, steps: torch.optim.Optimizer, loss: Tensor) -> None:
        steps.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        steps.step()


def _money(kinds: Array, money: Array, kind: int) -> str:
    mine = money[kinds == kind]
    if len(mine) < 2:
        return "no hands"
    return f"${mine.mean():.2f} ± {1.96 * mine.std(ddof=1) / np.sqrt(len(mine)):.2f}"


def train(start: Path, folder: Path, settings: SelfPlay, workers: int) -> None:
    """Save versions v00, v01... in `folder`. v00 is the network it started from."""
    from torch.utils.tensorboard import SummaryWriter  # slow to import, and players don't need it

    if any(folder.glob("v*.pt")):
        raise ValueError(f"{folder} already holds a run")
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(settings.seed)
    luck = np.random.default_rng(settings.seed)
    net, shape = load(start)
    learner = Learner(net, settings)
    versions: list[Path] = []

    def save(path: Path) -> Path:
        weights, coach = (
            {k: v.cpu() for k, v in net.state_dict().items()}
            for net in (learner.player, learner.coach)
        )
        about = {"settings": asdict(shape), "self_play": asdict(settings), "start": str(start)}
        torch.save({**about, "weights": weights, "coach": coach}, path)
        return path

    versions.append(save(folder / "v00.pt"))
    writer = SummaryWriter(str(folder))
    seed = FIRST_SEED * (settings.seed + 1)
    recent: list[tuple[Array, Array, Array]] = []
    began = time.perf_counter()
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        for round_ in range(settings.rounds):
            newest = save(folder / "newest.pt")
            jobs = []
            for _ in range(0, settings.hands, settings.tables):
                a, b, c = (versions[i] for i in luck.integers(len(versions), size=3))
                mix = settings.against_self, settings.against_older
                jobs.append(Job(seed, settings.tables, newest, round_, (a, b, c), *mix))
                seed += settings.tables
            parts = list(pool.map(play, jobs) if pool else map(play, jobs))
            played = Played(*(np.concatenate(c) for c in zip(*parts, strict=True)))

            batch, explained = learner.score(played)
            coach_only = round_ < settings.coach_first
            notes = learner.study(batch, pull_at(round_, settings), coach_only)

            notes |= {"coach": explained, "wins": played.won.mean(), "throws": played.threw.mean()}
            for kind, name in ((GREEDY, "greedy"), (OLDER, "older")):
                if (played.kinds == kind).any():
                    notes[f"money/{name}"] = played.money[played.kinds == kind].mean()
            for name, value in notes.items():
                writer.add_scalar(name, value, round_)
            recent.append((played.kinds, played.money, played.threw))
            if (round_ + 1) % max(1, settings.rounds // settings.saves) == 0:
                versions.append(save(folder / f"v{len(versions):02d}.pt"))
                kinds, money, threw = (np.concatenate(c) for c in zip(*recent, strict=True))
                recent.clear()
                print(
                    f"{versions[-1].stem} round {round_ + 1}, {time.perf_counter() - began:.0f}s: "
                    f"vs greedy {_money(kinds, money, GREEDY)}, "
                    f"vs older {_money(kinds, money, OLDER)}, "
                    f"throws winner {threw[kinds == GREEDY].mean():.1%}, coach {explained:.2f}, "
                    + ", ".join(
                        f"{k} {notes[k]:.3f}"
                        for k in ("change", "clipped", "curiosity")
                        if k in notes
                    ),
                    flush=True,
                )
    finally:
        writer.close()
        if pool:
            pool.shutdown(cancel_futures=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Improve a network by self-play.")
    parser.add_argument("--name", required=True, help="versions are saved in runs/ppo/<name>")
    parser.add_argument("--start", type=Path, default=Path("runs/bc/small.pt"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    for field, default in asdict(SelfPlay()).items():
        flag = f"--{field.replace('_', '-')}"
        if isinstance(default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
        else:
            parser.add_argument(flag, type=type(default), default=default)
    args = vars(parser.parse_args())
    name, start, workers = args.pop("name"), args.pop("start"), args.pop("workers")
    train(start, Path("runs/ppo") / name, SelfPlay(**args), workers)


if __name__ == "__main__":
    main()
