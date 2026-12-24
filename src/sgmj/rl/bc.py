"""Behaviour cloning: teach a network to make greedy's moves (ADR 0027).

Run:   uv run python -m sgmj.rl.collect
       uv run python -m sgmj.rl.bc --name big
       uv run python -m sgmj.eval.duplicate --challenger runs/bc/big.pt --opponent greedy
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from sgmj.agents.baselines import Player
from sgmj.env.obs import PLAYABLE_TILES, TILES_LEFT
from sgmj.rl.collect import DATA, split
from sgmj.rl.model import PolicyNet


@dataclass(frozen=True)
class Settings:
    channels: int = 224
    blocks: int = 10
    epochs: int = 6
    batch: int = 1024
    learning_rate: float = 1e-3
    seed: int = 0
    device: str = "cuda"

    @property
    def shape(self) -> SimpleNamespace:
        return SimpleNamespace(channels=self.channels, blocks=self.blocks)


def to_grid(packed: Tensor) -> Tensor:
    """The same as `collect.unpack`, for a batch on the graphics card."""
    grid = packed.float()
    grid[:, TILES_LEFT] /= PLAYABLE_TILES
    return grid


def agreement(net: PolicyNet, grids: Tensor, masks: Tensor, moves: Tensor) -> float:
    """The share of moves where the network's favourite is greedy's choice."""
    with torch.no_grad():
        same = [
            net(to_grid(g), m).argmax(1) == a
            for g, m, a in zip(grids.split(4096), masks.split(4096), moves.split(4096), strict=True)
        ]
    return float(torch.cat(same).float().mean())


def train(folder: Path, out: Path, settings: Settings) -> PolicyNet:
    """Save the version that copies held-out hands best. Returns the last version."""
    torch.manual_seed(settings.seed)
    shards = [np.load(file) for file in sorted(folder.glob("*.npz"))]
    held_out = torch.from_numpy(split(np.concatenate([s["hand"] for s in shards])))
    columns = [
        torch.from_numpy(np.concatenate([s[name] for s in shards]))
        for name in ("grid", "mask", "move")
    ]
    grids, masks, moves = (c[~held_out].to(settings.device) for c in columns)
    check = [c[held_out].to(settings.device) for c in columns]
    del shards, columns

    net = PolicyNet(settings.channels, settings.blocks).to(settings.device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=settings.learning_rate)
    steps = settings.epochs * -(-len(moves) // settings.batch)
    slow_down = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    best, start = 0.0, time.perf_counter()
    print(f"{sum(w.numel() for w in net.parameters()):,} weights, {len(moves):,} choices to copy")
    for epoch in range(1, settings.epochs + 1):
        total = torch.zeros((), device=settings.device)
        for rows in torch.randperm(len(moves), device=settings.device).split(settings.batch):
            with torch.autocast(settings.device, torch.bfloat16, settings.device == "cuda"):
                scores = net(to_grid(grids[rows]), masks[rows])
            loss = nn.functional.cross_entropy(scores, moves[rows])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            slow_down.step()
            total += loss.detach() * len(rows)
        same = agreement(net, *check)
        print(
            f"epoch {epoch}: loss {float(total) / len(moves):.4f}, "
            f"matches greedy on {same:.2%} of held-out moves, {time.perf_counter() - start:.0f}s",
            flush=True,
        )
        if same > best:
            best = same
            out.parent.mkdir(parents=True, exist_ok=True)
            weights = {k: v.cpu() for k, v in net.state_dict().items()}
            torch.save({"settings": asdict(settings), "weights": weights}, out)
    return net


def load(path: Path) -> tuple[PolicyNet, Settings]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    settings = Settings(**saved["settings"])
    net = PolicyNet(settings.channels, settings.blocks)
    net.load_state_dict(saved["weights"])
    return net.eval(), settings


@lru_cache(maxsize=4)
def _ready(path: Path) -> PolicyNet:
    torch.set_num_threads(1)  # many hands are played side by side, so one core each
    return load(path)[0]


def network_player(path: Path, seed: int) -> Player:
    """Always plays the network's favourite move, so the seed is unused."""
    net = _ready(path)

    def act(observation: npt.NDArray[np.float32], mask: npt.NDArray[np.int8]) -> int:
        with torch.no_grad():
            scores = net(torch.from_numpy(observation)[None], torch.from_numpy(mask)[None].bool())
        return int(scores.argmax())

    return act


def main() -> None:
    parser = argparse.ArgumentParser(description="Teach a network to copy greedy.")
    parser.add_argument("--name", required=True, help="saved as runs/bc/<name>.pt")
    parser.add_argument("--data", type=Path, default=DATA)
    for field, default in asdict(Settings()).items():
        parser.add_argument(f"--{field.replace('_', '-')}", type=type(default), default=default)
    args = vars(parser.parse_args())
    name, data = args.pop("name"), args.pop("data")
    train(data, Path("runs/bc") / f"{name}.pt", Settings(**args))


if __name__ == "__main__":
    main()
