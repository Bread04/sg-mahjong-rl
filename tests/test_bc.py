"""The network and its copying (ADR 0027). Skipped where PyTorch isn't installed, as in CI."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sgmj.env.pz_env import NUM_ACTIONS, MahjongEnv  # noqa: E402
from sgmj.rl.bc import Settings, agreement, load, network_player, train  # noqa: E402
from sgmj.rl.collect import collect, split, unpack  # noqa: E402
from sgmj.rl.model import Block, PolicyNet  # noqa: E402


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("hands")
    collect(folder, hands=20, bump=0.05, workers=1, per_file=20)
    return folder


def some_input(size: int = 3):
    mask = torch.zeros(size, NUM_ACTIONS, dtype=torch.bool)
    mask[:, [2, 40, 69, 73]] = True
    return torch.rand(size, 40, 34), mask


def test_illegal_moves_get_no_chance() -> None:
    grid, mask = some_input()
    chances = PolicyNet(channels=16, blocks=2)(grid, mask).softmax(1)
    assert chances.shape == (3, NUM_ACTIONS)
    assert (chances[~mask] == 0).all()
    assert (chances[mask] > 0).all()


def test_a_block_with_nothing_to_add_passes_its_input_through() -> None:
    block = Block(16)
    for weight in block.parameters():
        torch.nn.init.zeros_(weight)
    x = torch.rand(2, 16, 34)
    assert torch.equal(block(x), x)


def test_every_weight_learns() -> None:
    net = PolicyNet(channels=16, blocks=3)
    grid, _ = some_input()
    net(grid, torch.ones(3, NUM_ACTIONS, dtype=torch.bool)).square().sum().backward()
    for name, weight in net.named_parameters():
        assert weight.grad is not None and weight.grad.abs().sum() > 0, name


def test_the_big_network_is_about_20_layers_and_3_million_weights() -> None:
    net = PolicyNet(**vars(Settings().shape))
    layers = [m for b in net.blocks for m in b.modules() if isinstance(m, torch.nn.Conv1d)]
    assert len(layers) == 20
    assert 2.7e6 < sum(w.numel() for w in net.parameters()) < 3.5e6


def test_it_memorises_a_few_hands_but_saves_the_version_best_on_new_ones(data, tmp_path) -> None:
    settings = Settings(channels=48, blocks=2, epochs=30, batch=128, device="cpu")
    last = train(data, tmp_path / "net.pt", settings)
    best, saved = load(tmp_path / "net.pt")
    assert saved == settings
    shard = np.load(next(data.glob("*.npz")))
    new = split(shard["hand"])

    def share(net: PolicyNet, rows: np.ndarray) -> float:
        return agreement(net, *(torch.from_numpy(shard[k][rows]) for k in ("grid", "mask", "move")))

    assert share(last, ~new) > 0.95
    assert share(last, new) < 0.8  # it never trained on these
    assert share(best, new) > share(last, new)


def test_a_saved_network_plays_legal_repeatable_hands(tmp_path) -> None:
    settings = Settings(channels=16, blocks=1, device="cpu")
    path = tmp_path / "net.pt"
    torch.manual_seed(0)
    net = PolicyNet(**vars(settings.shape))
    torch.save({"settings": vars(settings), "weights": net.state_dict()}, path)

    def play() -> list[int]:
        env, player, moves = MahjongEnv(), network_player(path, 0), []
        env.reset(seed=1)
        while not env.game.done:
            seen = env.observe(env.agent_selection)
            moves.append(player(seen["observation"], seen["action_mask"]))
            env.step(moves[-1])  # refuses an illegal move
        return moves

    assert play() == play()


def test_the_network_reads_the_same_grid_in_training_and_in_play(data, tmp_path) -> None:
    settings = Settings(channels=16, blocks=1, device="cpu")
    net = PolicyNet(**vars(settings.shape))
    path = tmp_path / "net.pt"
    torch.save({"settings": vars(settings), "weights": net.state_dict()}, path)
    shard = np.load(next(data.glob("*.npz")))
    grids, masks = shard["grid"][:50], shard["mask"][:50]
    player = network_player(path, 0)
    played = [player(unpack(g), m) for g, m in zip(grids, masks, strict=True)]
    share = agreement(net, torch.from_numpy(grids), torch.from_numpy(masks), torch.tensor(played))
    assert share == 1
