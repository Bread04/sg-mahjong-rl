"""Self-play and PPO (ADR 0028). Skipped where PyTorch isn't installed, as in CI."""

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sgmj.env.pz_env import NUM_ACTIONS, MahjongEnv  # noqa: E402
from sgmj.eval.duplicate import FIRST_SEED  # noqa: E402
from sgmj.rl import ppo  # noqa: E402
from sgmj.rl.bc import Settings, load, network_player  # noqa: E402
from sgmj.rl.collect import unpack  # noqa: E402
from sgmj.rl.model import CoachNet, PolicyNet  # noqa: E402
from sgmj.rl.self_play import GREEDY, NEWEST, OLDER, SELF, Job, Table, play  # noqa: E402


@pytest.fixture(scope="module")
def start(tmp_path_factory):
    """A tiny untrained network."""
    path = tmp_path_factory.mktemp("net") / "start.pt"
    torch.manual_seed(0)
    settings = Settings(channels=16, blocks=1, device="cpu")
    net = PolicyNet(**vars(settings.shape))
    torch.save({"settings": vars(settings), "weights": net.state_dict()}, path)
    return path


def job(start, **changes) -> Job:
    base = Job(first_seed=ppo.FIRST_SEED, hands=6, learner=start, stamp=0, older=(start,) * 3)
    return replace(base, **changes)


def test_replaying_the_saved_moves_gives_the_same_tables_and_money(start) -> None:
    """Every grid, hidden hand and reward must belong to its own move."""
    got = play(job(start, hands=3, against_self=1.0, against_older=0.0))
    ends = np.flatnonzero(got.last) + 1
    paths = iter(np.split(np.arange(len(got.moves)), ends[:-1]))
    for seed in range(ppo.FIRST_SEED, ppo.FIRST_SEED + 3):
        env = MahjongEnv()
        env.reset(seed=seed)
        rows = [next(paths).tolist() for _ in range(4)]
        owed: dict[int, float] = {}
        current: dict[int, int] = {}
        while not env.game.done:
            seat = env.game.current
            seen = env.observe(env.agent_selection)
            move = int(seen["action_mask"].argmax())
            if seen["action_mask"].sum() > 1:
                row = rows[seat].pop(0)
                assert np.array_equal(unpack(got.grids[row]), seen["observation"])
                assert np.array_equal(got.masks[row], seen["action_mask"])
                for k in range(3):
                    assert np.array_equal(got.hidden[row][k], env.game.hands[(seat + k + 1) % 4])
                move = int(got.moves[row])
                owed[seat] = 0.0
                current[seat] = row
            env.step(move)
            for s in owed:
                owed[s] += env.rewards[f"player_{s}"]
            # A seat's next choice closes the last one
            if not env.game.done and env.observe(env.agent_selection)["action_mask"].sum() > 1:
                s = env.game.current
                if s in owed:
                    assert got.rewards[current[s]] == owed[s]
        assert all(got.rewards[current[s]] == owed[s] for s in owed)
        assert not any(rows)


def test_every_dollar_after_a_first_choice_is_counted(start, monkeypatch) -> None:
    """Including money that arrives while nobody has a real choice."""
    steps, step = [], MahjongEnv.step

    def pay_everyone_a_dollar(env: MahjongEnv, move: int) -> None:
        step(env, move)
        env.rewards = dict.fromkeys(env.rewards, 1.0)
        steps.append(move)

    monkeypatch.setattr(MahjongEnv, "step", pay_everyone_a_dollar)
    table = Table(ppo.FIRST_SEED, job(start, against_self=1.0, against_older=0.0))
    before: dict[int, int] = {}
    while not table.env.game.done:
        before.setdefault(table.env.game.current, len(steps))
        table.choose(int(np.flatnonzero(table.mask)[-1]), 0.0)
    assert len(before) == 4
    for seat, rows in table.choices.items():
        assert sum(row[-1] for row in rows) == len(steps) - before[seat]


def test_each_seat_is_played_by_the_right_player(start) -> None:
    for against_older, others in ((1.0, {0, 1, 2}), (0.0, {3})):
        for seed in range(ppo.FIRST_SEED, ppo.FIRST_SEED + 5):
            table = Table(seed, job(start, against_self=0.0, against_older=against_older))
            seen: dict[int, set[int]] = {}
            while not table.env.game.done:
                seen.setdefault(table.env.game.current, set()).add(table.player())
                table.choose(int(np.flatnonzero(table.mask)[0]), 0.0)
            assert seen.pop(table.me) == {NEWEST}
            assert all(len(players) == 1 for players in seen.values())
            assert set.union(*seen.values()) <= others
            if against_older:
                assert len(set.union(*seen.values())) == len(seen)


def test_moves_are_drawn_by_chance_not_always_the_favourite(start) -> None:
    got = play(job(start, hands=20, against_self=1.0))
    net = load(start)[0]
    grids = torch.from_numpy(np.stack([unpack(g) for g in got.grids]))
    with torch.no_grad():
        best = net(grids, torch.from_numpy(got.masks)).softmax(1).max(1).values.numpy()
    favourite = np.isclose(np.exp(got.logps), best, atol=1e-5)
    assert abs(favourite.mean() - best.mean()) < 0.05


def test_the_saved_chance_is_the_networks_own(start) -> None:
    got = play(job(start))
    net = load(start)[0]
    grids = torch.from_numpy(np.stack([unpack(g) for g in got.grids]))
    chances = net(grids, torch.from_numpy(got.masks)).log_softmax(1)
    mine = chances[torch.arange(len(got.moves)), torch.from_numpy(got.moves)]
    assert np.allclose(mine.detach().numpy(), got.logps, atol=1e-4)


def test_only_the_newest_version_learns(start) -> None:
    """Four seats learn at a table of its own copies, but one when others are playing."""
    for against_self, against_older, kind, seats in (
        (1.0, 0.0, SELF, 4),
        (0.0, 1.0, OLDER, 1),
        (0.0, 0.0, GREEDY, 1),
    ):
        got = play(job(start, against_self=against_self, against_older=against_older))
        assert (got.kinds == kind).all()
        assert got.last.sum() == 6 * seats


def test_the_mix_of_opponents_is_the_one_asked_for(start) -> None:
    kinds = [Table(ppo.FIRST_SEED + i, job(start)).kind for i in range(1000)]
    assert np.allclose(np.bincount(kinds) / 1000, [0.5, 0.3, 0.2], atol=0.05)


def test_the_same_job_plays_the_same_hands(start) -> None:
    once, again = play(job(start)), play(job(start))
    for a, b in zip(once, again, strict=True):
        assert np.array_equal(a, b)


def test_practice_never_uses_an_evaluation_deal() -> None:
    assert ppo.FIRST_SEED > FIRST_SEED + 1_000_000


def test_credit_stops_at_the_end_of_a_hand() -> None:
    rewards = np.array([0.0, 8.0, 0.0, -2.0])
    values = np.array([1.0, 3.0, 1.0, 0.0])
    last = np.array([False, True, False, True])
    # Hand 1: surprises 3-1=2 and 8-3=5. Hand 2: 0-1=-1 and -2-0=-2. Half of the next is added.
    assert np.allclose(ppo.credit(rewards, values, last, lam=0.5), [4.5, 5.0, -2.0, -2.0])


def test_the_clip_stops_paying_after_a_big_change() -> None:
    old = torch.zeros(1)
    for change, gain, expected in ((0.5, 1.0, 0.0), (-0.5, 1.0, -1.0), (-0.5, -1.0, 0.0)):
        new = torch.tensor([change], requires_grad=True)
        ppo.player_loss(new, old, torch.tensor([gain]), clip=0.2).backward()
        assert torch.sign(new.grad).item() == expected


def test_the_coach_is_told_the_money_in_tens_of_dollars(start) -> None:
    got = play(job(start))
    learner = ppo.Learner(load(start)[0], ppo.SelfPlay(device="cpu", lam=1.0))
    batch, _ = learner.score(got)
    # With lam=1 the target is simply all the money still to come, whatever the coach guessed
    to_come = ppo.credit(got.rewards / 10, np.zeros(len(got.moves)), got.last, 1.0)
    assert np.allclose(batch.target.numpy(), to_come, atol=1e-4)


def test_curiosity_spreads_the_chances() -> None:
    def spread(curiosity: float) -> float:
        torch.manual_seed(0)
        settings = ppo.SelfPlay(device="cpu", learning_rate=1e-3, epochs=20, curiosity=curiosity)
        learner = ppo.Learner(PolicyNet(16, 1), settings)
        batch = a_batch()
        learner.study(batch, pull=0.0, coach_only=False)
        with torch.no_grad():
            chances = learner.player(ppo.to_grid(batch.grid), batch.mask).softmax(1)
        return float(-(chances * chances.clamp_min(1e-9).log()).sum(1).mean())

    assert spread(1.0) > spread(-1.0)


def a_batch(size: int = 64) -> ppo.Batch:
    mask = torch.zeros(size, NUM_ACTIONS, dtype=torch.bool)
    mask[:, [2, 40, 69, 73]] = True
    return ppo.Batch(
        grid=torch.randint(0, 4, (size, 40, 34), dtype=torch.uint8),
        hidden=torch.randint(0, 4, (size, 3, 34), dtype=torch.uint8),
        mask=mask,
        move=torch.full((size,), 40),
        logp=torch.zeros(size),
        gain=torch.zeros(size),
        target=torch.zeros(size),
    )


def test_the_coach_uses_hidden_hands_only_when_allowed() -> None:
    batch = a_batch()
    other = batch._replace(hidden=batch.hidden.flip(0))
    torch.manual_seed(0)
    coach = CoachNet(channels=16, blocks=1)
    assert not torch.equal(coach(ppo.coach_view(batch, True)), coach(ppo.coach_view(other, True)))
    assert torch.equal(coach(ppo.coach_view(batch, False)), coach(ppo.coach_view(other, False)))


def test_a_better_than_expected_move_becomes_likelier() -> None:
    torch.manual_seed(0)
    learner = ppo.Learner(PolicyNet(16, 1), ppo.SelfPlay(device="cpu", learning_rate=1e-3))
    batch = a_batch()
    scores = learner.player(ppo.to_grid(batch.grid), batch.mask).log_softmax(1).detach()
    move = torch.where(torch.arange(64) % 2 == 0, 40, 2)
    gain = torch.where(torch.arange(64) % 2 == 0, 1.0, -1.0)  # move 40 went well, move 2 badly
    batch = batch._replace(move=move, gain=gain, logp=scores[torch.arange(64), move])
    learner.study(batch, pull=0.0, coach_only=False)
    after = learner.player(ppo.to_grid(batch.grid), batch.mask).log_softmax(1)
    assert (after[:, 40] - after[:, 2]).mean() > (scores[:, 40] - scores[:, 2]).mean()


def test_the_pull_keeps_it_near_the_network_it_started_from() -> None:
    def drift(pull: float) -> float:
        torch.manual_seed(0)
        settings = ppo.SelfPlay(device="cpu", learning_rate=1e-3, epochs=10)
        learner = ppo.Learner(PolicyNet(16, 1), settings)
        batch = a_batch()
        view = ppo.to_grid(batch.grid), batch.mask
        first = learner.player(*view).softmax(1).detach()
        move = torch.where(torch.arange(64) % 2 == 0, 40, 2)
        gain = torch.where(torch.arange(64) % 2 == 0, 1.0, -1.0)
        batch = batch._replace(move=move, gain=gain, logp=first[torch.arange(64), move].log())
        learner.study(batch, pull=pull, coach_only=False)
        return float((learner.player(*view).softmax(1) - first).abs().mean().detach())

    assert drift(10.0) < drift(0.0) / 2


def test_the_pull_fades_to_nothing_halfway() -> None:
    settings = ppo.SelfPlay(rounds=100, pull=0.4)
    assert ppo.pull_at(0, settings) == 0.4
    assert ppo.pull_at(25, settings) == pytest.approx(0.2)
    assert ppo.pull_at(50, settings) == ppo.pull_at(99, settings) == 0


def tiny(**changes) -> ppo.SelfPlay:
    base = ppo.SelfPlay(rounds=4, hands=16, tables=8, saves=2, coach_first=2, device="cpu")
    return replace(base, **changes)


def test_the_player_waits_while_the_coach_learns(start, tmp_path) -> None:
    ppo.train(start, tmp_path, tiny(rounds=2, saves=1), workers=1)
    before, after = load(start)[0].state_dict(), load(tmp_path / "v01.pt")[0].state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_a_run_saves_versions_that_can_play(start, tmp_path) -> None:
    ppo.train(start, tmp_path, tiny(), workers=1)
    assert sorted(p.name for p in tmp_path.glob("v*.pt")) == ["v00.pt", "v01.pt", "v02.pt"]
    assert torch.load(tmp_path / "v02.pt")["coach"]
    first, last = (load(tmp_path / f"v{n}.pt")[0].state_dict() for n in ("00", "02"))
    assert any(not torch.equal(first[k], last[k]) for k in first)
    env = MahjongEnv()
    env.reset(seed=1)
    player = network_player(tmp_path / "v02.pt", 0)
    while not env.game.done:
        seen = env.observe(env.agent_selection)
        env.step(player(seen["observation"], seen["action_mask"]))


def test_every_round_uses_new_deals_the_newest_network_and_the_whole_league(
    start, tmp_path, monkeypatch
) -> None:
    jobs = []
    monkeypatch.setattr(ppo, "play", lambda j: (jobs.append(j), play(j))[1])
    ppo.train(start, tmp_path, tiny(rounds=6, saves=6, coach_first=6), workers=1)
    seeds = [seed for j in jobs for seed in range(j.first_seed, j.first_seed + j.hands)]
    assert len(seeds) == len(set(seeds)) == 6 * 16
    assert len({j.stamp for j in jobs}) == 6
    assert len({path for j in jobs for path in j.older}) > 2


def test_a_run_never_writes_over_another(start, tmp_path) -> None:
    (tmp_path / "v00.pt").touch()
    with pytest.raises(ValueError, match="already"):
        ppo.train(start, tmp_path, tiny(), workers=1)
