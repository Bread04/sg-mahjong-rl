"""Tests for the Exercise 5 visualiser's server side: what the page shows must be the real thing."""

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pettingzoo")

from exercises.rl_basics import connect_four_ui as UI  # noqa: E402
from exercises.rl_basics.connect_four import Agent  # noqa: E402

pytestmark = pytest.mark.exercise


@pytest.fixture
def agent() -> Agent:
    torch.manual_seed(0)
    return Agent(84, 7)


def test_full_column_has_a_chance_before_the_mask_and_none_after(agent: Agent) -> None:
    now = UI.analyse(agent, [3] * 6, agent_first=True)["positions"][-1]
    assert now["legal"][3] is False
    assert now["before"][3] > 0
    assert now["after"][3] == 0
    assert sum(now["after"]) == pytest.approx(1)


def test_a_lost_game_blames_the_last_move_for_the_whole_surprise(agent: Agent) -> None:
    game = UI.analyse(agent, [1, 0, 2, 0, 1, 0, 2, 0], agent_first=True)
    assert game["result"] == -1
    assert game["line"] == [14, 21, 28, 35]  # column 0, bottom four squares
    last_forecast = game["positions"][6]["value"]
    assert game["advantages"][-1] == pytest.approx(-1 - last_forecast)
    assert len(game["advantages"]) == 4


def test_only_the_agents_turns_carry_its_thinking(agent: Agent) -> None:
    game = UI.analyse(agent, [3, 2], agent_first=False)
    assert [("value" in p) for p in game["positions"]] == [False, True, False]
    assert game["result"] is None and game["advantages"] is None


@pytest.mark.parametrize("moves", [[3] * 7, [9], [-1], ["3"], [True], [0, 1] * 4])
def test_impossible_games_are_refused(agent: Agent, moves: list[object]) -> None:
    with pytest.raises(ValueError):
        UI.analyse(agent, moves, agent_first=True)


def test_server_serves_the_page_answers_and_refuses_bad_requests(
    agent: Agent, tmp_path: Path
) -> None:
    run = tmp_path / "mask_seed0"
    run.mkdir()
    torch.save(agent.state_dict(), run / "agent_0051200.pt")
    server = UI.make_server(tmp_path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"

    def analyse(body: object) -> dict[str, object]:
        request = urllib.request.Request(f"{url}/api/analyse", json.dumps(body).encode())
        with urllib.request.urlopen(request) as r:
            answer: dict[str, object] = json.load(r)
        return answer

    try:
        with urllib.request.urlopen(url) as r:
            assert b"<!DOCTYPE html>" in r.read()
        with urllib.request.urlopen(f"{url}/api/agents") as r:
            assert json.load(r) == {"mask_seed0": [51200]}
        good = {"run": "mask_seed0", "step": 51200, "moves": [3], "agent_first": True}
        assert analyse(good)["result"] is None
        for bad in ({**good, "step": 1}, {**good, "moves": [9]}, {"run": "mask_seed0"}, []):
            with pytest.raises(urllib.error.HTTPError) as e:
                analyse(bad)
            assert e.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
