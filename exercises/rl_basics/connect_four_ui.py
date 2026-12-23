"""See inside the Exercise 5 agent: play it, or watch it, in a local web page (ADR 0012).

Run:   uv run python -m exercises.rl_basics.connect_four_ui     (Ctrl+C stops it)
Needs trained agents in runs/connect_four/: run exercises.rl_basics.connect_four first.

The page only draws. For every position it asks this server, which replays the moves in the real
game and asks the real agent. The page remembers the game; the server remembers nothing.
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pettingzoo.classic.connect_four.connect_four import raw_env

from exercises.rl_basics.connect_four import GAMMA, LAM, N_ACTIONS, OBS_DIM
from exercises.rl_basics.ppo import Agent
from exercises.rl_basics.returns import gae

PAGE = Path(__file__).with_suffix(".html")


def find_agents(runs: Path) -> dict[int, dict[int, Path]]:
    """Saved copies of the masked agents: seed -> practice moves so far -> file."""
    return {
        int(run.name.removeprefix("mask_seed")): {
            int(f.stem.removeprefix("agent_")): f for f in sorted(run.glob("agent_*.pt"))
        }
        for run in sorted(runs.glob("mask_seed*"))
        if any(run.glob("agent_*.pt"))
    }


def winning_line(board: list[int]) -> list[int]:
    """The four squares that won (numbered 0-41 from the top left), or [] if nobody has."""
    for r in range(6):
        for c in range(7):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if r + 3 * dr < 6 and 0 <= c + 3 * dc < 7:
                    line = [(r + i * dr) * 7 + c + i * dc for i in range(4)]
                    if board[line[0]] and len({board[s] for s in line}) == 1:
                        return line
    return []


def analyse(agent: Agent, moves: list[Any], agent_first: bool) -> dict[str, Any]:
    """Replay a game. Returns every position along the way, with the agent's thinking on its turns.

    Raises ValueError if the moves aren't a possible game.
    """
    env = raw_env()
    env.reset()
    seat = "player_0" if agent_first else "player_1"
    positions: list[dict[str, Any]] = []
    for ply in range(len(moves) + 1):
        over = env.terminations[seat]
        agent_turn = env.agent_selection == seat and not over
        o = env.observe(env.agent_selection)
        mask = o["action_mask"].astype(bool)
        position = {"board": list(env.board), "agent_turn": agent_turn, "legal": mask.tolist()}
        if agent_turn:
            obs = torch.as_tensor(o["observation"].astype(np.float32).reshape(-1))
            with torch.no_grad():
                position["before"] = agent.dist(obs).probs.tolist()
                position["after"] = agent.dist(obs, torch.as_tensor(mask)).probs.tolist()
                position["value"] = agent.value(obs).item()
        positions.append(position)
        if ply < len(moves):
            move = moves[ply]
            if over or type(move) is not int or not 0 <= move < N_ACTIONS or not mask[move]:
                raise ValueError(f"move {ply + 1} isn't possible: {move!r}")
            env.step(move)

    if not env.terminations[seat]:
        return {"positions": positions, "result": None, "line": [], "advantages": None}
    # The same scoring as in training: 0 for every move, and the result on the agent's last one.
    values = np.array([p["value"] for p in positions if p["agent_turn"]])
    rewards, dones = np.zeros_like(values), np.zeros_like(values)
    rewards[-1], dones[-1] = env.rewards[seat], 1
    advantages, _ = gae(rewards, values, dones, 0.0, GAMMA, LAM)
    return {
        "positions": positions,
        "result": env.rewards[seat],
        "line": winning_line(env.board),
        "advantages": advantages.tolist(),
    }


def make_server(runs: Path, port: int) -> ThreadingHTTPServer:
    agents = find_agents(runs)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/agents":
                self._json(200, {seed: list(copies) for seed, copies in agents.items()})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/api/analyse":
                self._json(404, {"error": "not found"})
                return
            try:
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                agent = Agent(OBS_DIM, N_ACTIONS)
                # Only files found at startup can be opened, whatever the request says.
                path = agents[q["seed"]][q["step"]]
                agent.load_state_dict(torch.load(path, weights_only=True))
                self._json(200, analyse(agent, list(q["moves"]), bool(q["agent_first"])))
            except (KeyError, TypeError, ValueError) as e:
                self._json(400, {"error": str(e)})

        def _json(self, status: int, body: object) -> None:
            self._send(status, json.dumps(body).encode(), "application/json")

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass  # one line per click is noise

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)  # this PC only


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8004)
    args = p.parse_args()
    runs = Path("runs/connect_four")
    if not find_agents(runs):
        raise SystemExit(
            "No trained agents found. Train one first (about 2 minutes):\n"
            "  uv run python -m exercises.rl_basics.connect_four --seed 0 --mode mask"
        )
    server = make_server(runs, args.port)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Open {url}  (Ctrl+C stops it)", flush=True)
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
