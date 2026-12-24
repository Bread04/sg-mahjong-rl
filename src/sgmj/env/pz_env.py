"""One hand of Mahjong as a PettingZoo environment (ADR 0025). The rules live in `game.py`."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium.spaces import Box, Dict, Discrete
from pettingzoo import AECEnv

from sgmj.env.game import Action, Game
from sgmj.env.obs import NUM_ROWS, observe
from sgmj.env.scoring import EAST
from sgmj.env.tiles import COPIES_PER_TILE, NUM_TILE_TYPES
from sgmj.env.wall import NUM_SEATS, Wall

# Discards are 0-33. A chow is 68, 69 or 70: the offered tile is its low, middle or high one.
KONG, CHOW, PONG, WIN, PASS = 34, 68, 71, 72, 73
NUM_ACTIONS = 74


def action_number(action: Action, offered: int | None) -> int:
    """The number for a move. `offered` is the tile on offer, which a chow is counted from."""
    if action.kind == "win":
        return WIN
    if action.kind == "pass":
        return PASS
    if action.kind == "pong":
        return PONG
    assert action.tile is not None
    if action.kind == "chow":
        assert offered is not None
        return CHOW + offered - action.tile
    return action.tile + (KONG if action.kind == "kong" else 0)


class MahjongEnv(AECEnv):  # type: ignore[misc]  # PettingZoo ships no types
    metadata = {"name": "sg_mahjong_v0", "render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self.possible_agents = [f"player_{seat}" for seat in range(NUM_SEATS)]
        self.render_mode = None
        self._rng = np.random.default_rng()
        # Built once: PettingZoo seeds these objects, so every call must return the same ones
        self._observation_spaces = {
            agent: Dict(
                {
                    "observation": Box(0, COPIES_PER_TILE, (NUM_ROWS, NUM_TILE_TYPES), np.float32),
                    "action_mask": Box(0, 1, (NUM_ACTIONS,), np.int8),
                }
            )
            for agent in self.possible_agents
        }
        self._action_spaces = {agent: Discrete(NUM_ACTIONS) for agent in self.possible_agents}

    def observation_space(self, agent: str) -> Dict:
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> Discrete:
        return self._action_spaces[agent]

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> None:
        """Deal a new hand. The seed picks the wall, the dealer and the round wind."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        wall = Wall.from_seed(int(self._rng.integers(2**63)))
        dealer, wind = self._rng.integers(NUM_SEATS, size=2).tolist()
        self.start(Game(wall, dealer, EAST + wind))

    def start(self, game: Game) -> None:
        """Play on from any position. Money already paid is not a reward."""
        self.game = game
        self.agents = self.possible_agents[:]
        self.rewards = dict.fromkeys(self.agents, 0.0)
        self._cumulative_rewards = dict.fromkeys(self.agents, 0.0)
        self.truncations = dict.fromkeys(self.agents, False)
        self.infos: dict[str, dict[str, Any]] = {agent: {} for agent in self.agents}
        self._skip_agent_selection = None
        self._next_decision()

    def observe(self, agent: str) -> dict[str, np.ndarray[Any, Any]]:
        mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
        if agent == self._deciding:
            mask[list(self._legal)] = 1
        return {
            "observation": observe(self.game, self.possible_agents.index(agent)),
            "action_mask": mask,
        }

    def step(self, action: int | None) -> None:
        agent = self.agent_selection
        if self.terminations[agent]:
            self._was_dead_step(action)
            return
        if action not in self._legal:
            raise ValueError(f"action {action} is not legal now")
        already_paid = len(self.game.payments)
        self.game.step(self._legal[action])

        self._cumulative_rewards[agent] = 0.0  # the player saw this through last()
        self._clear_rewards()
        for payment in self.game.payments[already_paid:]:
            for name, money in zip(self.possible_agents, payment.money, strict=True):
                self.rewards[name] += float(money)
        self._accumulate_rewards()
        self._next_decision()

    def _next_decision(self) -> None:
        game = self.game
        offered = game.offer.tile if game.offer else None
        self._legal = {action_number(a, offered): a for a in game.legal_actions()}
        self.agent_selection = self.possible_agents[game.current]
        self._deciding = None if game.done else self.agent_selection
        self.terminations = dict.fromkeys(self.agents, game.done)
