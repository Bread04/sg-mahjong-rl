"""Exercise 1: the return/advantage maths every policy-gradient method is built on.

Pure numpy, no torch. Tests live in tests/exercises/test_returns.py and are skipped
until you replace each `raise NotImplementedError`.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def discounted_returns(rewards: Array, dones: Array, gamma: float) -> Array:
    """Monte Carlo return G_t = r_t + gamma * G_{t+1}, resetting to 0 after a terminal step.

    rewards, dones: shape (T,). dones[t] == 1 means the episode ended AFTER step t.
    Returns shape (T,). The final step bootstraps from 0 (assume the rollout ends at a boundary).
    """
    out = np.zeros_like(rewards)
    running = 0.0  # G_{t+1}: the return of the step to the right; 0 past the end
    # Backwards, because G_t needs G_{t+1} (10 -> 5 -> 2.5).
    for t in reversed(range(len(rewards))):
        # KEY LINE: update `running` from G_{t+1} to G_t, using rewards[t], gamma and dones[t].
        # If the episode ended after step t, G_{t+1} belongs to the next game and must count as 0.
        raise NotImplementedError
        out[t] = running
    return out


def gae(
    rewards: Array,
    values: Array,
    dones: Array,
    last_value: float,
    gamma: float,
    lam: float,
) -> tuple[Array, Array]:
    """Generalised Advantage Estimation.

    delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
    A_t     = delta_t + gamma * lam * (1 - done_t) * A_{t+1}

    values[t] = V(s_t); last_value = V(s_T) for the state after the rollout.
    Returns (advantages, returns) where returns = advantages + values (the value-function target).

    Sanity checks to reason through before coding:
      lam = 1 -> advantages equal discounted_returns(...) - values (when last_value = 0)
      lam = 0 -> advantages equal the one-step TD error delta_t
    """
    advantages = np.zeros_like(rewards)
    next_adv = 0.0  # A_{t+1}; 0 past the end of the rollout
    for t in reversed(range(len(rewards))):
        # V(s_{t+1}): the next step's value, or last_value for the state after the rollout.
        # noqa below: unused until you write KEY LINE 1; delete it then.
        next_value = last_value if t == len(rewards) - 1 else values[t + 1]  # noqa: F841
        # KEY LINE 1: delta = the one-step TD error delta_t (see the docstring).
        # KEY LINE 2: next_adv = A_t, built from delta and next_adv (currently A_{t+1}).
        raise NotImplementedError
        advantages[t] = next_adv
    return advantages, advantages + values


def normalize(x: Array, eps: float = 1e-8) -> Array:
    """Zero mean, unit std. Used on advantages per minibatch in PPO."""
    return (x - x.mean()) / (x.std() + eps)  # eps avoids dividing by 0 when all x are equal
