from __future__ import annotations

import numpy as np


def bellman_backup(
    p_next: np.ndarray,
    reward: np.ndarray,
    mask: np.ndarray,
    v: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Compute Q(s, a) = R[s, a] + gamma * sum_{s'} P[a, s, s'] * V[s'] for legal actions."""
    q = reward + gamma * np.einsum("ast,t->sa", p_next, v)
    return np.where(mask, q, -np.inf)


def epsilon_greedy(
    q: np.ndarray,
    state: int,
    epsilon: float,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Choose a legal order for `state` using epsilon-greedy exploration."""
    legal_actions = np.flatnonzero(mask[state])
    if legal_actions.size == 0:
        raise ValueError(f"no legal actions for state {state}")
    if rng.random() < epsilon:
        return int(rng.choice(legal_actions))
    masked_q = np.where(mask[state], q[state], -np.inf)
    return int(np.argmax(masked_q))


def q_update(
    q: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
    mask: np.ndarray,
) -> None:
    """Update q[state, action] in place using tabular Q-learning."""
    next_legal = np.flatnonzero(mask[next_state])
    best_next = float(np.max(q[next_state, next_legal])) if next_legal.size > 0 else 0.0
    target = float(reward) + gamma * best_next
    q[state, action] = float(q[state, action]) + alpha * (target - float(q[state, action]))
