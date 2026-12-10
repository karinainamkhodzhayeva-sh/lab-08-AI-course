from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import (
    InventoryEnv,
    ShopParams,
    compare_strategies,
    greedy_policy,
    legal_mask,
    run_value_iteration,
    score_policy,
)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95
CHECKPOINT_FORMAT = "shoplearn-ckpt"
CHECKPOINT_VERSION = 1


class CLIError(Exception):
    """Expected user or checkpoint error reported cleanly to stderr."""


def _parse_int_strict(raw: str, name: str) -> int:
    text = raw.strip()
    if not text:
        raise CLIError(f"{name} must be an integer")
    try:
        val = int(text)
    except ValueError as exc:
        raise CLIError(f"{name} must be an integer, got {raw!r}") from exc
    if str(val) != text.lstrip("+"):
        raise CLIError(f"{name} must be an integer, got {raw!r}")
    return val


def _parse_float_strict(raw: str, name: str) -> float:
    text = raw.strip()
    try:
        val = float(text)
    except ValueError as exc:
        raise CLIError(f"{name} must be a number, got {raw!r}") from exc
    if math.isnan(val):
        raise CLIError(f"{name} must not be NaN")
    return val


def _validate_train_args(
    fee: int,
    days: int,
    seed: int,
    alpha: float,
    half_life: float,
    epsilon: float,
) -> None:
    if fee < 0:
        raise CLIError("--fee must be >= 0")
    if days < 1:
        raise CLIError("--days must be >= 1")
    if seed < 0:
        raise CLIError("--seed must be >= 0")
    if not (0.0 < alpha <= 1.0):
        raise CLIError("--alpha must be in (0, 1]")
    if not (half_life > 0.0):
        raise CLIError("--half-life must be > 0")
    if not (0.0 <= epsilon <= 1.0):
        raise CLIError("--epsilon must be in [0, 1]")


def _to_jsonable_rng_state(state: Any) -> Any:
    if isinstance(state, dict):
        return {k: _to_jsonable_rng_state(v) for k, v in state.items()}
    if isinstance(state, np.ndarray):
        return state.tolist()
    if isinstance(state, (np.integer,)):
        return int(state)
    if isinstance(state, (np.floating,)):
        return float(state)
    return state


def _save_checkpoint(out_path: Path, payload: dict[str, Any]) -> None:
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(payload, indent=2, allow_nan=True)
        out_path.write_text(raw, encoding="utf-8")
    except OSError as exc:
        raise CLIError(f"cannot write checkpoint {out_path}: {exc}") from exc


def _load_checkpoint(ckpt_path: Path) -> dict[str, Any]:
    if not ckpt_path.exists() or not ckpt_path.is_file():
        raise CLIError(f"checkpoint not found: {ckpt_path}")
    try:
        text = ckpt_path.read_text(encoding="utf-8")
        data = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CLIError(f"checkpoint is unreadable or damaged: {ckpt_path}") from exc

    if not isinstance(data, dict):
        raise CLIError("checkpoint root must be a JSON object")
    if data.get("format") != CHECKPOINT_FORMAT:
        raise CLIError("unsupported checkpoint format")
    if data.get("version") != CHECKPOINT_VERSION:
        raise CLIError(f"unsupported checkpoint version: {data.get('version')}")

    required = ["fee", "seed", "days_trained", "alpha", "half_life", "epsilon", "q", "visits", "agent_rng", "env"]
    for key in required:
        if key not in data:
            raise CLIError(f"checkpoint missing field: {key}")

    try:
        fee = int(data["fee"])
        seed = int(data["seed"])
        days_trained = int(data["days_trained"])
        alpha = float(data["alpha"])
        half_life = float(data["half_life"])
        epsilon = float(data["epsilon"])
        q = np.asarray(data["q"], dtype=np.float64)
        visits = np.asarray(data["visits"], dtype=np.float64)
        agent_rng_state = data["agent_rng"]
        env_state = data["env"]
    except (TypeError, ValueError) as exc:
        raise CLIError("checkpoint fields have invalid types") from exc

    params = ShopParams(order_fixed_cost=fee)
    expected_shape = (params.n_states, params.n_actions)
    if q.shape != expected_shape or visits.shape != expected_shape:
        raise CLIError("checkpoint Q or visits table has wrong shape")
    if days_trained < 0 or not isinstance(env_state, dict) or agent_rng_state is None:
        raise CLIError("checkpoint state is incomplete")

    try:
        rng = np.random.default_rng(0)
        rng.bit_generator.state = agent_rng_state
        env = InventoryEnv(params)
        env.set_state(env_state)
    except Exception as exc:
        raise CLIError(f"checkpoint RNG or environment state is invalid: {exc}") from exc

    return {
        "fee": fee,
        "seed": seed,
        "days_trained": days_trained,
        "alpha": alpha,
        "half_life": half_life,
        "epsilon": epsilon,
        "q": q,
        "visits": visits,
        "agent_rng": rng,
        "env": env,
    }


def _cmd_train(args: argparse.Namespace) -> None:
    fee = _parse_int_strict(args.fee, "--fee")
    days = _parse_int_strict(args.days, "--days")
    seed = _parse_int_strict(args.seed, "--seed")
    alpha = _parse_float_strict(args.alpha, "--alpha") if args.alpha is not None else None
    half_life = _parse_float_strict(args.half_life, "--half-life") if args.half_life is not None else None
    epsilon = _parse_float_strict(args.epsilon, "--epsilon") if args.epsilon is not None else None

    out_path = Path(args.out)

    if args.resume is not None:
        ckpt = _load_checkpoint(Path(args.resume))
        if fee != ckpt["fee"]:
            raise CLIError(f"--fee ({fee}) does not match checkpoint ({ckpt['fee']})")
        if seed != ckpt["seed"]:
            raise CLIError(f"--seed ({seed}) does not match checkpoint ({ckpt['seed']})")

        eff_alpha = ckpt["alpha"] if alpha is None else alpha
        eff_half_life = ckpt["half_life"] if half_life is None else half_life
        eff_epsilon = ckpt["epsilon"] if epsilon is None else epsilon

        if alpha is not None and not math.isclose(alpha, ckpt["alpha"], rel_tol=0.0, abs_tol=1e-15):
            raise CLIError("--alpha does not match checkpoint")
        if half_life is not None:
            if math.isinf(half_life) and math.isinf(ckpt["half_life"]):
                pass
            elif not math.isclose(half_life, ckpt["half_life"], rel_tol=0.0, abs_tol=1e-15):
                raise CLIError("--half-life does not match checkpoint")
        if epsilon is not None and not math.isclose(epsilon, ckpt["epsilon"], rel_tol=0.0, abs_tol=1e-15):
            raise CLIError("--epsilon does not match checkpoint")

        _validate_train_args(fee, days, seed, eff_alpha, eff_half_life, eff_epsilon)
        params = ShopParams(order_fixed_cost=fee)
        mask = legal_mask(params)
        q = ckpt["q"].copy()
        visits = ckpt["visits"].copy()
        agent_rng = ckpt["agent_rng"]
        env = ckpt["env"]
        env_state = env.get_state()
        if env_state["stock"] is None or env_state["rng"] is None:
            state, _ = env.reset(seed=np.random.SeedSequence(seed).spawn(2)[0])
        else:
            state = int(env_state["stock"])
        days_trained = ckpt["days_trained"]
    else:
        eff_alpha = 0.5 if alpha is None else alpha
        eff_half_life = 50.0 if half_life is None else half_life
        eff_epsilon = 0.2 if epsilon is None else epsilon
        _validate_train_args(fee, days, seed, eff_alpha, eff_half_life, eff_epsilon)

        params = ShopParams(order_fixed_cost=fee)
        mask = legal_mask(params)
        q = np.zeros(mask.shape, dtype=np.float64)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape, dtype=np.float64)

        env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        env = InventoryEnv(params)
        state, _ = env.reset(seed=env_seed)
        days_trained = 0

    for _ in range(days):
        action = int(epsilon_greedy(q, state, eff_epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step_size = eff_alpha / (1.0 + visits[state, action] / eff_half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step_size, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

    q[~mask] = -np.inf
    payload = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "fee": fee,
        "seed": seed,
        "days_trained": days_trained + days,
        "alpha": eff_alpha,
        "half_life": eff_half_life,
        "epsilon": eff_epsilon,
        "q": q.tolist(),
        "visits": visits.tolist(),
        "agent_rng": _to_jsonable_rng_state(agent_rng.bit_generator.state),
        "env": _to_jsonable_rng_state(env.get_state()),
    }
    _save_checkpoint(out_path, payload)


def _cmd_evaluate(args: argparse.Namespace) -> None:
    ckpt = _load_checkpoint(Path(args.file))
    params = ShopParams(order_fixed_cost=ckpt["fee"])
    mask = legal_mask(params)
    q = ckpt["q"].copy()
    q[~mask] = -np.inf

    pol = greedy_policy(q, mask, "Q-learning")
    score = score_policy(params, pol, GAMMA)
    vi_res = run_value_iteration(params, GAMMA, bellman_backup)
    optimum = vi_res.score
    regret = optimum - score
    policy_orders = [int(x) for x in pol.probs.argmax(axis=1)]
    q_sha256 = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()

    output = {
        "days_trained": ckpt["days_trained"],
        "fee": ckpt["fee"],
        "seed": ckpt["seed"],
        "score": score,
        "optimum": optimum,
        "regret": regret,
        "policy": policy_orders,
        "q_sha256": q_sha256,
    }
    print(json.dumps(output))


def _cmd_compare(args: argparse.Namespace) -> None:
    fee = _parse_int_strict(args.fee, "--fee")
    days = _parse_int_strict(args.days, "--days")
    n_seeds = _parse_int_strict(args.n_seeds, "--n-seeds")

    if fee < 0:
        raise CLIError("--fee must be >= 0")
    if days < 1:
        raise CLIError("--days must be >= 1")
    if n_seeds < 2:
        raise CLIError("--n-seeds must be >= 2")

    params = ShopParams(order_fixed_cost=fee)
    cmp = compare_strategies(
        params,
        GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=days,
        seeds=tuple(range(n_seeds)),
    )
    output = {
        "fee": fee,
        "days": days,
        "n_seeds": n_seeds,
        "optimum": cmp.optimum,
        "routes": cmp.rows(),
    }
    print(json.dumps(output))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shoplearn")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--fee", required=True)
    p_train.add_argument("--days", required=True)
    p_train.add_argument("--seed", required=True)
    p_train.add_argument("--out", required=True)
    p_train.add_argument("--resume", default=None)
    p_train.add_argument("--alpha", default=None)
    p_train.add_argument("--half-life", default=None)
    p_train.add_argument("--epsilon", default=None)
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("file")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--fee", required=True)
    p_cmp.add_argument("--days", required=True)
    p_cmp.add_argument("--n-seeds", required=True)
    p_cmp.set_defaults(func=_cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        args.func(args)
        return 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        return 1 if code == 0 else code
    except CLIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
