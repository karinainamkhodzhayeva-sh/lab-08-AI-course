# Design notes

## 1. What the program remembers, and what it recomputes

A table with one row per piece of information the program needs to continue or to answer `evaluate`:

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| `q` table (11x11) | Saved in the checkpoint | Learned action values needed to continue training and pick the greedy policy |
| `visits` table (11x11) | Saved in the checkpoint | Needed so decaying step size `alpha / (1 + n / half_life)` continues at visit count `n` |
| `agent_rng` state | Saved in the checkpoint | Preserves exact epsilon-greedy random draws across sessions |
| `env` state (`stock`, `day`, demand RNG) | Saved in the checkpoint | Preserves current stock, 100-day episode progress, and demand stream without replay |
| `fee`, `seed`, `alpha`, `half_life`, `epsilon`, `days_trained` | Saved in the checkpoint | Validates `--resume` settings and reports `days_trained` in `evaluate` |
| `ShopParams`, `legal_mask`, optimal policy (`value iteration`), `score`, `regret` | Recomputed | Derived deterministically from `fee` and `q` during `train`, `evaluate`, or `compare` |

Saving only `fee`, `seed`, and total days to replay from scratch would cost extra CPU time and environment steps on every resume, and would break if `--resume` is used to continue with a different number of days or if an external checkpoint is inspected without re-running earlier days.

## 2. Tools and storage


- Checkpoint format: JSON (`shoplearn-ckpt` v1). Alternative considered: binary NumPy `.npz`. JSON was chosen because `InventoryEnv.get_state()` is designed for JSON round-trips and fields like metadata, `q`, `visits`, and RNG states are easy to inspect and validate.
- Command line library: Python standard library `argparse`. Alternative considered: `click`. `argparse` requires no extra dependency and handles subcommands (`train`, `evaluate`, `compare`) cleanly.
- Test tool: Python standard library `unittest`. Alternative considered: `pytest`. `unittest` runs out of the box with `python -m unittest` without extra test-runner installation.
- Dependency pinning: `requirements.txt` with `numpy==2.5.5`. Alternative considered: `uv.lock`. `requirements.txt` matches standard `pip install -r requirements.txt` on Python 3.12.
- CI: GitHub Actions (`.github/workflows/tests.yml` running on `ubuntu-latest` with Python `3.12`). Alternative considered: local-only testing. GitHub Actions runs tests automatically on every push and pull request.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Damaged or missing checkpoint | Prints a short error to `stderr`, exits non-zero, shows no traceback, and does not write `--out` | `test_errors_exit_nonzero_no_traceback_no_out` |
| Mismatched `--fee` on `--resume` | Prints a short error to `stderr`, exits non-zero, shows no traceback, and does not write `--out` | `test_errors_exit_nonzero_no_traceback_no_out` |
| Invalid CLI argument (`--fee -5`) | Prints a short error to `stderr`, exits non-zero, and shows no traceback | `test_errors_exit_nonzero_no_traceback_no_out` |

One failure the program does **not** handle: interrupted write (`OSError`/power loss) while overwriting an existing `--out` file directly in place. Handling it would take writing to a temporary file in the target directory first and atomically replacing `--out` with `os.replace`.

## 4. AI-use declaration

I used Claude Code to understand the assignment requirements and plan the project structure. 