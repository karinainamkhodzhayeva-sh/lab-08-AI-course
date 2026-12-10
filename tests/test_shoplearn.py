from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab08_core import ShopParams, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update


def _run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *args],
        cwd=cwd,
        text=True,
        capture_output=True,
    )


class TestShopLearn(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = Path(__file__).resolve().parent.parent
        self.tmp_ctx = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_ctx.name)

    def tearDown(self) -> None:
        self.tmp_ctx.cleanup()

    def test_matches_run_q_learning_and_resume_bit_exact(self) -> None:
        fee = 200
        seed = 42
        total_days = 120
        a_days = 45
        b_days = total_days - a_days

        res_ref = run_q_learning(
            ShopParams(order_fixed_cost=fee),
            gamma=0.95,
            n_steps=total_days,
            seed=seed,
            choose_action=epsilon_greedy,
            update=q_update,
            alpha=0.5,
            alpha_half_life=50.0,
            epsilon=0.2,
        )
        self.assertIsNotNone(res_ref.policy)

        ckpt_one = self.tmp_path / "one.json"
        ckpt_a = self.tmp_path / "a.json"
        ckpt_ab = self.tmp_path / "ab.json"

        r1 = _run_cli(
            "train", "--fee", str(fee), "--days", str(total_days), "--seed", str(seed), "--out", str(ckpt_one),
            cwd=self.repo_root,
        )
        self.assertEqual(r1.returncode, 0, r1.stderr)

        r2 = _run_cli(
            "train", "--fee", str(fee), "--days", str(a_days), "--seed", str(seed), "--out", str(ckpt_a),
            cwd=self.repo_root,
        )
        self.assertEqual(r2.returncode, 0, r2.stderr)

        r3 = _run_cli(
            "train",
            "--fee",
            str(fee),
            "--days",
            str(b_days),
            "--seed",
            str(seed),
            "--out",
            str(ckpt_ab),
            "--resume",
            str(ckpt_a),
            cwd=self.repo_root,
        )
        self.assertEqual(r3.returncode, 0, r3.stderr)

        ev_one = _run_cli("evaluate", str(ckpt_one), cwd=self.repo_root)
        ev_ab = _run_cli("evaluate", str(ckpt_ab), cwd=self.repo_root)
        self.assertEqual(ev_one.returncode, 0, ev_one.stderr)
        self.assertEqual(ev_ab.returncode, 0, ev_ab.stderr)

        d1 = json.loads(ev_one.stdout)
        d2 = json.loads(ev_ab.stdout)
        self.assertEqual(d1["days_trained"], total_days)
        self.assertEqual(d2["days_trained"], total_days)
        self.assertEqual(d1["q_sha256"], d2["q_sha256"])
        self.assertEqual(d1["policy"], d2["policy"])

        data_one = json.loads(ckpt_one.read_text(encoding="utf-8"))
        data_ab = json.loads(ckpt_ab.read_text(encoding="utf-8"))
        self.assertTrue(
            np.array_equal(np.asarray(data_one["q"], dtype=np.float64), np.asarray(data_ab["q"], dtype=np.float64))
        )

    def test_errors_exit_nonzero_no_traceback_no_out(self) -> None:
        bad_ckpt = self.tmp_path / "bad.json"
        bad_ckpt.write_text("{not valid json", encoding="utf-8")
        blocked_out = self.tmp_path / "should_not_exist.json"
        r_bad = _run_cli(
            "train", "--fee", "100", "--days", "10", "--seed", "1", "--out", str(blocked_out), "--resume", str(bad_ckpt),
            cwd=self.repo_root,
        )
        self.assertNotEqual(r_bad.returncode, 0)
        self.assertNotIn("Traceback", r_bad.stderr)
        self.assertFalse(blocked_out.exists())

        good_ckpt = self.tmp_path / "good.json"
        ok = _run_cli(
            "train", "--fee", "100", "--days", "10", "--seed", "1", "--out", str(good_ckpt),
            cwd=self.repo_root,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)

        mismatch_out = self.tmp_path / "mismatch_out.json"
        r_mis = _run_cli(
            "train", "--fee", "200", "--days", "10", "--seed", "1", "--out", str(mismatch_out), "--resume", str(good_ckpt),
            cwd=self.repo_root,
        )
        self.assertNotEqual(r_mis.returncode, 0)
        self.assertNotIn("Traceback", r_mis.stderr)
        self.assertFalse(mismatch_out.exists())

        r_inv = _run_cli(
            "train", "--fee", "-5", "--days", "10", "--seed", "1", "--out", str(self.tmp_path / "x.json"),
            cwd=self.repo_root,
        )
        self.assertNotEqual(r_inv.returncode, 0)
        self.assertNotIn("Traceback", r_inv.stderr)

    def test_compare_outputs_valid_json(self) -> None:
        r = _run_cli("compare", "--fee", "100", "--days", "30", "--n-seeds", "2", cwd=self.repo_root)
        self.assertEqual(r.returncode, 0, r.stderr)
        obj = json.loads(r.stdout)
        self.assertEqual(obj["fee"], 100)
        self.assertEqual(obj["days"], 30)
        self.assertEqual(obj["n_seeds"], 2)
        self.assertEqual(len(obj["routes"]), 3)


if __name__ == "__main__":
    unittest.main()
