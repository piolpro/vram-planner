import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


def run_cli(cmd, *args):
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    return subprocess.run([sys.executable, "-m", "vram_planner.cli", cmd, "--params", "8",
                           "--gpu-memory", "16", *args], capture_output=True, text=True, env=env)


class PlannerCliTests(unittest.TestCase):
    def test_batch_and_overhead_change_both_commands(self):
        normal = json.loads(run_cli("estimate").stdout)
        options = ["--batch", "3", "--runtime-overhead", "2"]
        batch = json.loads(run_cli("estimate", *options).stdout)
        self.assertEqual(normal["weights_gib"], batch["weights_gib"])
        self.assertEqual(3 * normal["kv_cache_gib"], batch["kv_cache_gib"])
        self.assertEqual(batch["runtime_overhead_gib"], 2)
        table = run_cli("compare", *options)
        self.assertEqual(table.returncode, 0)
        row = next(line for line in table.stdout.splitlines() if line.startswith("| q4_k_m |"))
        self.assertEqual(row.split("|")[5].strip(), "{:.2f}".format(batch["total_gib"]))

    def test_invalid_budget_values_are_usage_errors(self):
        for option, value in [("--batch", "0"), ("--runtime-overhead", "-1"), ("--runtime-overhead", "nan"),
                              ("--bits", "inf"), ("--context", "-1")]:
            with self.subTest(option=option, value=value):
                result = run_cli("estimate", option, value)
                self.assertEqual(result.returncode, 2)
                self.assertIn(option, result.stderr)
