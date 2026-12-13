import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vram_planner.core import compare_quants, comparison_table, estimate, kv_cache_gib, weight_gib

class VramTests(unittest.TestCase):
    def test_weight_memory(self):
        self.assertAlmostEqual(weight_gib(8, 16, overhead=1.0), 14.901, places=2)

    def test_kv_cache_positive(self):
        self.assertGreater(kv_cache_gib(32, 8, 128, 32768), 0)

    def test_fit_and_table(self):
        row = estimate(8, 4.8, 8192, 16)
        self.assertIn("fits", row)
        table = comparison_table(compare_quants(8, 8192, 16))
        self.assertIn("q4_k_m", table)
        self.assertIn("Fits", table)

if __name__ == "__main__":
    unittest.main()
