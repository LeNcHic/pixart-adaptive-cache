import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import nn

from cache import CachedSpan, Policy, installed
from evaluation import select
from experiment import separate_release, single_grid, split_grid


class Increment(nn.Module):
    """Fake residual depends on input. Track actual calls independently of the mask."""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.Identity()
        self.scale_shift_table = nn.Parameter(torch.zeros(6, 2))
        self.calls = 0

    def forward(self, x, **kwargs):
        self.calls += 1
        return x * 2


def step(cache, first, second=None):
    v = torch.full((2, 1, 2), float(first))
    if second is not None:
        v[1] = second
    return cache(v, timestep=torch.zeros(2, 12))


class CacheTests(unittest.TestCase):
    def test_fresh_clone_preserves_release_and_resumes_local_run(self):
        with TemporaryDirectory() as root:
            run = Path(root) / "runs" / "stage2"
            results = Path(root) / "results" / "stage2"
            results.mkdir(parents=True)
            (results / "test.json").write_text("{}")
            separate_release(results, run)
            copies = list(run.parent.glob("published-*/stage2/test.json"))
            self.assertEqual(len(copies), 1)
            self.assertEqual(copies[0].read_text(), "{}")
            self.assertFalse(results.exists())
            run.mkdir()
            results.mkdir()
            (results / "test.json").write_text("local")
            separate_release(results, run)
            self.assertEqual((results / "test.json").read_text(), "local")

    def test_fixed_calls(self):
        for k, skips in ((1, 0), (2, 9), (3, 12), (4, 14)):
            block = Increment()
            cache = CachedSpan([block], Policy(8, 20, k), 20)
            for i in range(20):
                step(cache, i)
            self.assertEqual(block.calls, 20 - skips)
            self.assertTrue(cache.history[0][0] and cache.history[-1][0])
            with self.assertRaises(RuntimeError):
                step(cache, 21)

    def test_residual_not_stale_output(self):
        cache = CachedSpan([Increment()], Policy(4, 24, 2), 4)
        step(cache, 2, 3)
        actual = step(cache, 5, 7)
        torch.testing.assert_close(actual[:, 0, 0], torch.tensor([7.0, 10.0]))

    def test_uses_second_branch_and_rolling_previous(self):
        block = Increment()
        cache = CachedSpan([block], Policy(8, 20, 0, 0.22, 0.22), 6)
        for n in (1, 1.1, 1.21, 1.331):
            step(cache, 1, n)
        self.assertEqual([r[0] for r in cache.history], [True, False, False, True])
        self.assertAlmostEqual(cache.history[2][2], 0.2, places=5)
        self.assertEqual(block.calls, 2)
        self.assertEqual(cache.accumulated, 0.0)

    def test_change_of_phase(self):
        cache = CachedSpan([Increment()], Policy(8, 20, 0, 0.5, 0.1), 6)
        for n in (1, 1, 1.2, 1.2, 1.2, 1.2):
            step(cache, n)
        self.assertEqual([r[0] for r in cache.history], [True, False, False, True, False, True])

    def test_forced_refresh_and_isolation(self):
        blocks = nn.ModuleList(Increment() for _ in range(28))
        model = SimpleNamespace(transformer_blocks=blocks)
        for _ in range(2):
            with installed(model, Policy(4, 24, 0, 2.0, 2.0), 7) as group:
                self.assertEqual(len(model.transformer_blocks), 9)
                self.assertIsNone(group.residual)
                for i in range(7):
                    step(group, 1)
                self.assertEqual([i + 1 for i, h in enumerate(group.history) if h[0]], [1, 5, 7])
            self.assertIs(model.transformer_blocks, blocks)
        with self.assertRaises(ArithmeticError), installed(model, Policy(8, 20, 3), 1):
            raise ArithmeticError()
        self.assertIs(model.transformer_blocks, blocks)

    def test_reject_invalid(self):
        for args in [(1, 1, 1), (8, 20, 5), (4, 24, 0, 0, 0.3), (8, 20, 0, 0.4, float("nan"))]:
            with self.assertRaises(ValueError):
                Policy(*args)

    def test_choose_by_tune_only(self):
        grid = single_grid({4: 0.1, 8: 0.2})
        scores = {
            key: {"quality_ok": key.endswith("q2"), "seconds": 1.0, "lpips": 0.1, "clip": 30.0}
            for key in grid
        }
        dual = split_grid(grid, scores)
        self.assertAlmostEqual(dual["d8_early"].early, 0.2)
        self.assertAlmostEqual(dual["d4_late"].early, 0.2)
        for s in scores.values():
            s["quality_ok"] = False
        scores["a8_q1"]["lpips"] = 0.05
        self.assertEqual(select(scores), "a8_q1")


if __name__ == "__main__":
    unittest.main()
