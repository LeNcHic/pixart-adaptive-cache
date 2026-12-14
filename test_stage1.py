"""Fast checks without loading or downloading the checkpoints."""
import unittest

import torch
from diffusers.models.attention import BasicTransformerBlock

from prepare import read_data
from inputs import initial_noise
from probe import modulated, relative
from score import aggregate


class StageOneTests(unittest.TestCase):
    def test_splits(self):
        rows = read_data()
        self.assertEqual(sum(r["split"] == "tune" for r in rows), 50)
        self.assertEqual(sum(r["split"] == "test" for r in rows), 200)
        self.assertEqual(len({r["image_id"] for r in rows}), 250)

    def test_noise(self):
        a = initial_noise(42)
        torch.manual_seed(18)
        self.assertTrue(torch.equal(a, initial_noise(42)))
        self.assertFalse(torch.equal(a, initial_noise(43)))
        self.assertEqual(tuple(a.shape), (1, 4, 32, 32))

    def test_cfg(self):
        a = torch.ones(2, 3, 4)
        b = a.clone()
        b[1] *= 1.5
        self.assertAlmostEqual(relative(b, a).item(), 0.5, places=5)
        self.assertEqual(relative(a, a).item(), 0)
        self.assertTrue(torch.isfinite(relative(a, torch.zeros_like(a))))

    def test_adaln(self):
        # Verify the proposed cheap feature against the actual input of self-attention.
        b = BasicTransformerBlock(32, 4, 8, cross_attention_dim=32,
                                  norm_type="ada_norm_single", norm_elementwise_affine=False)
        x, t = torch.randn(2, 16, 32), torch.randn(2, 192)
        observed = []
        hook = b.attn1.register_forward_pre_hook(lambda module, args: observed.append(args[0]))
        b(x, timestep=t, encoder_hidden_states=torch.randn(2, 8, 32))
        hook.remove()
        torch.testing.assert_close(modulated(b, x, t), observed[0])

    def test_summary(self):
        rows = [{"seconds": v, "peak_bytes": v * 2**30, "clip_score": 10 * v} for v in (1, 2, 3)]
        s = aggregate(rows)
        self.assertEqual(s["peak_gib"], 3)
        self.assertEqual(s["median_s"], 2)
        self.assertEqual(s["clip_mean"], 20)
        self.assertAlmostEqual(s["p95_s"], 2.9)


if __name__ == "__main__":
    unittest.main()
