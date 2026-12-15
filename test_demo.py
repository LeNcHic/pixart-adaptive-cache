"""Check prompt editing without loading any model weights."""
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image

from demo import Live, parse_request, setup_data


class DemoTests(unittest.TestCase):
    def test_selected_scene_and_custom_prompt(self):
        self.assertEqual(parse_request({"index": 0}, 4), (0, None))
        request = {"index": 2, "prompt": "  A red train.  "}
        self.assertEqual(parse_request(request, 4), (2, "A red train."))

    def test_invalid_scene_or_prompt(self):
        for index in (-1, 4, True, "1"):
            with self.subTest(index=index), self.assertRaises(ValueError):
                parse_request({"index": index}, 4)
        for prompt in (" ", "x" * 241, None, 10):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                parse_request({"index": 1, "prompt": prompt}, 4)

    @patch("inputs.text_encoder")
    @patch("benchmark.timed")
    @patch("benchmark.batch")
    def test_same_noise_and_prompt_for_all_methods(self, batch, timed, encoder):
        runner = Live.__new__(Live)
        runner.device = "cpu"
        runner.pipe = Mock()
        runner.scorer = Mock()
        runner.scorer.compare.return_value = {"lpips": 0, "clip_score": 30}
        row = {"caption_id": "222189", "prompt": "original"}
        noise = torch.ones(1)
        batch.return_value = {"latents": noise}
        embedding, mask = torch.ones(2), torch.ones(3)
        encoder.return_value.return_value = embedding, mask
        timed.side_effect = lambda *_: (Image.new("RGB", (2, 2)), {"changes": "0 0.2"})
        methods, _ = setup_data()
        out = runner.run(row, methods, "new prompt")
        self.assertEqual(list(out), ["baseline", "fixed", "single", "dual"])
        batch.assert_called_once_with(row, "cpu")
        encoder.return_value.assert_called_once_with("new prompt")
        self.assertEqual(timed.call_count, 4)
        self.assertEqual(runner.scorer.compare.call_count, 4)
        for call in timed.call_args_list:
            inputs = call.args[1]
            self.assertIs(inputs["latents"], noise)
            self.assertIs(inputs["prompt_embeds"], embedding)
            self.assertIs(inputs["prompt_attention_mask"], mask)
        for call in runner.scorer.compare.call_args_list:
            self.assertEqual(call.args[-1], "new prompt")
