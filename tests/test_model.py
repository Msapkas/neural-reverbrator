"""The autoencoder must be causal and give the same output in blocks."""

import unittest

import numpy as np
import torch

from neuralverb.model import HOP, VAE
from neuralverb.neural import NeuralProcessor
from neuralverb.stream import run_blocks


def noise(samples):
    return np.random.default_rng(0).uniform(-0.5, 0.5, samples).astype(np.float32)


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = VAE().eval()

    def whole(self, x):
        self.model.set_streaming(False)
        with torch.inference_mode():
            return self.model.reconstruct(torch.from_numpy(x)[None, None])[0, 0].numpy()

    def test_blocks_match_whole_signal(self):
        x = noise(8192)
        expected = self.whole(x)
        for block in (HOP, 128, 256, 1024):
            with self.subTest(block=block):
                processor = NeuralProcessor(model=self.model)
                out, _ = run_blocks(processor, x, block)
                np.testing.assert_allclose(out, expected, atol=1e-5)

    def test_causal_to_the_frame(self):
        x = noise(4096)
        base = self.whole(x)
        for n in (1000, 2048, 2111):
            changed = x.copy()
            changed[n] += 0.4
            diff = np.abs(self.whole(changed) - base)
            start = n // HOP * HOP
            with self.subTest(n=n):
                self.assertEqual(diff[:start].max(), 0)
                # The change must reach its own frame (no extra frame of delay).
                self.assertGreater(diff[start:start + HOP].max(), 0)

    def test_latent_controls_change_the_output(self):
        x = noise(1024)
        processor = NeuralProcessor(model=self.model)
        plain, _ = run_blocks(processor, x)
        processor.reset()
        processor.latent_offset[0] = 3.0
        bent, _ = run_blocks(processor, x)
        self.assertGreater(np.abs(bent - plain).max(), 0)


if __name__ == "__main__":
    unittest.main()
