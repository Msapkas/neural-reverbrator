"""The C++ engine must reproduce PyTorch."""

import unittest

import numpy as np
import torch

from neuralverb.export import export_bytes
from neuralverb.model import VAE
from neuralverb.native import DLL, NativeProcessor
from neuralverb.stream import run_blocks


@unittest.skipUnless(DLL.exists(), "engine not built (engine/build.sh)")
class EngineTest(unittest.TestCase):
    def compare(self, model, samples=48000 * 3):
        rng = np.random.default_rng(0)
        x = rng.uniform(-0.5, 0.5, samples // 1024 * 1024).astype(np.float32)
        latent = model.config["latent"]
        scale = rng.uniform(0.5, 2.0, latent).astype(np.float32)
        offset = rng.uniform(-2.0, 2.0, latent).astype(np.float32)
        model.set_streaming(False)
        with torch.inference_mode():
            expected = model.reconstruct(
                torch.from_numpy(x)[None, None],
                torch.from_numpy(scale)[None, :, None],
                torch.from_numpy(offset)[None, :, None])[0, 0].numpy()

        engine = NativeProcessor(export_bytes(model))
        engine.latent_scale[:] = scale
        engine.latent_offset[:] = offset
        for block in (64, 128, 1024):
            with self.subTest(block=block):
                engine.reset()
                out, _ = run_blocks(engine, x, block)
                np.testing.assert_allclose(out, expected, atol=1e-4)

    def test_default_model(self):
        torch.manual_seed(0)
        self.compare(VAE().eval())

    def test_other_sizes_and_large_weights(self):
        torch.manual_seed(1)
        model = VAE(channels=(8, 12, 20, 28), latent=5).eval()
        # Bigger weights push the tanh and sigmoid units across their range.
        with torch.no_grad():
            for p in model.parameters():
                p *= 1.5
        self.compare(model)

    def test_rejects_bad_data(self):
        good = export_bytes(VAE(channels=(4, 4, 4, 4), latent=2))
        for bad in (b"", b"nonsense", good[:-4], good + b"\0\0\0\0"):
            with self.subTest(length=len(bad)):
                with self.assertRaises(ValueError):
                    NativeProcessor(bad)


if __name__ == "__main__":
    unittest.main()
