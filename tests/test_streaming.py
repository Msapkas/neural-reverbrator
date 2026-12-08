"""Block-by-block output must equal whole-signal output."""

import unittest

import numpy as np
from scipy.signal import lfilter

from neuralverb.processors import Echo
from neuralverb.stream import run_blocks


def echo_reference(x, delay, feedback, mix):
    """The same echo computed over the whole signal in one filter call."""
    b = np.zeros(delay + 1)
    b[delay] = 1
    a = np.zeros(delay + 1)
    a[0] = 1
    a[delay] = -feedback
    return x + mix * lfilter(b, a, x)


class StreamingTest(unittest.TestCase):
    def test_echo_matches_reference_for_any_block_size(self):
        x = np.random.default_rng(0).uniform(-0.5, 0.5, 5000).astype(np.float32)
        # Delays shorter and longer than the blocks.
        for delay in (1, 50, 700):
            expected = echo_reference(x, delay, 0.4, 0.5)
            for block in (1, 64, 128, 1000, 5000):
                with self.subTest(delay=delay, block=block):
                    out, _ = run_blocks(Echo(delay, 0.4, 0.5), x, block)
                    np.testing.assert_allclose(out, expected, atol=1e-5)

    def test_reset_clears_state(self):
        x = np.ones(300, dtype=np.float32) * 0.1
        echo = Echo(100)
        first, _ = run_blocks(echo, x)
        echo.reset()
        second, _ = run_blocks(echo, x)
        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
