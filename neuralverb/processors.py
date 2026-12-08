"""Block processors. A neural model plugs in by implementing the same interface.

A processor takes a mono float32 block and returns a block of the same length,
keeping whatever state it needs for the next call.
"""

import numpy as np


class Passthrough:
    def reset(self):
        pass

    def process(self, block):
        return block.copy()


class Echo:
    """Feedback delay. Stands in for a network because it has memory."""

    def __init__(self, delay_samples=12000, feedback=0.4, mix=0.5):
        if delay_samples < 1:
            raise ValueError("delay_samples must be at least 1")
        self.feedback = feedback
        self.mix = mix
        self._line = np.zeros(delay_samples, dtype=np.float32)
        self._pos = 0

    def reset(self):
        self._line[:] = 0
        self._pos = 0

    def process(self, block):
        out = np.empty_like(block)
        size = len(self._line)
        done = 0
        while done < len(block):
            # Largest run that does not wrap around the delay line.
            n = min(len(block) - done, size - self._pos)
            dry = block[done:done + n]
            line = self._line[self._pos:self._pos + n]
            out[done:done + n] = dry + self.mix * line
            line[:] = dry + self.feedback * line
            self._pos = (self._pos + n) % size
            done += n
        return out


PROCESSORS = {"passthrough": Passthrough, "echo": Echo}
