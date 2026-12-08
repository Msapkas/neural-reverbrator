"""VCTK preparation and random training crops.

`python -m neuralverb.data` decodes the downloaded zip once into two raw int16
files (train and validation, split by speaker), which training memory-maps.
"""

import argparse
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import SAMPLE_RATE

DATA_DIR = Path("data/vctk")
# One microphone only: mic2 records the same utterances.
NAME = re.compile(r"(?:^|/)(p\d+|s5)_\d+_mic1\.flac$")


def prepare(zip_path, out_dir, val_speakers=8):
    out_dir = Path(out_dir)
    with zipfile.ZipFile(zip_path) as archive:
        files = {}
        for name in archive.namelist():
            match = NAME.search(name)
            if match:
                files.setdefault(match.group(1), []).append(name)
        if not files:
            raise SystemExit("no mic1 flac files found in the zip")

        speakers = sorted(files)
        held_out = set(np.random.default_rng(0).choice(
            speakers, val_speakers, replace=False).tolist())
        print(f"{len(speakers)} speakers, validation: {sorted(held_out)}")

        outputs = {k: open(out_dir / f"{k}.i16.part", "wb") for k in ("train", "val")}
        seconds = {k: 0.0 for k in outputs}
        for i, speaker in enumerate(speakers, 1):
            split = "val" if speaker in held_out else "train"
            for name in sorted(files[speaker]):
                audio, rate = sf.read(io.BytesIO(archive.read(name)), dtype="int16")
                if rate != SAMPLE_RATE or audio.ndim != 1:
                    raise SystemExit(f"{name}: expected mono {SAMPLE_RATE} Hz")
                outputs[split].write(audio.tobytes())
                seconds[split] += len(audio) / rate
            print(f"{i}/{len(speakers)} {speaker} ({split})", flush=True)

    for split, handle in outputs.items():
        handle.close()
        # Rename only when complete, so a stopped run is not mistaken for data.
        (out_dir / f"{split}.i16.part").replace(out_dir / f"{split}.i16")
        print(f"{split}: {seconds[split] / 3600:.1f} hours")


class Crops:
    """Random fixed-length crops at random playback levels."""

    def __init__(self, path, length, seed=0):
        self.audio = np.memmap(path, dtype=np.int16, mode="r")
        self.length = length
        self.rng = np.random.default_rng(seed)

    def _one(self):
        while True:
            start = self.rng.integers(0, len(self.audio) - self.length)
            crop = self.audio[start:start + self.length].astype(np.float32) / 32768
            rms = np.sqrt(np.mean(crop ** 2))
            if rms > 10 ** (-50 / 20):  # skip near-silence
                break
        # Mic levels vary a lot, so train over a wide range.
        level = 10 ** (self.rng.uniform(-40, -15) / 20)
        return np.clip(crop * (level / rms), -1, 1)

    def batch(self, size):
        return np.stack([self._one() for _ in range(size)])[:, None, :]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", default=DATA_DIR / "VCTK-Corpus-0.92.zip")
    parser.add_argument("--out", default=DATA_DIR)
    args = parser.parse_args()
    prepare(args.zip, args.out)
