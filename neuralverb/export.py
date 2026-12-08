"""Write model weights in the format read by engine/nv_engine.hpp.

    python -m neuralverb.export checkpoints/vae.pt checkpoints/vae.nvw
"""

import argparse
import struct
from pathlib import Path

import numpy as np

from .model import STRIDES, load_model


def export_bytes(model):
    channels, latent = model.config["channels"], model.config["latent"]
    parts = [b"NVAE", struct.pack("<3I", 1, latent, len(STRIDES)),
             struct.pack(f"<{len(STRIDES)}I", *STRIDES),
             struct.pack(f"<{len(channels)}I", *channels)]
    # state_dict order is the order the engine reads; it checks every name.
    for name, tensor in model.state_dict().items():
        values = tensor.detach().cpu().numpy().astype(np.float32)
        parts += [struct.pack("<I", len(name)), name.encode(),
                  struct.pack(f"<{values.ndim + 1}I", values.ndim, *values.shape),
                  values.tobytes()]
    return b"".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    args = parser.parse_args()
    Path(args.out).write_bytes(export_bytes(load_model(args.checkpoint)))
    print(f"wrote {args.out}")
