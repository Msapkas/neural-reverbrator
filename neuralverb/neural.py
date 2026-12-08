"""Block processor around the autoencoder, for live and file use (CPU)."""

import numpy as np
import torch

from .model import HOP, VAE, load_model


class NeuralProcessor:
    def __init__(self, checkpoint=None, model=None):
        # One thread: thread hand-off costs more than it saves on tiny layers.
        torch.set_num_threads(1)
        if model is None:
            model = load_model(checkpoint) if checkpoint else VAE().eval()
        self.model = model
        # Live controls, one per latent. A GUI may write these at any time.
        latent = model.config["latent"]
        self.latent_scale = np.ones(latent, dtype=np.float32)
        self.latent_offset = np.zeros(latent, dtype=np.float32)
        self.reset()

    def reset(self):
        self.model.set_streaming(True)

    @torch.inference_mode()
    def process(self, block):
        if len(block) % HOP:
            raise ValueError(f"block length must be a multiple of {HOP}")
        x = torch.from_numpy(np.ascontiguousarray(block, dtype=np.float32))
        scale = torch.from_numpy(self.latent_scale)[None, :, None]
        offset = torch.from_numpy(self.latent_offset)[None, :, None]
        y = self.model.reconstruct(x[None, None], scale, offset)
        return y[0, 0].numpy()
