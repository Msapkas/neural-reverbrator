"""Small causal variational autoencoder for 48 kHz mono audio.

One set of layers serves both training (whole signals) and live use (blocks):
each layer left-pads with its saved past, and only keeps that past when
`streaming` is on. Input length must be a multiple of HOP.

Latent frame t summarises samples up to (t + 1) * HOP - 1, the end of its own
frame, so a block's output depends only on that block and earlier ones.
"""

import torch
from torch import nn
from torch.nn import functional as F

HOP = 64
STRIDES = (2, 4, 8)
CHANNELS = (16, 32, 64, 128)
LATENT = 16


class CausalConv(nn.Module):
    # No dilation: PyTorch's CPU path for dilated convolutions is far too slow
    # for live use.
    def __init__(self, in_ch, out_ch, kernel, stride=1):
        super().__init__()
        self.pad = kernel - stride
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, stride)
        self.streaming = False
        self.past = None

    def forward(self, x):
        if self.pad:
            past = self.past
            if past is None:
                past = x.new_zeros(x.shape[0], x.shape[1], self.pad)
            x = torch.cat([past, x], dim=-1)
            if self.streaming:
                self.past = x[..., -self.pad:].detach()
        return self.conv(x)


class CausalGRU(nn.Module):
    """GRU over time with a residual connection, on (batch, channels, time)."""

    def __init__(self, channels):
        super().__init__()
        self.gru = nn.GRU(channels, channels, batch_first=True)
        self.streaming = False
        self.past = None

    def forward(self, x):
        y, hidden = self.gru(x.transpose(1, 2), self.past)
        if self.streaming:
            self.past = hidden.detach()
        return x + y.transpose(1, 2)


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = CausalConv(channels, channels, 5)
        self.mix = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        y = self.conv(F.leaky_relu(x, 0.2))
        return x + self.mix(F.leaky_relu(y, 0.2))


class Upsample(nn.Module):
    """Sub-pixel upsampling: predict `stride` samples per input step."""

    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.stride = stride
        self.conv = CausalConv(in_ch, out_ch * stride, 3)

    def forward(self, x):
        y = self.conv(F.leaky_relu(x, 0.2))
        batch, channels, time = y.shape
        y = y.reshape(batch, channels // self.stride, self.stride, time)
        return y.transpose(2, 3).reshape(batch, -1, time * self.stride)


class Encoder(nn.Module):
    def __init__(self, channels, latent):
        super().__init__()
        self.input = CausalConv(1, channels[0], 7)
        layers = []
        for i, stride in enumerate(STRIDES):
            layers += [
                Residual(channels[i]),
                nn.LeakyReLU(0.2),
                CausalConv(channels[i], channels[i + 1], 2 * stride, stride),
            ]
        self.down = nn.Sequential(*layers)
        self.gru = CausalGRU(channels[-1])
        self.output = nn.Conv1d(channels[-1], 2 * latent, 1)

    def forward(self, x):
        h = self.gru(self.down(self.input(x)))
        mean, logvar = self.output(F.leaky_relu(h, 0.2)).chunk(2, dim=1)
        return mean, logvar.clamp(-12, 6)


class Decoder(nn.Module):
    def __init__(self, channels, latent):
        super().__init__()
        self.input = CausalConv(latent, channels[-1], 3)
        self.gru = CausalGRU(channels[-1])
        layers = []
        for i in reversed(range(len(STRIDES))):
            layers += [
                Upsample(channels[i + 1], channels[i], STRIDES[i]),
                Residual(channels[i]),
            ]
        self.up = nn.Sequential(*layers)
        self.output = CausalConv(channels[0], 1, 7)

    def forward(self, z):
        h = self.up(self.gru(self.input(z)))
        return torch.tanh(self.output(F.leaky_relu(h, 0.2)))


class VAE(nn.Module):
    def __init__(self, channels=CHANNELS, latent=LATENT):
        super().__init__()
        self.config = {"channels": list(channels), "latent": latent}
        self.encoder = Encoder(channels, latent)
        self.decoder = Decoder(channels, latent)

    def forward(self, x):
        """Training pass on (batch, 1, samples). Returns output, mean, logvar."""
        mean, logvar = self.encoder(x)
        z = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar)
        return self.decoder(z), mean, logvar

    def reconstruct(self, x, scale=1.0, offset=0.0):
        """Deterministic pass (posterior mean), with the latents bent."""
        mean, _ = self.encoder(x)
        return self.decoder(mean * scale + offset)

    def set_streaming(self, on):
        """Turn state keeping on or off. Always clears the saved state."""
        for module in self.modules():
            if isinstance(module, (CausalConv, CausalGRU)):
                module.streaming = on
                module.past = None


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = VAE(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()
