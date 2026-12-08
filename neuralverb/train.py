"""Train the autoencoder: python -m neuralverb.train"""

import argparse
import ctypes
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from . import SAMPLE_RATE
from .data import DATA_DIR, Crops
from .model import CHANNELS, HOP, LATENT, VAE

FFT_SIZES = (128, 256, 512, 1024, 2048)


def stft_loss(output, target):
    """Spectral convergence plus log-magnitude distance at several resolutions."""
    output, target = output.squeeze(1), target.squeeze(1)
    total = 0.0
    for size in FFT_SIZES:
        window = torch.hann_window(size, device=output.device)
        a, b = (torch.stft(s, size, size // 4, window=window,
                           return_complex=True).abs() for s in (output, target))
        convergence = ((a - b).norm(dim=(1, 2)) / (b.norm(dim=(1, 2)) + 1e-5)).mean()
        log_distance = F.l1_loss(torch.log(a + 1e-4), torch.log(b + 1e-4))
        total = total + convergence + log_distance
    return total / len(FFT_SIZES)


def losses(model, x):
    output, mean, logvar = model(x)
    spectral = stft_loss(output, x)
    wave = F.l1_loss(output, x)
    kl = 0.5 * (mean ** 2 + logvar.exp() - 1 - logvar).mean()
    return spectral, wave, kl


@torch.inference_mode()
def render(model, clips, folder, bend=False):
    """Write reconstructions of the validation clips (and bent versions)."""
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    for i, clip in enumerate(clips):
        x = clip[None]
        mean, _ = model.encoder(x)
        versions = {"original": x, "reconstruction": model.decoder(mean)}
        if bend:
            # Push the three most active latents, one at a time.
            for dim in mean[0].var(dim=-1).argsort(descending=True)[:3].tolist():
                z = mean.clone()
                z[:, dim] += 3.0
                versions[f"latent{dim:02d}_plus3"] = model.decoder(z)
        # Same gain for every version of a clip, so levels stay comparable.
        gain = 0.7 / x.abs().max().clamp(min=1e-4)
        for name, audio in versions.items():
            sf.write(folder / f"clip{i}_{name}.wav",
                     (audio[0, 0] * gain).clamp(-1, 1).cpu().numpy(), SAMPLE_RATE)
    model.train()


def keep_awake():
    """Stop Windows from sleeping while this process runs."""
    if os.name == "nt":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=Path("checkpoints"))
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--crop", type=int, default=512 * HOP)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--beta", type=float, default=0.005,
                        help="final KL weight, reached by step 10000")
    parser.add_argument("--every", type=int, default=2000,
                        help="validate and save this often")
    parser.add_argument("--channels", type=int, nargs=4, default=CHANNELS)
    parser.add_argument("--latent", type=int, default=LATENT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    keep_awake()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = args.out / "vae.pt"
    state = None
    config = {"channels": list(args.channels), "latent": args.latent}
    if args.resume:
        state = torch.load(path, map_location=device, weights_only=True)
        config = state["config"]
    model = VAE(**config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), args.lr, betas=(0.8, 0.99))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.steps, eta_min=args.lr / 10)
    args.out.mkdir(parents=True, exist_ok=True)
    start = 0
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["step"]

    train = Crops(args.data / "train.i16", args.crop, seed=start)
    val = Crops(args.data / "val.i16", args.crop, seed=1)
    val_batches = [torch.from_numpy(val.batch(args.batch)).to(device) for _ in range(4)]
    clips = torch.from_numpy(
        Crops(args.data / "val.i16", 5 * SAMPLE_RATE // HOP * HOP, seed=2).batch(3)
    ).to(device)

    print(f"device {device}, parameters "
          f"{sum(p.numel() for p in model.parameters())}, from step {start}", flush=True)
    t0 = time.time()
    running = np.zeros(3)
    count = 0
    for step in range(start + 1, args.steps + 1):
        x = torch.from_numpy(train.batch(args.batch)).to(device)
        spectral, wave, kl = losses(model, x)
        beta = args.beta * min(max(step - 1000, 0) / 9000, 1.0)
        loss = spectral + 5 * wave + beta * kl
        if not torch.isfinite(loss):
            raise SystemExit(f"loss is not finite at step {step}")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        running += [spectral.item(), wave.item(), kl.item()]
        count += 1

        if step % 200 == 0:
            s, w, k = running / count
            print(f"step {step} spectral {s:.4f} wave {w:.5f} kl {k:.3f} "
                  f"| {(time.time() - t0) / (step - start):.3f} s/step", flush=True)
            running[:] = 0
            count = 0

        if step % args.every == 0 or step == args.steps:
            model.eval()
            torch.manual_seed(step)
            with torch.inference_mode():
                scores = np.mean([[v.item() for v in losses(model, b)]
                                  for b in val_batches], axis=0)
            print(f"VAL step {step} spectral {scores[0]:.4f} wave "
                  f"{scores[1]:.5f} kl {scores[2]:.3f}", flush=True)
            torch.save({"model": model.state_dict(),
                        "config": model.config,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "step": step}, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            render(model, clips, args.out / "samples", bend=step == args.steps)
            model.train()


if __name__ == "__main__":
    main()
