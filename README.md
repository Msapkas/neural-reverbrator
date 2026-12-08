# Neural Reverbrator

A neural audio effect that runs in real time and can be bent by changing its
parameters while it plays. First input to design for: voice.

## Targets, in order

1. **Python on the PC.** Demonstrator: voice through the laptop mic.
2. **VCV Rack module**, released for others to use.
3. **Cheap FPGA** (needs DSP slices and LUTs, little I/O). No board chosen; not
   a concern yet.

## Run

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m neuralverb live                    # mic -> echo -> output
.venv\Scripts\python -m neuralverb file in.wav out.wav
.venv\Scripts\python -m neuralverb devices                 # list audio devices
.venv\Scripts\python -m unittest discover -s tests -t .

.venv\Scripts\python -m neuralverb.data                    # prepare VCTK (once)
.venv\Scripts\python -m neuralverb.train                   # --resume to continue
.venv\Scripts\python -m neuralverb live --effect neural
```

**Use headphones for `live`**, or the mic will pick up the speakers and howl.

## Real-time budget

The project runs at **48 kHz** (the laptop's native rate), so one sample lasts
20.8 µs. Processing runs in blocks, so the rule is:
**compute a block faster than it plays** (128 samples = 2.67 ms). The model must be
causal (no look-ahead) and keep its state between blocks.

Latency on the PC is set mostly by the sound device, not the block size: the
laptop (WASAPI shared mode) reports 22 ms in + 26 ms out, about 50 ms round trip.

Live inference runs on the CPU; the GPU is for training.

## Model

Causal variational autoencoder (`neuralverb/model.py`), about 650k parameters,
1.5 G multiply-adds per second of audio. One latent frame per 64 samples
(1.33 ms), 16 latent values per frame, which are the knobs for bending the sound.

- Per-sample hosts (VCV) must buffer 64 samples.
- **PyTorch is too slow for 128-sample blocks** (per-call overhead), so live use
  goes through the C++ engine below. `--engine torch` falls back to 512 samples.
- Dilated convolutions are avoided: their PyTorch CPU path is very slow.
- At 650k parameters it is probably too big for a cheap FPGA's block RAM; shrink
  it before the port.

Data: [VCTK 0.92](https://datashare.ed.ac.uk/handle/10283/3443) (CC BY 4.0,
credit required), in `data/vctk` (not in git), 8 speakers held out for
validation.

## C++ engine

`engine/nv_engine.hpp` is a dependency-free C++11 implementation of the model,
used by both Python (as a DLL) and the VCV module. A test checks it against
PyTorch. Build the DLL in the MSYS2 MinGW 64-bit shell:

```sh
sh engine/build.sh
```

Measured on the i7-10750H, 128-sample blocks: 0.8 ms of 2.67 ms (about 30% of one
core) on Ultimate Performance, 1.0 ms (38%) on Balanced. A smaller model is the
main way to reduce this.

## Phases

1. **Audio pipeline, no network.** File or live input -> block processor ->
   output, with timing per block.
2. **Dataset.** Dry sounds (recorded and synthesized). For effects, wet targets
   are the dry signal convolved with impulse responses, so pairs are aligned.
3. **Small causal (variational) autoencoder.** Clean in, reconstruction out.
   Loss: multi-resolution STFT plus waveform L1.
4. **GUI.** Sliders for latent offsets/scales and per-layer gains, with an
   output limiter.
5. **Reverb.** Dry in, wet out.
6. **VCV Rack module.** Inference in C++, weights exported from PyTorch.
7. **FPGA.** Quantize, then port.

Check for every model: block-by-block output equals whole-file output.

## VCV Rack notes

- Installed at `D:\VCV\Rack2Free` (comes with Fundamental 2.6.4).
- A module's `process()` is called **once per sample**. The model must either run
  per sample or buffer a block inside the module and add that much latency.
- No libtorch in the plugin. Use a small C++ inference core (own code, or a
  library such as RTNeural after checking licences).
- Audio is about ±5 V in Rack; scale to ±1 for the model.
- Training data can be recorded in Rack: dry on left, wet on right, so the pair
  stays sample-aligned.
- Module source is in `vcv/NeuralVerb`. It adds 64 samples (1.33 ms) of delay and
  passes audio through if it has no weights. Set Rack to 48 kHz.
- Controls: knobs 0–15 add -3 to +3 to one latent each (numbered like the
  `latentNN` sample files); SCALE (0 to 2) multiplies all latents. To give it the
  trained model, then rebuild:
  `.venv\Scripts\python -m neuralverb.export checkpoints\vae.pt vcv\NeuralVerb\res\vae.nvw`

To try it, open `vcv/NeuralVerb-test.vcv`: mic into NeuralVerb into VCV Mix (channel
1 is the model, channel 2 the dry mic). Pick the mic in the left audio module and
headphones in the right one.

### Building the plugin

Needs MSYS2 (`C:\msys64`) with the packages listed at
<https://vcvrack.com/manual/Building>, and the
[Rack SDK](https://vcvrack.com/downloads/Rack-SDK-latest-win-x64.zip) unzipped
to `vcv/sdk/Rack-SDK` (built against the SDK dated 2025-11-04, matching Rack
2.6.6). The SDK compiles as C++11; a C++17 library would need the standard
raised in the Makefile. In the **MSYS2 MinGW 64-bit** shell:

```sh
cd /d/Neural-Reverbator/vcv/NeuralVerb
make install    # builds and copies into the Rack user folder
```

## Known hard points

- **Reverb tails are long.** 2 s is 96,000 samples of memory, too much for a
  small per-sample network. Likely approach: a hybrid with a trainable feedback
  delay network or learned impulse response, plus a small network.
- **Editing raw weights is unpredictable** and can blow up the output. Latent
  values and layer gains make better controls.
- **Large autoencoders will not fit the hardware.** Keep layers simple (small
  1-D convolutions, GRU) so they can be quantized and ported.

## Open decisions

- How the VCV module handles other engine sample rates (resample, or require
  48 kHz)
- Plugin licence before release (`plugin.json` says `proprietary` for now)
- Acceptable latency
- FPGA board

## Development machine

Windows 11, Python 3.14, RTX 2060 (6 GB). CUDA 12.6 PyTorch wheels exist for
this Python version. MSYS2 in `C:\msys64` for the VCV plugin.
