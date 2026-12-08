"""Run a processor block by block, on a file or live from the microphone."""

import time

import numpy as np
import sounddevice as sd
import soundfile as sf

from . import BLOCK_SIZE, SAMPLE_RATE


def run_blocks(processor, signal, block_size=BLOCK_SIZE):
    """Process a mono signal in blocks. Returns (output, seconds per block)."""
    out = np.empty_like(signal)
    times = []
    for start in range(0, len(signal), block_size):
        block = signal[start:start + block_size]
        n = len(block)
        if n < block_size:
            # Zero-pad the last block: models need whole blocks.
            block = np.pad(block, (0, block_size - n))
        t0 = time.perf_counter()
        out[start:start + n] = processor.process(block)[:n]
        times.append(time.perf_counter() - t0)
    return out, np.array(times)


def timing_report(times, block_size, sample_rate):
    if len(times) == 0:
        return "no blocks processed"
    budget = block_size / sample_rate
    return (
        f"{len(times)} blocks of {block_size}, budget {budget * 1e3:.2f} ms | "
        f"mean {times.mean() * 1e3:.3f} ms, "
        f"p99 {np.percentile(times, 99) * 1e3:.3f} ms, "
        f"max {times.max() * 1e3:.3f} ms | "
        f"over budget: {(times > budget).sum()}"
    )


def process_file(processor, in_path, out_path, block_size=BLOCK_SIZE):
    audio, sample_rate = sf.read(in_path, dtype="float32", always_2d=True)
    out, times = run_blocks(processor, audio.mean(axis=1), block_size)
    sf.write(out_path, np.clip(out, -1, 1), sample_rate)
    print(timing_report(times, block_size, sample_rate))


def _wasapi_devices():
    """Default WASAPI (input, output), which has far less latency than MME."""
    for api in sd.query_hostapis():
        if "WASAPI" in api["name"]:
            return api["default_input_device"], api["default_output_device"]
    return None


def pick_devices(input_device=None, output_device=None):
    """Return (input, output) from the same host API, preferring WASAPI."""
    if input_device is None and output_device is None:
        return _wasapi_devices() or (None, None)
    if input_device is not None and output_device is not None:
        return input_device, output_device
    given = input_device if input_device is not None else output_device
    api = sd.query_hostapis(sd.query_devices(given)["hostapi"])
    if input_device is None:
        return api["default_input_device"], output_device
    return input_device, api["default_output_device"]


def run_live(processor, seconds=None, input_device=None, output_device=None,
             block_size=BLOCK_SIZE, gain=0.8):
    """Microphone -> processor -> speakers until Ctrl+C or `seconds` elapse."""
    input_device, output_device = pick_devices(input_device, output_device)
    extra = None
    if input_device is not None:
        api = sd.query_devices(input_device)["hostapi"]
        if "WASAPI" in sd.query_hostapis(api)["name"]:
            # Let Windows resample if the devices run at another rate.
            extra = sd.WasapiSettings(auto_convert=True)

    times = []
    problems = []
    peaks = []

    def callback(indata, outdata, frames, time_info, status):
        if status:
            problems.append(str(status))
        peaks.append(float(np.abs(indata).max()))
        t0 = time.perf_counter()
        wet = processor.process(indata[:, 0])
        # Hard limit: a mistuned processor must not blast the speakers.
        outdata[:] = np.clip(wet * gain, -0.9, 0.9)[:, None]
        times.append(time.perf_counter() - t0)

    with sd.Stream(samplerate=SAMPLE_RATE, blocksize=block_size,
                   device=(input_device, output_device), channels=(1, 2),
                   dtype="float32", latency="low", extra_settings=extra,
                   callback=callback) as stream:
        in_lat, out_lat = stream.latency
        print(f"Running. Reported latency: in {in_lat * 1e3:.1f} ms, "
              f"out {out_lat * 1e3:.1f} ms. Ctrl+C to stop.")
        try:
            if seconds is None:
                while True:
                    time.sleep(0.2)
            else:
                time.sleep(seconds)
        except KeyboardInterrupt:
            pass

    print(timing_report(np.array(times), block_size, SAMPLE_RATE))
    print(f"stream warnings (dropouts): {len(problems)}")
    peak = max(peaks, default=0.0)
    print(f"mic input peak: {peak:.5f}" + (
        "  (SILENT: check Windows microphone privacy settings)"
        if peak == 0 else ""))
