import argparse

import numpy as np
import sounddevice as sd

from . import BLOCK_SIZE
from .processors import PROCESSORS
from .stream import process_file, run_live


def neural_processor(args):
    """Build the autoencoder processor. Returns (processor, block size)."""
    # Imported here because torch is slow to import.
    from .export import export_bytes
    from .model import load_model
    from .native import DLL, NativeProcessor

    engine = args.engine or ("cpp" if DLL.exists() else "torch")
    if engine == "cpp":
        processor = NativeProcessor(export_bytes(load_model(args.checkpoint)))
        block = args.block or BLOCK_SIZE
    else:
        from .neural import NeuralProcessor
        processor = NeuralProcessor(args.checkpoint)
        # PyTorch's per-call overhead is too high for small blocks.
        block = args.block or 512
    processor.process(np.zeros(block, dtype=np.float32))  # warm up
    processor.reset()
    print(f"engine: {engine}, block {block}")
    return processor, block


def main():
    parser = argparse.ArgumentParser(prog="neuralverb")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("devices", help="list audio devices")

    live = sub.add_parser("live", help="microphone to speakers")
    live.add_argument("--seconds", type=float)
    live.add_argument("--input", type=int, help="device index")
    live.add_argument("--output", type=int, help="device index")
    live.add_argument("--gain", type=float, default=0.8)

    file = sub.add_parser("file", help="process a wav file")
    file.add_argument("in_path")
    file.add_argument("out_path")

    for p in (live, file):
        p.add_argument("--effect", choices=[*PROCESSORS, "neural"],
                       default="echo")
        p.add_argument("--checkpoint", default="checkpoints/vae.pt",
                       help="model file for --effect neural")
        p.add_argument("--engine", choices=["cpp", "torch"],
                       help="default: cpp if engine/build.sh has been run")
        p.add_argument("--block", type=int,
                       help=f"default {BLOCK_SIZE} (512 with --engine torch)")

    args = parser.parse_args()
    if args.command == "devices":
        print(sd.query_devices())
        return

    if args.effect == "neural":
        processor, args.block = neural_processor(args)
    else:
        processor = PROCESSORS[args.effect]()
        args.block = args.block or BLOCK_SIZE
    if args.command == "live":
        run_live(processor, args.seconds, args.input, args.output,
                 args.block, args.gain)
    else:
        process_file(processor, args.in_path, args.out_path, args.block)


if __name__ == "__main__":
    main()
