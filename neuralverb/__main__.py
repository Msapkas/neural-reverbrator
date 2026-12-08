import argparse

import numpy as np
import sounddevice as sd

from . import BLOCK_SIZE
from .processors import PROCESSORS
from .stream import process_file, run_live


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
        p.add_argument("--block", type=int,
                       help=f"default {BLOCK_SIZE}, or 512 for neural")

    args = parser.parse_args()
    if args.command == "devices":
        print(sd.query_devices())
        return

    if args.block is None:
        # PyTorch's per-call overhead is too high for small blocks.
        args.block = 512 if args.effect == "neural" else BLOCK_SIZE
    if args.effect == "neural":
        from .neural import NeuralProcessor  # torch is slow to import
        processor = NeuralProcessor(args.checkpoint)
        processor.process(np.zeros(args.block, dtype=np.float32))  # warm up
        processor.reset()
    else:
        processor = PROCESSORS[args.effect]()
    if args.command == "live":
        run_live(processor, args.seconds, args.input, args.output,
                 args.block, args.gain)
    else:
        process_file(processor, args.in_path, args.out_path, args.block)


if __name__ == "__main__":
    main()
