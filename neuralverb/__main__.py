import argparse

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
        p.add_argument("--effect", choices=PROCESSORS, default="echo")
        p.add_argument("--block", type=int, default=BLOCK_SIZE)

    args = parser.parse_args()
    if args.command == "devices":
        print(sd.query_devices())
        return

    processor = PROCESSORS[args.effect]()
    if args.command == "live":
        run_live(processor, args.seconds, args.input, args.output,
                 args.block, args.gain)
    else:
        process_file(processor, args.in_path, args.out_path, args.block)


if __name__ == "__main__":
    main()
