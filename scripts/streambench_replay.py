"""Rotate replay methods over StreamBench traces. Default to accelerated mock checks."""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pa.streambench import DEFAULT_METHODS, METHODS, replay_streams


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-port", type=int, help="Run at 1.0x on a loopback vLLM server")
    parser.add_argument("--model", default="qwen3.5-9b")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=DEFAULT_METHODS)
    args = parser.parse_args()
    asyncio.run(replay_streams(args.streams, args.out, methods=args.methods,
                               local_port=args.local_port, model=args.model))
    print(args.out / "cost.jsonl")


if __name__ == "__main__":
    main()
