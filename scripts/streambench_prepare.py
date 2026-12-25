"""Prepare private text streams or validate StreamBench inputs."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pa.streambench import prepare_diary, prepare_public, stream_folders, validate_trace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    public = commands.add_parser("public")
    public.add_argument("--ami", type=Path, required=True)
    content = public.add_mutually_exclusive_group(required=True)
    content.add_argument("--pitch", type=Path)
    content.add_argument("--tencent", type=Path)
    public.add_argument("--cutoffs", type=Path)
    public.add_argument("--n", type=int, choices=range(1, 11), default=1)
    public.add_argument("--focus", action="store_true")
    public.add_argument("--out", type=Path, required=True)
    diary = commands.add_parser("diary")
    diary.add_argument("--input", type=Path, required=True)
    diary.add_argument("--out", type=Path, required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("--streams", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "public":
        index = prepare_public(args.ami, args.out, pitch_path=args.pitch, tencent=args.tencent,
                               cutoffs=args.cutoffs, n=args.n, focus=args.focus)
        print(f"{len(index['traces'])} semi-synthetic streams (UNSCORED)")
    elif args.command == "diary":
        index = prepare_diary(args.input, args.out)
        print(f"Coverage {index['coverage']}, {index['events']} signals, {index['chats']} chat turns")
    else:
        for folder in stream_folders(args.streams):
            print(validate_trace(folder))


if __name__ == "__main__":
    main()
