"""Audit pinned public sources offline. Emit only aggregate statistics and provenance."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pa.streambench import audit_public


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ami", "pitch", "tencent", "cutoffs", "out"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if not (args.ami or args.pitch or args.tencent) or (args.cutoffs and not args.tencent):
        parser.error("Provide --ami, --pitch or --tencent [--cutoffs PATH]")
    stats = audit_public(ami_path=args.ami, pitch_path=args.pitch, tencent=args.tencent, cutoffs=args.cutoffs)
    result = json.dumps(stats, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
