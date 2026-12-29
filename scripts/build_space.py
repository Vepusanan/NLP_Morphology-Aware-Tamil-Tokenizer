"""Build the Hugging Face Space folder for the playground app.

    python scripts/build_space.py --check                    # list what would be copied; write nothing
    python scripts/build_space.py                            # suffix segmenter (default) -> dist/space/
    cd dist/space && python app.py                           # try it exactly as the Space will run it
    hf repos create USER/tamil-tokenizers --type space --sdk gradio --private
    hf upload USER/tamil-tokenizers dist/space . --repo-type space

Keep the Space private until the licence is confirmed (data/SOURCES.md).
Logic in src/tamiltok/space.py.
"""

import argparse
import sys
from pathlib import Path

from tamiltok.space import DEFAULT_SEGMENTER, SEGMENTERS, build, check


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segmenter", default=DEFAULT_SEGMENTER, choices=SEGMENTERS,
                   help=f"segmenter behind the morph-aware tokenizers (default: {DEFAULT_SEGMENTER})")  # fmt: skip
    p.add_argument("--size", default="16k")
    p.add_argument("--out", type=Path, default=Path("dist/space"))
    p.add_argument("--models", type=Path, default=None, help="models folder (default: models/ or $TAMILTOK_MODELS)")
    p.add_argument("--title", default="Tamil tokenizer playground")
    p.add_argument("--check", action="store_true", help="report what would be copied and what is missing; write nothing")
    args = p.parse_args()

    if args.check:
        plan = check(args.segmenter, args.models, args.size)
        for src, rel in plan.files.items():
            print(f"{'ok     ' if src.exists() else 'MISSING'} models/{rel.as_posix()}  <- {src}")
        print("requirements.txt:\n  " + "\n  ".join(plan.requirements))
        print(f"model files: {plan.size_mb:.1f} MB")
        if not plan.ok:
            print("problems:\n  " + plan.problems())
            sys.exit(1)
        return
    build(args.out, args.segmenter, args.models, args.size, args.title)
    print(f"next: cd {args.out} && python app.py")


if __name__ == "__main__":
    main()
