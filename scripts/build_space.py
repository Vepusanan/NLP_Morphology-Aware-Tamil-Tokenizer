"""Build the Hugging Face Space folder for the playground app.

    python scripts/build_space.py --segmenter crf            # writes dist/space/
    cd dist/space && python app.py                           # try it exactly as the Space will run it
    hf upload USER/tamil-tokenizers dist/space . --repo-type space

Logic in src/tamiltok/space.py.
"""

import argparse
from pathlib import Path

from tamiltok.space import build


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--segmenter", default="suffix", help="segmenter behind the morph-aware tokenizers (default: suffix)")
    p.add_argument("--size", default="16k")
    p.add_argument("--out", type=Path, default=Path("dist/space"))
    p.add_argument("--models", type=Path, default=None, help="models folder (default: models/ or $TAMILTOK_MODELS)")
    p.add_argument("--title", default="Tamil tokenizer playground")
    args = p.parse_args()
    build(args.out, args.segmenter, args.models, args.size, args.title)
    print(f"next: cd {args.out} && python app.py")


if __name__ == "__main__":
    main()
