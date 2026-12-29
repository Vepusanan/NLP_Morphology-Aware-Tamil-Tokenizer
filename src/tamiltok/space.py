"""Assemble a self-contained Hugging Face Space folder for the playground (app/app.py).

The Space gets exactly what the app loads and nothing else:

    app.py                    copied from app/app.py
    segmenter.txt             which segmenter app.py uses
    tamiltok/                 the package, copied from src/tamiltok (so no pip install -e)
    models/baselines/         bpe-16k.model, unigram-16k.model, wordpiece-16k.json
    models/morph/             morph-<seg>-bpe-16k.json, morph-<seg>-unigram-16k.json
    models/segmenters/        the segmenter file (none for the suffix list)
    models/reference/tiktoken the two cached OpenAI encodings, so the Space needs no download
    requirements.txt          a short pinned list: only what these tokenizers import
    README.md                 the Space card; its YAML header tells HF how to run the app

Pins are read from the repo's requirements.txt, so the Space runs the same
versions as the experiments (a pickled CRF needs the same sklearn-crfsuite).
"""

import re
import shutil
from pathlib import Path

from tamiltok import segmenter as seg
from tamiltok.train_morph import model_path as morph_path

ROOT = Path(__file__).resolve().parents[2]

BASE = ["gradio", "sentencepiece", "tokenizers", "tiktoken", "regex"]
# Extra packages per segmenter, on top of BASE.
SEGMENTER_DEPS = {
    "suffix": [],
    "none": [],
    "morfessor": ["morfessor"],
    "morfessor-semi": ["morfessor"],
    "crf": ["sklearn-crfsuite", "python-crfsuite", "scikit-learn"],
    "bilstm-crf": ["torch"],
    "bilstm-crf-silver": ["torch"],
}
# The tiktoken cache: files named by the sha1 of each encoding's download URL.
TIKTOKEN_FILES = ("9b5ad71b2ce5302211f9c61530b329a4922fc6a4", "fb374d419588a4632f3f557e76b4b70aebbca790")


def needed_models(models_dir: Path, segmenter: str, size: str = "16k") -> dict[Path, Path]:
    """Source file -> path inside the Space's models/ for every file the playground loads."""
    models_dir = Path(models_dir)
    k = int(size.rstrip("k")) * 1000
    files = {
        models_dir / "baselines" / f"bpe-{size}.model": Path("baselines") / f"bpe-{size}.model",
        models_dir / "baselines" / f"unigram-{size}.model": Path("baselines") / f"unigram-{size}.model",
        models_dir / "baselines" / f"wordpiece-{size}.json": Path("baselines") / f"wordpiece-{size}.json",
    }
    for algo in ("bpe", "unigram"):
        src = morph_path(models_dir, segmenter, algo, k)
        files[src] = src.relative_to(models_dir)
    if segmenter != "none":
        src = seg.model_path(segmenter, models_dir / "segmenters")
        if src is not None:
            files[src] = Path("segmenters") / src.name
    for name in TIKTOKEN_FILES:
        files[models_dir / "reference" / "tiktoken" / name] = Path("reference") / "tiktoken" / name
    return files


def pins(requirements: Path, packages: list[str]) -> list[str]:
    """`name==version` lines for packages, from a uv-compiled requirements.txt (Linux / Python 3.11 line)."""
    found: dict[str, str] = {}
    for line in Path(requirements).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)\s*(?:;\s*(.*))?$", line.strip())
        if not m:
            continue
        name, version, marker = m.group(1).lower(), m.group(2), m.group(3) or ""
        if "3.12" in marker and ">=" in marker or "sys_platform == 'darwin'" in marker:
            continue  # the Space runs Linux, Python 3.11
        found.setdefault(name, version)
    missing = [p for p in packages if p.lower() not in found]
    if missing:
        raise KeyError(f"not pinned in {requirements}: {', '.join(missing)}")
    return [f"{p}=={found[p.lower()]}" for p in packages]


def readme(title: str, segmenter: str, gradio_version: str) -> str:
    return f"""---
title: {title}
emoji: 🔤
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: {gradio_version}
python_version: "3.11"
app_file: app.py
pinned: false
license: cc-by-sa-4.0
---

# {title}

Type Tamil text and see how five tokenizers cut it: three standard ones
(SentencePiece BPE and Unigram, WordPiece) and two morphology-aware ones that
first split words into morphemes with the `{segmenter}` segmenter. All have a
16k vocabulary and were trained on the same Tamil Wikipedia sample. GPT-4o and
GPT-4 counts are shown for comparison.

The tokenizers are trained on Tamil Wikipedia text (CC BY-SA 4.0), so they are
shared under the same licence.
"""


def build(out: Path, segmenter: str, models_dir: Path | None = None, size: str = "16k",
          title: str = "Tamil tokenizer playground", log=print) -> list[Path]:  # fmt: skip
    """Write the Space folder to out (replacing it) and return the files written."""
    from tamiltok.registry import MODELS_DIR

    models_dir = Path(models_dir or MODELS_DIR)
    if segmenter not in seg.NAMES and segmenter != "none":
        raise KeyError(f"unknown segmenter {segmenter!r}")
    files = needed_models(models_dir, segmenter, size)
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError("missing model files:\n  " + "\n  ".join(missing))

    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy2(ROOT / "app" / "app.py", out / "app.py")
    (out / "segmenter.txt").write_text(segmenter + "\n", encoding="utf-8")
    shutil.copytree(ROOT / "src" / "tamiltok", out / "tamiltok", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for src, rel in files.items():
        dst = out / "models" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src.resolve(), dst)  # resolve: follow symlinks, the Space needs real files

    lines = pins(ROOT / "requirements.txt", BASE + SEGMENTER_DEPS[segmenter])
    if "torch" in SEGMENTER_DEPS[segmenter]:
        lines.insert(0, "--extra-index-url https://download.pytorch.org/whl/cpu")  # CPU wheel, much smaller
    (out / "requirements.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    gradio_version = next(p for p in lines if p.startswith("gradio==")).split("==")[1]
    (out / "README.md").write_text(readme(title, segmenter, gradio_version), encoding="utf-8")

    written = sorted(p for p in out.rglob("*") if p.is_file())
    size_mb = sum(p.stat().st_size for p in written) / 1e6
    log(f"wrote {len(written)} files ({size_mb:.1f} MB) to {out}")
    return written
