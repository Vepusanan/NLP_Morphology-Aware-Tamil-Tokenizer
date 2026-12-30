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
`check()` reports what a build would copy and what is missing, without writing.
"""

import hashlib
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from tamiltok import segmenter as seg
from tamiltok.train_morph import model_path as morph_path

ROOT = Path(__file__).resolve().parents[2]

# Segmenters the Space can be built with. "none" is the morph-none control (no morpheme row).
# The default stays the suffix list until a segmenter has won on real gold dev.
SEGMENTERS = (*seg.NAMES, "none")
DEFAULT_SEGMENTER = "suffix"

# regex is tiktoken's dependency; pinned so the Space matches our environment.
BASE = ["gradio", "sentencepiece", "tokenizers", "tiktoken", "regex"]
# Extra packages per segmenter, on top of BASE. Only the BiLSTM segmenters need torch.
SEGMENTER_DEPS = {
    "suffix": [],
    "none": [],
    "morfessor": ["morfessor"],
    "morfessor-semi": ["morfessor"],
    "crf": ["sklearn-crfsuite", "python-crfsuite", "scikit-learn"],
    "bilstm-crf": ["torch"],
    "bilstm-crf-silver": ["torch"],
}
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

# The encodings behind ref-gpt4 and ref-gpt4o, with the sha256 tiktoken checks them against
# (tiktoken_ext/openai_public.py). tiktoken names a cache file by the sha1 of its URL, and
# downloads again if the file is missing or its sha256 differs, so both are verified at build.
TIKTOKEN_ENCODINGS = {
    "cl100k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    ),
    "o200k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
        "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    ),
}


def tiktoken_cache_name(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()


def needed_models(models_dir: Path, segmenter: str, size: str = "16k") -> dict[Path, Path]:
    """Source file -> path inside the Space's models/ for every file the playground loads."""
    if segmenter not in SEGMENTERS:
        raise KeyError(f"unknown segmenter {segmenter!r}; choose from {', '.join(SEGMENTERS)}")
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
    for url, _ in TIKTOKEN_ENCODINGS.values():
        name = tiktoken_cache_name(url)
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
        if ("3.12" in marker and ">=" in marker) or "sys_platform == 'darwin'" in marker:
            continue  # the Space runs Linux, Python 3.11
        found.setdefault(name, version)
    missing = [p for p in packages if p.lower() not in found]
    if missing:
        raise KeyError(f"not pinned in {requirements}: {', '.join(missing)}")
    return [f"{p}=={found[p.lower()]}" for p in packages]


def requirements(segmenter: str, repo_requirements: Path | None = None) -> list[str]:
    """The Space's requirements.txt lines. torch, when needed, is the CPU-only build."""
    lines = pins(repo_requirements or ROOT / "requirements.txt", BASE + SEGMENTER_DEPS[segmenter])
    if "torch" in SEGMENTER_DEPS[segmenter]:
        i = next(i for i, p in enumerate(lines) if p.startswith("torch=="))
        version = lines[i].split("==")[1].split("+")[0]
        lines[i] = f"torch=={version}+cpu"  # the local label stops pip from taking PyPI's CUDA build
        lines.insert(0, f"--extra-index-url {TORCH_CPU_INDEX}")
    return lines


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
16k vocabulary and were trained on the same sample of Tamil Wikipedia. GPT-4o
and GPT-4 token counts are shown for comparison.

## Sources and licence

- The tokenizers were trained on Tamil Wikipedia text (CC BY-SA). We share them
  under CC BY-SA 4.0; the licence tag above is that choice.
- The GPT-4o and GPT-4 counts use OpenAI's `o200k_base` and `cl100k_base`
  encoding files, as downloaded by the `tiktoken` package, bundled here so the
  Space downloads nothing at start-up.
"""


@dataclass
class Plan:
    segmenter: str
    files: dict[Path, Path]
    requirements: list[str]
    missing: list[Path] = field(default_factory=list)
    bad_hash: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing and not self.bad_hash

    @property
    def size_mb(self) -> float:
        return sum(p.stat().st_size for p in self.files if p.exists()) / 1e6

    def problems(self) -> str:
        out = [f"missing: {p}" for p in self.missing]
        out += [f"tiktoken file for {name} has the wrong sha256: tiktoken would download it again"
                for name in self.bad_hash]  # fmt: skip
        return "\n  ".join(out)


def check(segmenter: str = DEFAULT_SEGMENTER, models_dir: Path | None = None, size: str = "16k") -> Plan:
    """What a build would copy, and anything missing or wrong, without writing anything."""
    from tamiltok.registry import MODELS_DIR

    models_dir = Path(models_dir or MODELS_DIR)
    files = needed_models(models_dir, segmenter, size)
    plan = Plan(segmenter, files, requirements(segmenter))
    plan.missing = [p for p in files if not p.exists()]
    for name, (url, sha256) in TIKTOKEN_ENCODINGS.items():
        path = models_dir / "reference" / "tiktoken" / tiktoken_cache_name(url)
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            plan.bad_hash.append(name)
    return plan


def build(out: Path, segmenter: str = DEFAULT_SEGMENTER, models_dir: Path | None = None, size: str = "16k",
          title: str = "Tamil tokenizer playground", log=print) -> list[Path]:  # fmt: skip
    """Write the Space folder to out (replacing it) and return the files written."""
    plan = check(segmenter, models_dir, size)
    if not plan.ok:
        raise FileNotFoundError("cannot build the Space:\n  " + plan.problems())

    out = Path(out)
    if out.exists():
        if not (out / "app.py").exists() or not (out / "segmenter.txt").exists():
            raise FileExistsError(f"{out} exists and is not a Space folder built by this script; not replacing it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy2(ROOT / "app" / "app.py", out / "app.py")
    (out / "segmenter.txt").write_text(segmenter + "\n", encoding="utf-8")
    shutil.copytree(ROOT / "src" / "tamiltok", out / "tamiltok", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for src, rel in plan.files.items():
        dst = out / "models" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src.resolve(), dst)  # resolve: follow symlinks, the Space needs real files

    (out / "requirements.txt").write_text("\n".join(plan.requirements) + "\n", encoding="utf-8")
    gradio_version = next(p for p in plan.requirements if p.startswith("gradio==")).split("==")[1]
    (out / "README.md").write_text(readme(title, segmenter, gradio_version), encoding="utf-8")

    written = sorted(p for p in out.rglob("*") if p.is_file())
    size_mb = sum(p.stat().st_size for p in written) / 1e6
    log(f"wrote {len(written)} files ({size_mb:.1f} MB) to {out}")
    return written
