"""Constants shared by every stage of the harness."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS_ROOT = ROOT / "reports"
MDX_CHECKER = ROOT / "tools" / "mdx-check" / "check.mjs"


@dataclass(frozen=True)
class Dirs:
    work: Path   # internal: SQLite state + per-page MDX mirrors
    mdx: Path    # output: title tree, one file per smallest section


def paths() -> Dirs:
    """Output locations. ALIFTA_WORKDIR=trial puts a trial run's state and
    output under trial/ so it never mixes with the real run."""
    base = os.environ.get("ALIFTA_WORKDIR")
    root = (ROOT / base) if base else ROOT
    return Dirs(work=root / "work", mdx=root / "mdx")

BASE_URL = "https://inference.hyde.tech/v1"
API_KEY_ENV = "HYDE_INFERENCE_API_KEY"
DEFAULT_MODEL = "hyde/kimi-k3.1-pro"
DEFAULT_REASONING = "max"   # slow but precise; endpoint accepts none..max
DEFAULT_MAX_TOKENS = 128000  # per call, reasoning included

# Text-layer colours used by the alifta PDFs (verified on vol 01).
BLUE = 0x0000FF   # Qur'an, hadith, highlighted names
GREEN = 0x008000  # "(Part No : 1, Page No: 43)" book-page markers

RENDER_DPI = 150  # current page image sent to the LLM
CONTEXT_DPI = 110  # previous page image (context only)
NEXT_PREVIEW_FRACTION = 0.4  # top share of the next page shown as context
OCR_DPI = 200     # image given to tesseract (scanned volumes only)

# --------------------------------------------------------------------------
# Component vocabulary: the contract between the harness and the web
# renderer. Every JSX tag the model may emit, with the attributes it may set.
# Headings are plain Markdown (#, ##, ###).
# --------------------------------------------------------------------------
COMPONENTS: dict[str, set[str]] = {
    "Quran": {"ref", "cont"},
    "Hadith": {"source", "narrator", "cont"},
    "Quote": {"by", "type", "cont"},
    "Person": set(),
    "Arabic": set(),
    "Basmala": set(),
    "PageMarker": {"part", "page"},
    "Question": {"n", "cont"},
    "Signature": {"cont"},
}
SELF_CLOSING = {"PageMarker"}
# Components whose text the source prints in blue.
BLUE_COMPONENTS = {"Quran", "Hadith", "Person"}

# Site chrome that must never reach the output. Only whole chrome phrases:
# "Kingdom of Saudi Arabia" alone also occurs in real content.
CHROME_PHRASES = [
    "All Rights Reserved",
    "Kingdom of Saudi Arabia Portal of the general Presidency",
]

# Deterministic fidelity thresholds. Text-layer pages are compared against
# exact text; scanned pages against tesseract, which is noisier.
#   error: below this the page is sent back for repair
#   warn:  below this the page is flagged (and oversampled in verification)
THRESHOLDS = {
    "text": {"recall_error": 0.95, "recall_warn": 0.99, "precision_error": 0.97,
             "precision_warn": 0.99, "role_run": 4},
    "scan": {"recall_error": 0.92, "recall_warn": 0.97, "precision_error": 0.94,
             "precision_warn": 0.99, "role_run": 6},
}
