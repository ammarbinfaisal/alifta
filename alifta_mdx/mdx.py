"""MDX helpers: parsing our component vocabulary, tokenising, and the real
MDX compiler (a long-running Node process, see tools/mdx-check)."""

from __future__ import annotations

import atexit
import json
import re
import subprocess
import threading
import unicodedata
from dataclasses import dataclass
from typing import Optional

from .config import BLUE_COMPONENTS, MDX_CHECKER

TAG_RE = re.compile(r"<(/?)([A-Za-z][\w.]*)((?:\s+[\w-]+=(?:\"[^\"]*\"|\{[^}]*\}))*)\s*(/?)>")
ATTR_RE = re.compile(r"([\w-]+)=(?:\"([^\"]*)\"|\{([^}]*)\})")
FRONT_RE = re.compile(r"^---\n.*?\n---\n\n?", re.S)
COMMENT_RE = re.compile(r"\{/\*.*?\*/\}", re.S)


def strip_frontmatter(text: str) -> str:
    return FRONT_RE.sub("", text, count=1).strip()


def attrs(attr_text: str) -> dict[str, str]:
    return {m.group(1): (m.group(2) if m.group(2) is not None else m.group(3))
            for m in ATTR_RE.finditer(attr_text)}


@dataclass(frozen=True)
class ContinuedElement:
    opening: re.Match[str]
    closing: re.Match[str]
    direction: str

    @property
    def name(self) -> str:
        return self.opening[2]


def continuation_boundaries(mdx: str) -> tuple[list[ContinuedElement], list[ContinuedElement], list[ContinuedElement]]:
    """Return the opening and closing continuation chains (outermost first)
    and all marked elements. Offsets refer to the original body."""
    if "cont=" not in mdx:
        return [], [], []
    body = COMMENT_RE.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), mdx)
    stack: list[re.Match[str]] = []
    marked: list[ContinuedElement] = []
    for tag in TAG_RE.finditer(body):
        if tag[4]:
            continue
        if not tag[1]:
            stack.append(tag)
        elif stack and stack[-1][2] == tag[2]:
            opening = stack.pop()
            direction = attrs(opening[3]).get("cont")
            if direction in ("prev", "next", "both"):
                marked.append(ContinuedElement(opening, tag, direction))
        else:
            return [], [], []
    if stack:
        return [], [], []

    head, tail = [], []
    offset = 0
    for span in sorted(marked, key=lambda s: s.opening.start()):
        if span.direction not in ("prev", "both") or body[offset:span.opening.start()].strip():
            break
        head.append(span)
        offset = span.opening.end()
    offset = len(body)
    for span in reversed(marked):
        if span.direction not in ("next", "both") or body[span.closing.end():offset].strip():
            break
        tail.append(span)
        offset = span.closing.start()
    return head, tail, marked


# --------------------------------------------------------------------------
# Tokens: Latin words only (lower-cased, accents and apostrophes removed).
# Arabic is checked separately.
# --------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_QUOTES_RE = re.compile(r"[’'`‘ʼ´“”\"]")


def tokens(text: str) -> list[str]:
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return _TOKEN_RE.findall(_QUOTES_RE.sub("", t))


_ESCAPE_RE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!<>|~])")


@dataclass
class Tok:
    text: str
    styled: bool          # inside Quran / Hadith / Person
    marker: bool          # produced by a PageMarker
    bold: bool
    role: Optional[str] = None   # "quran" / "hadith": innermost Quran or Hadith element


def mdx_tokens(mdx: str) -> list[Tok]:
    """Tokens of the visible text of an MDX body, each tagged with the
    component context it sits in."""
    body = COMMENT_RE.sub(" ", strip_frontmatter(mdx))
    out: list[Tok] = []
    stack: list[str] = []
    pos = 0

    def emit(text: str, marker: bool = False) -> None:
        # Undo Markdown escapes first: Daw\`ah must tokenise like the source's Daw`ah.
        text = _ESCAPE_RE.sub(r"\1", text).replace("&lt;", "<").replace("&amp;", "&")
        styled = any(t in BLUE_COMPONENTS for t in stack)
        role = next((t.lower() for t in reversed(stack) if t in ("Quran", "Hadith")), None)
        # bold: split on ** and alternate
        for i, chunk in enumerate(text.split("**")):
            for tk in tokens(chunk):
                out.append(Tok(tk, styled, marker, bold=(i % 2 == 1), role=role))

    for m in TAG_RE.finditer(body):
        emit(body[pos:m.start()])
        pos = m.end()
        closing, name, attr_text, selfclose = m.groups()
        if name == "PageMarker":
            a = attrs(attr_text)
            emit(f"Part No {a.get('part', '')} Page No {a.get('page', '')}", marker=True)
        elif selfclose:
            continue
        elif closing:
            if name in stack:
                while stack and stack.pop() != name:
                    pass
        else:
            stack.append(name)
    emit(body[pos:])
    return out


def page_markers(mdx: str) -> list[tuple[int, int]]:
    found = []
    for m in TAG_RE.finditer(strip_frontmatter(mdx)):
        if m.group(2) == "PageMarker":
            a = attrs(m.group(3))
            try:
                found.append((int(a.get("part", "")), int(a.get("page", ""))))
            except ValueError:
                found.append((-1, -1))
    return found


def headings(mdx: str) -> list[tuple[int, str]]:
    out = []
    for line in strip_frontmatter(mdx).splitlines():
        m = re.match(r"^(#{1,6})\s+(.*\S)\s*$", line)
        if m:
            out.append((len(m.group(1)), m.group(2)))
    return out


def escape_backticks(mdx: str) -> str:
    """The translators write the Arabic ʿayn as a backtick (Shari`ah,
    `Abdul-`Aziz). In Markdown, backtick pairs open inline code, swallowing
    text and even our tags, so escape every backtick outside tags."""
    parts, pos = [], 0
    for m in TAG_RE.finditer(mdx):
        parts.append(re.sub(r"(?<!\\)`", r"\\`", mdx[pos:m.start()]))
        parts.append(m.group(0))
        pos = m.end()
    parts.append(re.sub(r"(?<!\\)`", r"\\`", mdx[pos:]))
    return "".join(parts)


def clean_model_output(text: str) -> str:
    text = text.replace("<|close|>", "").strip()  # kimi leaks this end token
    fence = re.match(r"^```(?:mdx|markdown|md)?\s*\n(.*?)\n```$", text, re.S)
    if fence:
        text = fence.group(1).strip()
    return escape_backticks(FRONT_RE.sub("", text, count=1).strip())


# --------------------------------------------------------------------------
# Real MDX compiler
# --------------------------------------------------------------------------
class MdxCompiler:
    """Thread-safe wrapper around one `node check.mjs` process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._n = 0

    def _start(self) -> subprocess.Popen:
        if not (MDX_CHECKER.parent / "node_modules").exists():
            raise RuntimeError("Run `npm install` in tools/mdx-check first.")
        proc = subprocess.Popen(["node", str(MDX_CHECKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True, encoding="utf-8", bufsize=1)
        atexit.register(proc.kill)
        return proc

    def check(self, mdx: str) -> Optional[str]:
        """Returns None if the MDX compiles, else the compiler's error message."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = self._start()
            self._n += 1
            req = {"id": str(self._n), "mdx": mdx}
            assert self._proc.stdin and self._proc.stdout
            self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            resp = json.loads(self._proc.stdout.readline())
        return None if resp["ok"] else resp["error"]
