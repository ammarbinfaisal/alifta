"""
Everything we know about a PDF page *before* the LLM sees it.

A SourcePage carries the rendered image plus the page's words, each tagged
with its print style (plain / blue / green, bold) and its ROLE:

  The site wraps Qur'an and hadith in small coloured bracket images:
    light GREEN  brackets (≈ rgb 171,198,152) -> Qur'an
    light BLUE   brackets (≈ rgb 169,184,214) -> hadith
  An opening bracket bulges left in its middle rows, a closing one right.
  Words between an opening and closing bracket get role "quran"/"hadith".

  * text-layer volumes (01-10): words and their boxes come from the text
    layer; brackets are the inline images (exact).
  * scanned volumes (11-30): words come from tesseract word boxes, colour
    from the ink pixels in each box; brackets are found as connected
    components of bracket-coloured pixels.

The deterministic checks compare the LLM's MDX against these words, so
Qur'an vs hadith is verified, not taken on trust.
"""

from __future__ import annotations

import base64
import csv
import io
import re
import subprocess
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pymupdf
from scipy import ndimage

from .config import BLUE, CONTEXT_DPI, GREEN, NEXT_PREVIEW_FRACTION, OCR_DPI, RENDER_DPI

QURAN, HADITH = "quran", "hadith"
OPEN_GLYPH = {QURAN: "﴿", HADITH: "⟮"}
CLOSE_GLYPH = {QURAN: "﴾", HADITH: "⟯"}


@dataclass
class Word:
    text: str
    style: str = "plain"            # plain | blue | green
    bold: bool = False
    role: Optional[str] = None      # quran | hadith | None
    bbox: tuple = (0, 0, 0, 0)
    line: tuple = (0, 0)            # (block, line) id for layout


@dataclass
class Bracket:
    kind: str        # quran | hadith
    opening: bool
    bbox: tuple


@dataclass
class SourcePage:
    vol: int
    pdf_page: int
    kind: str                      # "text" (has text layer) | "scan"
    image_png: bytes
    words: list[Word] = field(default_factory=list)
    brackets: list[Bracket] = field(default_factory=list)
    annotated_text: Optional[str] = None   # text layer with style + bracket marks (text kind only)
    body_is_bold: bool = False             # page's base body font is bold (not emphasis)
    has_arabic: bool = False

    def image_data_url(self) -> str:
        return "data:image/png;base64," + base64.b64encode(self.image_png).decode()


def clean_text(s: str) -> str:
    # The PDF encodes a single printed Allah as an isolated alif plus the
    # Allah ligature. NFKC would expand the ligature after the redundant alif.
    s = s.replace("ﺍﷲ", "الله")
    # NFKC folds the remaining Arabic presentation forms back to letters.
    s = unicodedata.normalize("NFKC", s)
    # The PDFs encode real hyphens as soft hyphens (Ahl\xadul\xadSunnah).
    return s.replace("­", "-").replace(" ", " ")


# Arabic script, excluding the ornate parentheses U+FD3E/U+FD3F that we
# insert ourselves to mark Qur'an brackets in the annotated text layer.
ARABIC_RE = re.compile("[\u0600-\u06FF\u0750-\u077F\uFB50-\uFD3D\uFD40-\uFDFF\uFE70-\uFEFF]")


def _rgb(pix: pymupdf.Pixmap) -> np.ndarray:
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]


def content_rows(rgb: np.ndarray) -> np.ndarray:
    """True per row for page content; False for the green banner / dark footer
    bands (rows that are mostly non-white)."""
    nonwhite = (rgb.min(axis=2) < 200).mean(axis=1)
    return nonwhite < 0.5


# --------------------------------------------------------------------------
# Brackets
# --------------------------------------------------------------------------
def _bracket_mask(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels in the light green (Qur'an) / light blue (hadith) bracket colours.
    Body text blue (0,0,255) and marker green (0,128,0) have r≈0 and are excluded
    by requiring a light colour (r > 100)."""
    a = rgb.astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    light = (r > 100) & (a.min(axis=2) < 235)
    green = light & (g > r + 12) & (g > b + 25)
    blue = light & (b > r + 25) & (b > g + 12)
    return green, blue


def _is_opening(mask: np.ndarray) -> bool:
    """Opening brackets bulge LEFT in their middle rows."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return True
    h = mask.shape[0]
    mid = (ys >= h / 3) & (ys < 2 * h / 3)
    ends = ~mid
    if not mid.any() or not ends.any():
        return xs.mean() < (mask.shape[1] - 1) / 2
    return xs[mid].mean() < xs[ends].mean()


def _classify_bracket_image(pix: pymupdf.Pixmap) -> Optional[tuple[str, bool]]:
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.n < 3:
        return None
    rgb = _rgb(pix)
    green, blue = _bracket_mask(rgb)
    kind = QURAN if green.sum() > blue.sum() else HADITH
    mask = green if kind == QURAN else blue
    if mask.sum() < 4:
        return None
    return kind, _is_opening(mask)


def _text_layer_brackets(page: pymupdf.Page, doc: pymupdf.Document) -> list[Bracket]:
    out: list[Bracket] = []
    cache: dict[int, Optional[tuple[str, bool]]] = {}
    for info in page.get_image_info(xrefs=True):
        if info["width"] > 16 or info["height"] > 24 or not info["xref"]:
            continue
        xref = info["xref"]
        if xref not in cache:
            try:
                cache[xref] = _classify_bracket_image(pymupdf.Pixmap(doc, xref))
            except Exception:
                cache[xref] = None
        if cache[xref]:
            kind, opening = cache[xref]
            out.append(Bracket(kind, opening, tuple(info["bbox"])))
    return out


def _scan_brackets(rgb: np.ndarray, rows_ok: np.ndarray, scale: float) -> list[Bracket]:
    """Connected components of bracket-coloured pixels, in page coordinates."""
    out: list[Bracket] = []
    green, blue = _bracket_mask(rgb)
    for kind, mask in ((QURAN, green), (HADITH, blue)):
        mask = mask & rows_ok[:, None]
        labels, n = ndimage.label(ndimage.binary_dilation(mask, iterations=1))
        for i, sl in enumerate(ndimage.find_objects(labels), 1):
            if sl is None:
                continue
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            # A bracket is a narrow, upright glyph about one text line high.
            if not (10 * scale <= h <= 40 * scale and 2 * scale <= w <= 16 * scale and h > 1.5 * w):
                continue
            comp = (labels[sl] == i) & mask[sl]
            if comp.sum() < 8:
                continue
            out.append(Bracket(kind, _is_opening(comp), (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)))
    return out


def _place_brackets(words: list[Word], brackets: list[Bracket]) -> list[Word | Bracket]:
    """Interleave brackets into the word sequence by position: before the first
    word on the same visual line that starts at/after the bracket, else after
    the last word on that line, else before the next word below it."""
    placed: list[tuple[int, float, Bracket]] = []
    for br in brackets:
        bx0, by0, _, by1 = br.bbox
        cy = (by0 + by1) / 2
        same_line = [i for i, word in enumerate(words) if word.bbox[1] - 2 <= cy <= word.bbox[3] + 2]
        if same_line:
            pos = next((i for i in same_line if words[i].bbox[0] >= bx0 - 1), same_line[-1] + 1)
            line_top = words[same_line[0]].bbox[1]
        else:
            pos = next((i for i, word in enumerate(words) if word.bbox[1] >= by1), len(words))
            line_top = by0
        placed.append((pos, line_top, br))

    # A closing bracket and the next opening bracket can share a slot at the
    # end of a line. Use horizontal order even when their heights differ.
    placed.sort(key=lambda item: (item[0], item[1], item[2].bbox[0]))
    items: list[Word | Bracket] = []
    start = 0
    for pos, _, br in placed:
        items.extend(words[start:pos])
        items.append(br)
        start = pos
    items.extend(words[start:])
    return items


def _assign_roles(items: list[Word | Bracket]) -> None:
    first = next((it for it in items if isinstance(it, Bracket)), None)
    # A leading closing bracket terminates a span from the preceding page.
    inside = [first.kind] if first and not first.opening else []
    for it in items:
        if isinstance(it, Bracket):
            if it.opening:
                inside.append(it.kind)
            elif inside and inside[-1] == it.kind:
                inside.pop()
            else:
                inside.clear()
        else:
            it.role = inside[-1] if inside else None


# --------------------------------------------------------------------------
# Text-layer pages
# --------------------------------------------------------------------------
def _text_layer_words(page: pymupdf.Page) -> tuple[list[Word], bool]:
    words: list[Word] = []
    plain_chars = bold_plain_chars = 0
    for bno, block in enumerate(page.get_text("rawdict")["blocks"]):
        for lno, line in enumerate(block.get("lines", [])):
            for span in line["spans"]:
                c = span["color"]
                color = "blue" if c == BLUE else "green" if c == GREEN else "plain"
                bold = "Bold" in span["font"] or bool(span["flags"] & 16)
                cur, box = "", None
                chars = span["chars"]
                for i, ch in enumerate(chars + [{"c": " ", "bbox": None}]):
                    t = ch["c"]
                    if not t.strip():
                        # The PDFs use explicit spaces between words. MuPDF can
                        # infer an additional space inside a letter-spaced word.
                        if ch.get("synthetic") and 0 < i < len(chars) - 1:
                            continue
                        text = clean_text(cur).strip()
                        if text:
                            style = "plain" if color == "blue" and ("http" in text or "www." in text) else color
                            words.append(Word(text, style, bold, None, tuple(box), (bno, lno)))
                            if color == "plain":
                                plain_chars += len(text)
                                bold_plain_chars += len(text) if bold else 0
                        cur, box = "", None
                        continue
                    cur += t
                    bb = ch["bbox"]
                    box = list(bb) if box is None else [min(box[0], bb[0]), min(box[1], bb[1]),
                                                        max(box[2], bb[2]), max(box[3], bb[3])]
    body_is_bold = plain_chars > 200 and bold_plain_chars / plain_chars > 0.6
    return words, body_is_bold


def _annotate(items: list, body_is_bold: bool) -> str:
    """Text layer for the prompt: style runs marked, brackets as glyphs."""
    out: list[str] = []
    prev_line = None
    open_style: Optional[str] = None
    for it in items:
        if isinstance(it, Bracket):
            out.append(OPEN_GLYPH[it.kind] if it.opening else CLOSE_GLYPH[it.kind])
            continue
        if prev_line is not None and it.line != prev_line:
            if open_style:
                out.append(f"[[/{open_style}]]")
                open_style = None
            out.append("\n\n" if it.line[0] != prev_line[0] else "\n")
        prev_line = it.line
        style = it.style if it.style != "plain" else None
        if style != open_style:
            if open_style:
                out.append(f"[[/{open_style}]]")
            if style:
                out.append(f"[[{style}]]")
            open_style = style
        text = it.text
        if it.bold and not body_is_bold:
            text = f"**{text}**"
        out.append(text + " ")
    if open_style:
        out.append(f"[[/{open_style}]]")
    s = "".join(out)
    s = re.sub(r"\*\* \*\*", " ", s)       # merge adjacent bold words
    s = re.sub(r" +([\n\]])", r"\1", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


# --------------------------------------------------------------------------
# Scanned pages
# --------------------------------------------------------------------------
def _classify_ink(box: np.ndarray) -> Optional[str]:
    ink = box[box.astype(int).sum(axis=2) < 600]
    if len(ink) < 4:
        return None
    r, g, b = ink.mean(axis=0)
    if b > r + 50 and b > g + 30:
        return "blue"
    if g > r + 30 and g > b + 10:
        return "green"
    return "plain"


def _ocr_words(page: pymupdf.Page) -> tuple[list[Word], list[Bracket]]:
    pix = page.get_pixmap(dpi=OCR_DPI)
    rgb = _rgb(pix)
    rows_ok = content_rows(rgb)
    # eng+ara: the Arabic honorifics (صلى الله عليه وسلم) come out as Arabic
    # script instead of English-looking garbage ("plws ale alll").
    proc = subprocess.run(["tesseract", "stdin", "stdout", "-l", "eng+ara", "--psm", "3", "tsv"],
                          input=pix.tobytes("png"), capture_output=True, check=True)
    reader = csv.DictReader(io.StringIO(proc.stdout.decode("utf-8", "replace")),
                            delimiter="\t", quoting=csv.QUOTE_NONE)
    words: list[Word] = []
    for row in reader:
        text = (row.get("text") or "").strip()
        if not text or float(row.get("conf") or -1) < 0:
            continue
        x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
        if not rows_ok[min(y + h // 2, len(rows_ok) - 1)]:
            continue  # banner / footer band
        style = _classify_ink(rgb[y:y + h, x:x + w])
        if style is None:
            continue
        words.append(Word(clean_text(text), style, False, None, (x, y, x + w, y + h),
                          (int(row["block_num"]), int(row["par_num"]) * 1000 + int(row["line_num"]))))
    brackets = _scan_brackets(rgb, rows_ok, scale=OCR_DPI / 150)
    return words, brackets


def scan_has_arabic(words: list[Word]) -> bool:
    return sum(len(ARABIC_RE.findall(w.text)) for w in words) >= 4


# --------------------------------------------------------------------------
def load_page(doc: pymupdf.Document, vol: int, pdf_page: int) -> SourcePage:
    page = doc.load_page(pdf_page - 1)
    image_png = page.get_pixmap(dpi=RENDER_DPI).tobytes("png")
    if len(page.get_text().strip()) >= 50:
        words, body_bold = _text_layer_words(page)
        brackets = _text_layer_brackets(page, doc)
        items = _place_brackets(words, brackets)
        _assign_roles(items)
        annotated = _annotate(items, body_bold)
        return SourcePage(vol, pdf_page, "text", image_png, words, brackets, annotated, body_bold,
                          has_arabic=any(ARABIC_RE.search(w.text) for w in words))
    words, brackets = _ocr_words(page)
    items = _place_brackets(words, brackets)
    _assign_roles(items)
    return SourcePage(vol, pdf_page, "scan", image_png, words, brackets, None, False, scan_has_arabic(words))


def _png_part(png: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def prev_page_image(doc: pymupdf.Document, pdf_page: int) -> Optional[dict]:
    """The whole previous page as an image, for visual continuity (how the
    last verse/hadith/heading looked, bracket colours, markers)."""
    if pdf_page <= 1:
        return None
    return _png_part(doc.load_page(pdf_page - 2).get_pixmap(dpi=CONTEXT_DPI).tobytes("png"))


def next_page_preview(doc: pymupdf.Document, pdf_page: int) -> list[dict]:
    """The top of the next page, so the model can judge whether the last
    sentence/element of the current page continues: a cropped image for every
    page, plus the opening text when the page has a text layer."""
    if pdf_page >= len(doc):
        return []
    page = doc.load_page(pdf_page)  # 0-based index of the *next* page
    parts: list[dict] = []
    pix = page.get_pixmap(dpi=RENDER_DPI)
    rows_ok = content_rows(_rgb(pix))
    skip = int(len(rows_ok) * 0.02)
    top = int(np.argmax(rows_ok[skip:])) + skip
    bottom = min(pix.height, top + int(pix.height * NEXT_PREVIEW_FRACTION))
    clip = pymupdf.Rect(0, top * 72 / RENDER_DPI, page.rect.width, bottom * 72 / RENDER_DPI)
    parts.append(_png_part(page.get_pixmap(dpi=RENDER_DPI, clip=clip).tobytes("png")))
    text = page.get_text().strip()
    if len(text) >= 50:
        snippet = clean_text(" ".join(text.split()))[:700]
        parts.append({"type": "text", "text": f"<next_page_start>\n{snippet}\n</next_page_start>"})
    return parts
