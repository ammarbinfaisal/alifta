"""
Deterministic per-page checks. Each returns Issues; any issue with
severity "error" sends the page back to the LLM for repair, with the issue
messages as concrete instructions. Warnings are recorded and make the page
more likely to be picked for verification.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Optional

from .config import CHROME_PHRASES, COMPONENTS, SELF_CLOSING, THRESHOLDS
from .mdx import (COMMENT_RE, TAG_RE, MdxCompiler, attrs, continuation_boundaries, mdx_tokens, page_markers,
                  strip_frontmatter, tokens)
from .source import ARABIC_RE, SourcePage


@dataclass
class Issue:
    code: str
    severity: str  # error | warn
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def errors(issues: list[Issue]) -> list[Issue]:
    return [i for i in issues if i.severity == "error"]


# --------------------------------------------------------------------------
# 1. Syntax: our vocabulary, balanced tags, MDX-unsafe characters
# --------------------------------------------------------------------------
def check_syntax(mdx: str) -> list[Issue]:
    out: list[Issue] = []
    if "<!--" in mdx:
        out.append(Issue("syntax", "error", "HTML comments (<!-- -->) are not valid MDX; remove them."))
    body = COMMENT_RE.sub("", mdx)
    stack: list[str] = []
    pos = 0
    for m in TAG_RE.finditer(body):
        gap = body[pos:m.start()]
        if "<" in gap:
            out.append(Issue("syntax", "error", f"Stray '<' in text near {gap[gap.index('<'):][:40]!r}; write it as &lt;."))
        pos = m.end()
        closing, name, attr_text, selfclose = m.groups()
        if name not in COMPONENTS:
            out.append(Issue("syntax", "error", f"Unknown component <{name}>; use only: {', '.join(COMPONENTS)}."))
            continue
        for a in attrs(attr_text):
            if a not in COMPONENTS[name]:
                out.append(Issue("syntax", "error", f"Attribute '{a}' is not allowed on <{name}>."))
        if name == "PageMarker":
            a = attrs(attr_text)
            if not (a.get("part", "").isdigit() and a.get("page", "").isdigit()):
                out.append(Issue("syntax", "error", f"PageMarker needs numeric part and page: {m.group(0)}"))
        cont = attrs(attr_text).get("cont")
        if cont is not None and cont not in {"prev", "next", "both"}:
            out.append(Issue("syntax", "error", f'cont must be "prev", "next" or "both", got "{cont}".'))
        if selfclose:
            if name not in SELF_CLOSING:
                out.append(Issue("syntax", "error", f"<{name} /> must wrap text, not be self-closing."))
            continue
        if name in SELF_CLOSING:
            out.append(Issue("syntax", "error", f"<{name}> must be self-closing: <{name} ... />."))
            continue
        if closing:
            if stack and stack[-1] == name:
                stack.pop()
            else:
                out.append(Issue("syntax", "error", f"</{name}> does not match the open element (open: {stack or 'none'})."))
                if name in stack:
                    while stack and stack.pop() != name:
                        pass
        else:
            stack.append(name)
    tail = body[pos:]
    if "<" in tail:
        out.append(Issue("syntax", "error", f"Stray '<' in text near {tail[tail.index('<'):][:40]!r}; write it as &lt;."))
    if stack:
        out.append(Issue("syntax", "error", f"Unclosed element(s): {stack}."))
    text_only = TAG_RE.sub("", body).replace("\\{", "").replace("\\}", "")
    if "{" in text_only or "}" in text_only:
        out.append(Issue("syntax", "error", "Unescaped { or } in text; write \\{ and \\}."))
    for line in body.splitlines():
        if re.match(r"^#{1,6}\s+\*\*.*\*\*\s*$", line):
            out.append(Issue("syntax", "error", f"Don't wrap headings in bold: {line[:60]!r}"))
    return out


def check_compile(mdx: str, compiler: MdxCompiler) -> list[Issue]:
    err = compiler.check(mdx)
    return [Issue("compile", "error", f"MDX compiler error: {err}")] if err else []


# --------------------------------------------------------------------------
# 2. Fidelity: every source word present, nothing invented, styles preserved
# --------------------------------------------------------------------------
def _runs(flags: list[bool], words: list[str], min_len: int) -> list[str]:
    """Snippets of consecutive True flags at least min_len long."""
    snippets, start = [], None
    for i, f in enumerate(flags + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start >= min_len:
                snippets.append(" ".join(words[start:i]))
            start = None
    return snippets


TINY_PAGE = 40  # tokens: below this, judge fidelity by absolute word counts


_NAME_PARTICLES = {"ibn", "bin", "bint", "abu", "umm", "al", "ul", "ad", "adh", "ar", "as", "ash", "at", "az", "an",
                   "and"}
_NOT_NAMES = {"allah", "he", "him", "his", "exalted", "glorified", "praised", "the", "a", "i", "it", "this", "these",
              "therefore", "however", "likewise", "furthermore", "moreover", "besides", "thus", "then", "also", "until",
              "both", "verily", "may", "finally", "related", "muslims", "saying"}


def check_fidelity(mdx: str, src: SourcePage) -> tuple[list[Issue], dict]:
    th = THRESHOLDS
    src_toks: list[str] = []
    src_style: list[str] = []
    for w in src.words:
        for t in tokens(w.text):
            src_toks.append(t)
            src_style.append(w.style)
    # Drop chrome phrases if the extractor let any through.
    chrome = {tuple(tokens(p)) for p in CHROME_PHRASES}
    out = [t for t in mdx_tokens(mdx)]
    out_toks = [t.text for t in out]

    metrics: dict = {"src_tokens": len(src_toks), "out_tokens": len(out_toks)}
    if not src_toks:
        return [], metrics
    if not out_toks:
        return [Issue("fidelity", "error", "Output has no text but the page does.")], metrics

    sm = SequenceMatcher(None, src_toks, out_toks, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())

    # Text-layer order is not always reading order: two-column poetry is stored
    # column by column, or all stanzas together while the page interleaves
    # prose. An unmatched run whose pieces (4+ words) sit at unused positions on
    # the other side was moved, not lost. Positions are consumed, so a dropped
    # repeat of a line printed twice is still missing.
    used_src = {blk.a + k for blk in sm.get_matching_blocks() for k in range(blk.size)}
    used_out = {blk.b + k for blk in sm.get_matching_blocks() for k in range(blk.size)}

    def cover(run: list[str], hay: list[str], used: set[int]) -> list[bool]:
        """Per word of run: True if it lies in a 4+ word piece found unused in hay."""
        got = [False] * len(run)
        i = 0
        while i < len(run):
            best_k, best_n = -1, 0
            for k in range(len(hay)):
                n = 0
                while i + n < len(run) and k + n < len(hay) and k + n not in used and hay[k + n] == run[i + n]:
                    n += 1
                if n > best_n:
                    best_k, best_n = k, n
            if best_n >= 4:
                used.update(range(best_k, best_k + best_n))
                got[i:i + best_n] = [True] * best_n
                i += best_n
            else:
                i += 1
        return got

    issues: list[Issue] = []
    missing, extra = [], []          # runs of 4+ words
    small_missing, small_extra = [], []  # single words / short runs, with context
    moved = 0
    real_missing = real_extra = 0  # unmatched words longer than one letter
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        a_run, b_run = src_toks[i1:i2], out_toks[j1:j2]
        if op in ("delete", "replace") and len(a_run) >= 4:
            got = cover(a_run, out_toks, used_out)
            moved += sum(got)
            left = [w for w, g in zip(a_run, got) if not g]
            if left and tuple(a_run) not in chrome:
                missing.append(" ".join(left[:25]))
                real_missing += sum(len(x) > 1 for x in left)
        elif a_run and op in ("delete", "replace"):
            real_missing += sum(len(x) > 1 for x in a_run)
            ctx = " ".join(src_toks[max(0, i1 - 3):i1])
            small_missing.append(f"{' '.join(a_run)} (after: …{ctx})" if b_run == [] else
                                 f"{' '.join(a_run)} → you wrote: {' '.join(b_run)} (after: …{ctx})")
        if op in ("insert", "replace") and len(b_run) >= 4:
            got = cover(b_run, src_toks, used_src)
            left = [w for w, g in zip(b_run, got) if not g]
            if left:
                extra.append(" ".join(left[:25]))
                real_extra += sum(len(x) > 1 for x in left)
        elif b_run and op in ("insert", "replace"):
            real_extra += sum(len(x) > 1 for x in b_run)
            ctx = " ".join(out_toks[max(0, j1 - 3):j1])
            small_extra.append(f"{' '.join(b_run)} (after: …{ctx})" if op == "insert" else
                               f"{' '.join(b_run)} instead of: {' '.join(a_run)} (after: …{ctx})")
    recall = min(1.0, (matched + moved) / len(src_toks))
    precision = min(1.0, (matched + moved) / len(out_toks))
    metrics.update(recall=round(recall, 4), precision=round(precision, 4), moved_tokens=moved)

    tiny = len(src_toks) < TINY_PAGE
    metrics.update(real_missing=real_missing, real_extra=real_extra)
    for kind, value, err_t, warn_t, runs, small, verb, real in (
        ("recall", recall, th["recall_error"], th["recall_warn"], missing, small_missing, "missing from your output", real_missing),
        ("precision", precision, th["precision_error"], th["precision_warn"], extra, small_extra, "in your output but not on the page", real_extra),
    ):
        if value < warn_t:
            sev = "error" if value < err_t else "warn"
            if tiny and sev == "error" and real < 2:
                sev = "warn"  # one stray word on a near-empty page is not a fidelity failure
            if tiny and real == 0:
                continue
            detail = "; ".join(f'"{r}"' for r in (runs + small)[:10]) or "(word-order differences only)"
            issues.append(Issue(f"fidelity_{kind}", sev,
                                f"Compared with the PDF text layer, {100 * (1 - value):.1f}% of words are {verb}. Word runs: {detail}"))

    # Role agreement on aligned words. Roles come from the page's coloured
    # bracket images (green = Qur'an, blue = hadith), so they are reliable.
    src_role: list[Optional[str]] = []
    for w in src.words:
        src_role += [w.role] * len(tokens(w.text))
    want_q, want_h, wrong_in = ([False] * len(src_toks) for _ in range(3))
    blue_untagged = [False] * len(src_toks)
    swapped: list[str] = []
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            s_i, o_i = blk.a + k, blk.b + k
            have, want = out[o_i].role, src_role[s_i]
            if want == "quran" and have != "quran":
                want_q[s_i] = True
            elif want == "hadith" and have != "hadith":
                want_h[s_i] = True
            elif want is None and have is not None:
                wrong_in[s_i] = True
            if want is None and src_style[s_i] == "blue" and not out[o_i].styled:
                blue_untagged[s_i] = True
    metrics.update(quran_tokens=src_role.count("quran"), hadith_tokens=src_role.count("hadith"),
                   role_errors=sum(want_q) + sum(want_h) + sum(wrong_in), brackets=len(src.brackets))
    run = th["role_run"]
    for flags, msg in (
        (want_q, "is Qur'an (inside the page's GREEN ﴿ ﴾ brackets) but is not inside <Quran>"),
        (want_h, "is hadith (inside the page's BLUE ⟮ ⟯ brackets) but is not inside <Hadith>"),
        (wrong_in, "is NOT inside any Qur'an/hadith brackets on the page, but you put it inside <Quran> or <Hadith>"),
    ):
        runs = _runs(flags, src_toks, run)
        if runs:
            issues.append(Issue("role", "error", f"This text {msg}: " + "; ".join(f'"{r}"' for r in runs[:6])))
    # Blue text outside brackets is usually a highlighted name -> <Person>, but
    # the site also prints some ordinary paragraphs in blue: warn only.
    # A short blue run counts only if it reads as a name: every lowercase word
    # is a name particle, and some capitalised word is not a common word. The
    # site also prints connectives between adjacent verses ("…) and: (…") and
    # introductory phrases ("Allah (Exalted be He) also says") in blue.
    capital: list[bool] = []
    for w in src.words:
        first = next((ch for ch in w.text if ch.isalpha()), "")
        capital += [first.isupper()] * len(tokens(w.text))
    short, start = [], None
    for i, flag in enumerate(blue_untagged + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            idx = range(start, i)
            if len(idx) <= 8 and all(capital[k] or src_toks[k] in _NAME_PARTICLES for k in idx) and any(
                    capital[k] and src_toks[k] not in _NOT_NAMES | _NAME_PARTICLES for k in idx):
                short.append(" ".join(src_toks[start:i]))
            start = None
    if short:
        issues.append(Issue("person", "warn", "Blue text outside brackets, usually a highlighted name that belongs in "
                                              "<Person>: " + "; ".join(f'"{r}"' for r in short[:6])))

    # Body-bold pages: bold is the base font there, not emphasis.
    if src.body_is_bold and out_toks:
        bold_share = sum(t.bold for t in out) / len(out)
        if bold_share > 0.5:
            issues.append(Issue("bold", "error",
                                "The body text of this page is set in a bold font as its BASE style; that is not "
                                "emphasis. Remove ** from ordinary paragraphs (keep it only for labels such as Q:/A: "
                                "or text that is bolder than its surroundings)."))
    return issues, metrics


# --------------------------------------------------------------------------
# 3. Page markers
# --------------------------------------------------------------------------
_MARKER_RE = re.compile(r"part\s*no\.?\s*:?\s*(\d+)\D{0,12}?page\s*no\.?\s*:?\s*(\d+)", re.I)


def source_markers(src: SourcePage) -> list[tuple[int, int]]:
    green = " ".join(w.text for w in src.words if w.style == "green")
    return [(int(a), int(b)) for a, b in _MARKER_RE.findall(green)]


def check_markers(mdx: str, src: SourcePage) -> list[Issue]:
    got = page_markers(mdx)
    issues: list[Issue] = []
    bad_part = [m for m in got if m[0] != src.vol]
    if bad_part:
        issues.append(Issue("markers", "error", f"PageMarker part should be {src.vol} (this is volume {src.vol}): {bad_part}"))
    if src.kind == "text":
        want = source_markers(src)
        if want != got:
            issues.append(Issue("markers", "error",
                                f"The green page markers on this page are {fmt(want)} (in this order) but you emitted {fmt(got)}."))
    elif any(b <= a for a, b in zip(got, got[1:])):
        issues.append(Issue("markers", "warn", "Book-page markers repeat or go backwards on this page. "
                            "Compare their order with the image."))
    return issues


def fmt(markers: list[tuple[int, int]]) -> str:
    return "[" + ", ".join(f"Part {a} Page {b}" for a, b in markers) + "]" if markers else "none"


# --------------------------------------------------------------------------
# 4. Hygiene: chrome, Arabic outside <Arabic>, page-break flags
# --------------------------------------------------------------------------
_ARABIC_RUN_RE = re.compile(ARABIC_RE.pattern + "+")


def check_hygiene(mdx: str, src: SourcePage) -> list[Issue]:
    issues: list[Issue] = []
    flat = " ".join(re.sub(r"[*#]", " ", mdx).split()).lower()
    for phrase in CHROME_PHRASES:
        if phrase.lower() in flat:
            issues.append(Issue("chrome", "error", f"Remove the website banner/footer text: '{phrase}'."))

    outside = re.sub(r"<Arabic>.*?</Arabic>", "", mdx, flags=re.S)
    stray = ARABIC_RE.findall(outside)
    if stray:
        issues.append(Issue("arabic", "error", f"Arabic script must be wrapped in <Arabic>…</Arabic> (found {''.join(stray)[:30]!r})."))
    if src.kind == "text":
        want = Counter(run for word in src.words for run in _ARABIC_RUN_RE.findall(word.text))
        got = Counter(_ARABIC_RUN_RE.findall(TAG_RE.sub(" ", mdx)))
        if want != got:
            missing = "، ".join(f"{word} ×{count}" for word, count in (want - got).most_common(6))
            extra = "، ".join(f"{word} ×{count}" for word, count in (got - want).most_common(6))
            issues.append(Issue("arabic", "error", "Copy Arabic exactly from the normalized PDF text layer. "
                                f"Missing: {missing or 'none'}. Extra: {extra or 'none'}."))

    head, tail, marked = continuation_boundaries(mdx)
    for span in marked:
        label = f'<{span.name} cont="{span.direction}">'
        if span.direction in ("prev", "both") and span not in head:
            issues.append(Issue("cont", "error", f"{label} must start at the page edge, inside any continuing wrappers."))
        if span.direction in ("next", "both") and span not in tail:
            issues.append(Issue("cont", "error", f"{label} must end at the page edge, inside any continuing wrappers."))
    return issues


# --------------------------------------------------------------------------
def run_checks(mdx: str, src: SourcePage, compiler: Optional[MdxCompiler]) -> tuple[list[Issue], dict]:
    mdx = strip_frontmatter(mdx)
    issues = check_syntax(mdx)
    if compiler and not errors(issues):
        issues += check_compile(mdx, compiler)
    metrics: dict = {}
    if src.kind == "text":
        fidelity, metrics = check_fidelity(mdx, src)
        issues += fidelity
    issues += check_markers(mdx, src)
    issues += check_hygiene(mdx, src)
    return issues, metrics
