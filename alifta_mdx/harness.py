"""
The agentic loop.

Per page (in order within a volume, so each page sees its predecessor):
    context  = previous page's verified MDX tail + running state
    mdx      = LLM(convert, image [+ text layer], context, next-page preview)
    issues   = deterministic checks(mdx, source words)
    while errors and attempts left:
        mdx    = LLM(repair, same inputs + mdx + issues)
        issues = checks(...)
    keep the best attempt -> SQLite + work/volNN/pages mirror
    rebuild mdx/volNN title tree (one file per smallest section)

Per volume, after all pages:
    cross-page checks (book-page marker continuity, article numbering,
    page-break pairs) -> implicated pages get one more repair round.

Everything is recorded in SQLite as it happens: Ctrl+C pauses (the page in
flight is redone later), and the next `run` resumes where it stopped.
"""

from __future__ import annotations

import fcntl
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pymupdf

from . import prompts
from .checks import Issue, errors, run_checks
from .config import DEFAULT_MAX_TOKENS, DEFAULT_MODEL, DEFAULT_REASONING, paths
from .judge import judge_issues, judge_page
from .llm import Usage, chat, make_client
from .mdx import MdxCompiler, clean_model_output, continuation_boundaries, headings, page_markers
from .sections import build_volume
from .source import SourcePage, load_page, next_page_preview, prev_page_image
from .state import State


@dataclass
class Options:
    model: str = DEFAULT_MODEL
    max_tokens: int = DEFAULT_MAX_TOKENS
    reasoning_effort: Optional[str] = DEFAULT_REASONING
    max_repairs: int = 3
    pages: Optional[str] = None
    force: bool = False
    retry_failed: bool = False
    volume_pass: bool = True


def volume_number(pdf: Path) -> int:
    m = re.search(r"en_(\d+)_", pdf.name)
    if not m:
        raise ValueError(f"can't read the volume number from {pdf.name}")
    return int(m.group(1))


def parse_range(spec: Optional[str], total: int) -> list[int]:
    if not spec:
        return list(range(1, total + 1))
    pages: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        pages.update(range(max(1, int(a)), min(total, int(b) if b else int(a)) + 1))
    return sorted(pages)


# --------------------------------------------------------------------------
# Running context (what the next page needs to know)
# --------------------------------------------------------------------------
_ART_NUM_RE = re.compile(r"^\s*(\d+)\s*[-.)–]")


@dataclass
class Running:
    book: Optional[str] = None
    article: Optional[str] = None
    article_number: Optional[int] = None
    last_marker: Optional[tuple[int, int]] = None
    prev_mdx: Optional[str] = None

    def update(self, mdx: str) -> None:
        for level, title in headings(mdx):
            if level == 1:
                self.book, self.article, self.article_number = title, None, None
            elif level == 2:
                self.article = title
                m = _ART_NUM_RE.match(title)
                if m:
                    self.article_number = int(m.group(1))
        markers = page_markers(mdx)
        if markers:
            self.last_marker = markers[-1]
        self.prev_mdx = mdx

    def context(self) -> dict:
        ctx: dict = {"book": self.book, "article": self.article, "article_number": self.article_number,
                     "last_marker": self.last_marker}
        if self.prev_mdx:
            ctx["prev_mdx"] = self.prev_mdx[-16000:]  # the whole previous page in practice
            _, tail, _ = continuation_boundaries(self.prev_mdx)
            ctx["open_elements"] = [span.name for span in tail]
            ctx["prev_ends_mid_sentence"] = bool(re.search(r"[A-Za-z,;]\s*$", self.prev_mdx))
        return ctx


def running_before(state: State, vol: int, p: int, lookback: int = 40) -> Running:
    r = Running()
    for q, mdx in state.page_mdx(vol):
        if p - lookback <= q < p:
            r.update(mdx)
    previous = state.page(vol, p - 1)
    if not previous or not previous["mdx"]:
        r.prev_mdx = None
    return r


# --------------------------------------------------------------------------
# One page: convert -> check -> repair loop
# --------------------------------------------------------------------------
@dataclass
class PageResult:
    mdx: str
    issues: list[Issue]
    metrics: dict
    attempts: int
    usage: Usage = field(default_factory=Usage)
    blank: bool = False

    @property
    def status(self) -> str:
        if (not self.mdx and not self.blank) or errors(self.issues):
            return "failed"
        return "warn" if self.issues else "ok"


def _score(issues: list[Issue]) -> tuple[int, int, int]:
    hard_errors = errors(issues)
    broken_mdx = sum(issue.code in {"syntax", "compile"} for issue in hard_errors)
    return broken_mdx, len(hard_errors), len(issues)


class PageWorker:
    def __init__(self, state: State, opts: Options, vol: int, pdf: Path, log) -> None:
        self.state, self.opts, self.vol, self.pdf, self.log = state, opts, vol, pdf, log
        self.client = make_client()
        self.compiler = MdxCompiler()
        self.dirs = paths()

    def mirror(self, p: int, mdx: str, status: str, kind: str) -> None:
        """Write the page's MDX to work/volNN/pages as soon as there is one."""
        path = self.dirs.work / f"vol{self.vol:02d}" / "pages" / f"page_{p:04d}.mdx"
        if not mdx:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(f"---\nvolume: {self.vol}\npdf_page: {p}\nsource: {kind}\nstatus: {status}\n---\n\n{mdx}\n",
                       encoding="utf-8")
        tmp.replace(path)

    def check_page(self, mdx: str, src: SourcePage, usage: Usage, *, blank: bool = False,
                   previous_mdx: str = "") -> tuple[list[Issue], dict]:
        issues, metrics = run_checks(mdx, src, self.compiler)
        if src.kind == "text" or errors(issues):
            return issues, metrics
        if blank and src.has_body_ink:
            return [Issue("blank_scan", "error", "The scan shows marks outside the website bands. "
                          "Read the current page again and preserve any title, marker, signature or sentence fragment.")], metrics
        if not mdx and not blank:
            return [Issue("llm", "error", "The response did not contain an MDX body or the blank-page marker.")], metrics
        report, judge_usage = judge_page(self.client, self.opts.model, src.image_data_url(), mdx,
                                         self.opts.reasoning_effort, previous_mdx=previous_mdx)
        usage.add(judge_usage)
        metrics["vision_judge"] = report
        issues += judge_issues(report)
        if blank and report["verdict"] == "minor":
            issues.append(Issue("vision_fidelity", "error", "The judge did not confirm the page was blank."))
        return issues, metrics

    def convert(self, src: SourcePage, ctx: dict, doc: pymupdf.Document, stage: str = "page",
                start_mdx: Optional[str] = None, extra_issues: Optional[list[Issue]] = None) -> PageResult:
        base = prompts.convert_messages(src, ctx, prev_page_image(doc, src.pdf_page),
                                        next_page_preview(doc, src.pdf_page))
        usage = Usage()
        previous_mdx = ctx.get("prev_mdx", "")
        conversion_calls = 0
        best: Optional[PageResult] = None
        if start_mdx is not None:
            issues, metrics = self.check_page(start_mdx, src, usage, previous_mdx=previous_mdx)
            best = PageResult(start_mdx, issues, metrics, 0)
            messages = prompts.repair_messages(
                base, start_mdx, [i.to_dict() for i in issues + (extra_issues or [])],
                note="Some problems were found by comparing with neighbouring pages; if the page really doesn't "
                     "contain what is described, leave that part as it is.")
        else:
            messages = base

        prev_errs: Optional[list[str]] = None
        for attempt in range(1, self.opts.max_repairs + 2):
            reply = chat(self.client, self.opts.model, messages, max_tokens=self.opts.max_tokens,
                         reasoning_effort=self.opts.reasoning_effort)
            conversion_calls += reply.usage.calls
            if reply.error or not reply.text.strip() or reply.finish_reason == "length":
                usage.add(reply.usage)
                why = reply.error or f"empty/truncated output (finish_reason={reply.finish_reason})"
                self.log(f"  p{src.pdf_page} attempt {attempt}: {why}")
                self.state.record_attempt(self.vol, src.pdf_page, stage, attempt, "", [], {}, reply.usage, error=why)
                if best is None:
                    best = PageResult("", [Issue("llm", "error", why)], {}, attempt)
                continue
            mdx = clean_model_output(reply.text)
            blank = src.kind == "scan" and mdx == prompts.BLANK_SCAN
            if blank:
                mdx = ""
            issues, metrics = self.check_page(mdx, src, reply.usage, blank=blank, previous_mdx=previous_mdx)
            usage.add(reply.usage)
            self.state.record_attempt(self.vol, src.pdf_page, stage, attempt, mdx, [i.to_dict() for i in issues],
                                      metrics, reply.usage)
            cand = PageResult(mdx, issues, metrics, attempt, blank=blank and not errors(issues))
            if best is None or (not best.mdx and not best.blank) or _score(cand.issues) <= _score(best.issues):
                best = cand
                if best.mdx:
                    self.mirror(src.pdf_page, best.mdx, "draft" if errors(issues) else cand.status, src.kind)
            errs = errors(issues)
            result = (f"vision={metrics.get('vision_judge', {}).get('verdict')}" if src.kind == "scan"
                      else f"recall={metrics.get('recall')} precision={metrics.get('precision')}")
            self.log(f"  p{src.pdf_page} attempt {attempt}: {len(errs)} error(s), {len(issues) - len(errs)} warning(s), "
                     f"{result}, "
                     f"{reply.usage.seconds:.0f}s, {reply.usage.reasoning_tokens} reasoning tokens")
            if not errs:
                break
            if any(issue.code == "vision_judge" for issue in errs):
                # An unavailable judge cannot tell the converter what to repair.
                break
            err_keys = sorted(f"{i.code}:{i.message}" for i in errs)
            if err_keys == prev_errs:
                # Stop when the same errors persist after a repair.
                self.log(f"  p{src.pdf_page}: same errors as the previous attempt, stopping repairs")
                break
            prev_errs = err_keys
            messages = prompts.repair_messages(base, prompts.BLANK_SCAN if blank else mdx, [i.to_dict() for i in issues])

        assert best is not None
        best.usage = usage
        best.attempts = conversion_calls or 1
        return best

    def save(self, src: SourcePage, res: PageResult, stage: str) -> None:
        self.state.save_page(self.vol, src.pdf_page, kind=src.kind, status=res.status, stage="blank" if res.blank else stage,
                             attempts=res.attempts, mdx=res.mdx, issues=[i.to_dict() for i in res.issues],
                             metrics=res.metrics, usage=res.usage, model=self.opts.model)
        if res.mdx or res.blank:
            self.mirror(src.pdf_page, res.mdx, res.status, src.kind)


# --------------------------------------------------------------------------
# Volume-level checks: things no single page can see
# --------------------------------------------------------------------------
def _contiguous(pages: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for p in pages:
        if runs and p == runs[-1][-1] + 1:
            runs[-1].append(p)
        else:
            runs.append([p])
    return runs


def volume_issues(vol: int, page_mdx: list[tuple[int, str]]) -> dict[int, list[Issue]]:
    found: dict[int, list[Issue]] = {}
    mdx_by_page = dict(page_mdx)

    def flag(p: int, issue: Issue) -> None:
        found.setdefault(p, []).append(issue)

    # Only compare pages within contiguous runs: a gap in conversion isn't a gap in the book.
    for run in _contiguous(sorted(mdx_by_page)):
        seq = [(p, bp) for p in run for part, bp in page_markers(mdx_by_page[p]) if part == vol]
        for (pa, a), (pb, b) in zip(seq, seq[1:]):
            if b == a + 1:
                continue
            if b <= a:
                msg = (f"Book-page markers go backwards or repeat: Page {a} (PDF page {pa}) is followed by Page {b} "
                       f"(PDF page {pb}). Re-read the green markers.")
            else:
                missing = ", ".join(str(n) for n in range(a + 1, min(b, a + 6)))
                msg = (f"Book page(s) {missing} are missing between the marker for Page {a} (PDF page {pa}) and Page {b} "
                       f"(PDF page {pb}). Check whether this page has a green '(Part No. {vol}; Page No. …)' marker "
                       f"that was missed or misread.")
            for p in sorted({pa, pb}):
                flag(p, Issue("volume_markers", "warn", msg))

        arts = [(p, int(m.group(1)), t) for p in run for lvl, t in headings(mdx_by_page[p])
                if lvl == 2 and (m := _ART_NUM_RE.match(t))]
        for (pa, a, ta), (pb, b, tb) in zip(arts, arts[1:]):
            if b == a + 1 or b == 1:  # numbering restarts in a new book
                continue
            msg = (f'Article numbers jump from {a} ("{ta[:50]}", PDF page {pa}) to {b} ("{tb[:50]}", PDF page {pb}). '
                   "Check whether this page has an article title (bold, centred) that should be a ## heading, or a misread number.")
            for p in range(pa, pb + 1):
                flag(p, Issue("volume_articles", "warn", msg))

        boundaries = {p: continuation_boundaries(mdx_by_page[p])[:2] for p in run}
        for pa, pb in zip(run, run[1:]):
            tail = [f"<{span.name}>" for span in boundaries[pa][1]]
            head = [f"<{span.name}>" for span in boundaries[pb][0]]
            if tail and head != tail:
                wrappers = " then ".join(tail)
                flag(pa, Issue("volume_cont", "warn", f'This page ends inside {wrappers}, but the next page has a different continuation. Check the wrappers at the page break.'))
                flag(pb, Issue("volume_cont", "warn", f'The previous page ends inside {wrappers}, outermost first. Mark each wrapper that continues here with cont="prev".'))
            elif head and head != tail:
                wrappers = " then ".join(head)
                flag(pb, Issue("volume_cont", "warn", f'This page starts inside {wrappers}, but the previous page does not end in a continuation. Check the wrappers at the page break.'))
    return found


# --------------------------------------------------------------------------
# Output tree
# --------------------------------------------------------------------------
def rebuild_tree(state: State, vol: int, pdf: str) -> dict:
    """Regroup the volume's pages into mdx/volNN. Locked: trial jobs may run
    several page windows of one volume at once."""
    d = paths()
    lock_path = d.work / f"vol{vol:02d}" / ".tree.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stored = state.page_mdx(vol)
        return build_volume(vol, [mdx for _, mdx in stored], d.mdx / f"vol{vol:02d}", pdf,
                            page_numbers=[p for p, _ in stored])


# --------------------------------------------------------------------------
# Volume runner (one process per volume, or per page window in trials)
# --------------------------------------------------------------------------
def run_volume(pdf: str, opts: Options) -> dict:
    pdf_path = Path(pdf)
    vol = volume_number(pdf_path)
    state = State()
    doc = pymupdf.open(pdf_path)
    state.upsert_volume(vol, str(pdf_path), len(doc))
    tag = f"[vol{vol:02d}{(' ' + opts.pages) if opts.pages else ''}]"

    def log(msg: str) -> None:
        print(f"{tag} {msg}", flush=True)

    worker = PageWorker(state, opts, vol, pdf_path, log)
    pages = parse_range(opts.pages, len(doc))
    counts = {"ok": 0, "warn": 0, "failed": 0, "skipped": 0}
    state.set_volume(vol, "running")
    current: Optional[int] = None
    try:
        previous_page = None
        for p in pages:
            if state.paused():
                log("pause flag set: stopping before page %d" % p)
                state.set_volume(vol, "paused")
                return {"volume": vol, "paused": True, **counts}
            if previous_page != p - 1:
                running = running_before(state, vol, p)
            previous_page = p
            row = state.page(vol, p)
            done = row and (row["mdx"] or row["stage"] == "blank") and (
                row["status"] in ("ok", "warn") or (row["status"] == "failed" and not opts.retry_failed))
            if done and not opts.force:
                if row["mdx"]:
                    running.update(row["mdx"])
                else:
                    running.prev_mdx = None
                counts["skipped"] += 1
                continue
            current = p
            src = load_page(doc, vol, p)
            if src.is_blank:
                worker.save(src, PageResult("", [], {"src_tokens": 0}, 0, blank=True), stage="page")
                counts["ok"] += 1
                log(f"page {p}: blank, skipped")
                running.prev_mdx = None
                current = None
                if row and row["mdx"]:
                    rebuild_tree(state, vol, pdf)
                continue
            state.mark_in_progress(vol, p, src.kind, opts.model)
            log(f"page {p}/{len(doc)} ({src.kind})")
            res = worker.convert(src, running.context(), doc)
            worker.save(src, res, stage="page")
            current = None
            counts[res.status] += 1
            log(f"page {p}: {res.status.upper()} after {res.attempts} attempt(s), "
                f"{res.usage.prompt_tokens + res.usage.completion_tokens:,} tokens, {res.usage.seconds:.0f}s")
            if res.mdx:
                running.update(res.mdx)
            else:
                running.prev_mdx = None
            rebuild_tree(state, vol, pdf)

        if opts.volume_pass:
            selected = set(pages)
            vissues = volume_issues(vol, [(q, m) for q, m in state.page_mdx(vol) if q in selected])
            targets = [q for q in sorted(vissues) if (r := state.page(vol, q)) and not r["volume_repaired"]]
            if targets:
                log(f"volume pass: {len(targets)} page(s) implicated by cross-page checks")
            for i, q in enumerate(targets, 1):
                if state.paused():
                    state.set_volume(vol, "paused")
                    return {"volume": vol, "paused": True, **counts}
                # Every page is saved by now, so without this the volume looks idle
                # ("running", n/n, 0 busy) while its slot is busy with these repairs.
                state.set_volume(vol, "vol-pass", note=f"{i}/{len(targets)} p{q}")
                current = q
                src = load_page(doc, vol, q)
                old = state.page(vol, q)["mdx"] or ""
                res = worker.convert(src, running_before(state, vol, q).context(), doc,
                                     stage="volume", start_mdx=old, extra_issues=vissues[q])
                old_issues, _ = run_checks(old, src, worker.compiler)
                # Cross-page issues are advisory: keep the repair only if the page's own checks didn't get worse.
                if res.mdx and res.mdx != old and len(errors(res.issues)) <= len(errors(old_issues)):
                    worker.save(src, res, stage="volume")
                    log(f"page {q}: volume repair accepted ({res.status})")
                state.set_page_fields(vol, q, volume_repaired=1)
                current = None
            rebuild_tree(state, vol, pdf)

        state.set_volume(vol, "done" if not opts.pages else "running", note=json.dumps(counts))
        log(f"finished: {counts}")
        return {"volume": vol, **counts}
    except KeyboardInterrupt:
        # Ctrl+C = pause. The page in flight stays in_progress and is redone on resume.
        state.set_volume(vol, "paused", note=f"interrupted at page {current}")
        log(f"paused (Ctrl+C) at page {current}; run again to resume")
        return {"volume": vol, "paused": True, **counts}
