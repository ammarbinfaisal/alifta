"""
PDF -> MDX harness for the Majmoo' al-Fatawa volumes.

  python -m alifta_mdx run pdfs/*.pdf              convert, 2 volumes at a time; Ctrl+C pauses,
                                                   running it again resumes
  python -m alifta_mdx trial --windows 45          45 random 3-page windows into trial/ (pre-deploy test)
  python -m alifta_mdx status                      progress, failures, token use
  python -m alifta_mdx pause                       ask running workers to stop after their current page
  python -m alifta_mdx verify --sample 40          random-sample audit: LLM judge + review page
  python -m alifta_mdx check [VOL ...]             re-run deterministic checks on stored output (no LLM)
  python -m alifta_mdx rebuild [VOL ...]           regenerate the mdx/ title tree from stored pages
  python -m alifta_mdx quran-refs --quran-app DIR  match <Quran> passages to verses (writes web/data/quran-refs.json)

Set ALIFTA_WORKDIR=trial to point status/verify/check at the trial run.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path

from .config import DEFAULT_MAX_TOKENS, DEFAULT_MODEL, DEFAULT_REASONING, paths


def _options(args: argparse.Namespace, pages=None):
    from .harness import Options
    return Options(model=args.model, max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort,
                   max_repairs=args.max_repairs, pages=pages, force=args.force,
                   retry_failed=args.retry_failed, volume_pass=not args.no_volume_pass)


def _die_with_parent(parent_pid: int) -> None:
    """Pool-worker initializer: exit if the main process goes away (killed,
    SSH dropped), instead of running on unseen as an orphan. The page in
    flight stays in_progress and is redone on resume."""
    import threading
    import time

    def watch() -> None:
        while True:
            if os.getppid() != parent_pid:
                os._exit(1)
            time.sleep(2)

    threading.Thread(target=watch, daemon=True).start()


def _run_jobs(jobs: list[tuple[str, object]], parallel: int) -> bool:
    """Run (pdf, Options) jobs, `parallel` at a time; a new job starts as soon
    as one finishes. Ctrl+C pauses everything; the next run resumes."""
    from .harness import run_volume
    from .state import State

    state = State()
    with closing(state.db):
        state.set_flag("pause", None)  # a fresh run clears an earlier `pause`

    # Each worker opens its own SQLite connection without inheriting the
    # parent's SQLite or WAL handles on systems where the default is fork.
    pool = ProcessPoolExecutor(max_workers=max(1, min(parallel, len(jobs))),
                               mp_context=get_context("spawn"),
                               initializer=_die_with_parent, initargs=(os.getpid(),))
    had_crashes = False
    try:
        futs = {pool.submit(run_volume, pdf, opts): pdf for pdf, opts in jobs}
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as e:  # one bad volume shouldn't stop the others
                had_crashes = True
                print(f"[{Path(futs[fut]).name}] crashed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        pool.shutdown()
    except KeyboardInterrupt:
        print("\nPaused. Work so far is saved; run the same command again to resume.", flush=True)
        pool.shutdown(wait=True, cancel_futures=True)
        sys.exit(130)
    return had_crashes


def cmd_run(args: argparse.Namespace) -> None:
    from .harness import volume_number
    pdfs = sorted((str(p) for p in args.pdfs), key=lambda p: volume_number(Path(p)))
    had_crashes = _run_jobs([(pdf, _options(args, args.pages)) for pdf in pdfs], args.parallel)
    cmd_status(args)
    if had_crashes:
        sys.exit(1)


def cmd_trial(args: argparse.Namespace) -> None:
    """Pre-deploy test: random windows of consecutive pages from all volumes."""
    import pymupdf

    from .harness import volume_number
    os.environ["ALIFTA_WORKDIR"] = args.workdir
    rng = random.Random(args.seed)
    pdfs = sorted(args.pdfs, key=volume_number)
    sizes = {str(p): len(pymupdf.open(p)) for p in pdfs}
    # Every volume at least once, then random volumes; skip the cover page.
    order = [str(p) for p in pdfs] + [str(rng.choice(pdfs)) for _ in range(max(0, args.windows - len(pdfs)))]
    order = order[:args.windows]
    jobs, taken = [], {}
    for pdf in order:
        for _ in range(50):
            start = rng.randint(2, sizes[pdf] - args.size + 1)
            span = set(range(start, start + args.size))
            if not any(span & s for s in taken.get(pdf, [])):
                taken.setdefault(pdf, []).append(span)
                jobs.append((pdf, _options(args, f"{start}-{start + args.size - 1}")))
                break
    print(f"trial: {len(jobs)} windows of {args.size} pages -> {paths().work}", flush=True)
    for pdf, o in jobs:
        print(f"  vol{volume_number(Path(pdf)):02d} pages {o.pages}")
    had_crashes = _run_jobs(jobs, args.parallel)
    cmd_status(args)
    if had_crashes:
        sys.exit(1)


def cmd_status(_args: argparse.Namespace) -> None:
    from .state import State
    st = State()
    vols = {r["vol"]: r for r in st.db.execute("SELECT * FROM volumes ORDER BY vol")}
    rows = st.db.execute(
        "SELECT vol, status, COUNT(*) n, SUM(prompt_tokens) pt, SUM(completion_tokens) ct, SUM(seconds) s, "
        "SUM(attempts) a FROM pages GROUP BY vol, status").fetchall()
    agg: dict[int, Counter] = {}
    for r in rows:
        c = agg.setdefault(r["vol"], Counter())
        c[r["status"]] += r["n"]
        c["tokens"] += (r["pt"] or 0) + (r["ct"] or 0)
        c["seconds"] += r["s"] or 0
        c["attempts"] += r["a"] or 0
    codes: dict[int, Counter] = {}
    for r in st.db.execute("SELECT vol, issues FROM pages WHERE issues IS NOT NULL"):
        codes.setdefault(r["vol"], Counter()).update(i["code"] for i in json.loads(r["issues"]))
    print(f"{'vol':>3} {'state':8} {'pages':>9} {'ok':>5} {'warn':>5} {'fail':>5} {'busy':>4} {'tok/page':>9} {'s/page':>6}  top issues")
    tot = Counter()
    for v in sorted(set(vols) | set(agg)):
        c = agg.get(v, Counter())
        done = c["ok"] + c["warn"] + c["failed"]
        tot.update(c)
        total = vols[v]["total_pages"] if v in vols else "?"
        top = ", ".join(f"{k}:{n}" for k, n in codes.get(v, Counter()).most_common(3))
        vpass = v in vols and vols[v]["status"] == "vol-pass"
        if vpass:  # cross-page repair round: pages are all saved but the worker is busy
            top = f"volume pass {vols[v]['note']}; " + top
        print(f"{v:>3} {(vols[v]['status'] if v in vols else '?'):8} {done:>4}/{total:<4} {c['ok']:>5} {c['warn']:>5} "
              f"{c['failed']:>5} {c['in_progress'] + vpass:>4} {c['tokens'] // max(done, 1):>9,} {c['seconds'] / max(done, 1):>6.0f}  {top}")
    done = tot["ok"] + tot["warn"] + tot["failed"]
    print(f"total: {done} pages done ({tot['ok']} ok, {tot['warn']} warn, {tot['failed']} failed), "
          f"{tot['tokens']:,} tokens, {tot['attempts'] / max(done, 1):.2f} attempts/page"
          + ("  [PAUSE FLAG SET]" if st.paused() else ""))


def cmd_pause(_args: argparse.Namespace) -> None:
    from .state import State
    State().set_flag("pause", "1")
    print("Pause requested: workers stop after their current page. Run again to resume.")


def cmd_check(args: argparse.Namespace) -> None:
    """Re-run deterministic checks on stored output (after changing a check)."""
    import pymupdf

    from .checks import Issue, errors, run_checks
    from .judge import judge_issues
    from .mdx import MdxCompiler
    from .source import load_page
    from .state import State
    st = State()
    comp = MdxCompiler()
    pdfs = {r["vol"]: r["pdf"] for r in st.db.execute("SELECT vol, pdf FROM volumes")}
    for vol in (args.volumes or sorted(pdfs)):
        doc = pymupdf.open(pdfs[vol])
        moves: Counter = Counter()
        for r in st.pages(vol):
            if not r["mdx"]:
                continue
            src = load_page(doc, vol, r["pdf_page"])
            issues, metrics = run_checks(r["mdx"], src, comp)
            if src.kind == "scan":
                report = json.loads(r["metrics"] or "{}").get("vision_judge")
                if report:
                    metrics["vision_judge"] = report
                    issues += judge_issues(report)
                else:
                    issues.append(Issue("vision_unverified", "warn", "Saved MDX has no recorded vision judgment."))
            status = "failed" if errors(issues) else "warn" if issues else "ok"
            moves[f"{r['status']}->{status}"] += 1
            st.set_page_fields(vol, r["pdf_page"], status=status, metrics=json.dumps(metrics),
                               issues=json.dumps([i.to_dict() for i in issues], ensure_ascii=False))
            if args.verbose and issues:
                print(f"  vol{vol} p{r['pdf_page']}: " + " | ".join(f"[{i.severity}] {i.message[:150]}" for i in issues))
        print(f"vol{vol:02d}: {dict(moves)}")


def cmd_rebuild(args: argparse.Namespace) -> None:
    from .harness import rebuild_tree
    from .state import State
    st = State()
    pdfs = {r["vol"]: r["pdf"] for r in st.db.execute("SELECT vol, pdf FROM volumes")}
    for vol in (args.volumes or sorted(pdfs)):
        print(f"vol{vol:02d}:", rebuild_tree(st, vol, pdfs[vol]))


def cmd_site_check(_args: argparse.Namespace) -> None:
    """Check the mdx/ tree the way a Next.js site would consume it."""
    import subprocess

    from .config import COMPONENTS, MDX_CHECKER
    vocab = json.dumps({name: sorted(attrs) for name, attrs in COMPONENTS.items()})
    proc = subprocess.run(["node", str(MDX_CHECKER.with_name("site-check.mjs")), str(paths().mdx), vocab])
    raise SystemExit(proc.returncode)


def cmd_quran_refs(args: argparse.Namespace) -> None:
    """Match every <Quran> passage to its verse(s) using quran-app's translations."""
    from .quranrefs import run
    summary = run(Path(args.mdx), Path(args.quran_app).expanduser(), Path(args.report), Path(args.site_out))
    print(json.dumps(summary, indent=1))
    print(f"review list (refrains, fragments): {Path(args.report).with_name(Path(args.report).stem + '-review.json')}")


def cmd_verify(args: argparse.Namespace) -> None:
    from .verify import verify
    verify(None if args.all else args.sample, args.seed, args.volumes,
           None if args.no_judge else args.judge_model, args.workers, args.reasoning_effort,
           kind=args.kind, status=args.status)


def main() -> None:
    ap = argparse.ArgumentParser(prog="alifta_mdx", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def llm_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--reasoning-effort", default=DEFAULT_REASONING,
                       choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"])
        p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="per call, reasoning included")
        p.add_argument("--max-repairs", type=int, default=3)
        p.add_argument("--force", action="store_true", help="redo pages that already have output")
        p.add_argument("--retry-failed", action="store_true", help="redo pages whose last status was failed")
        p.add_argument("--no-volume-pass", action="store_true", help="skip cross-page checks and their repair round")

    r = sub.add_parser("run", help="convert PDFs (LLM -> checks -> repair), resumable")
    r.add_argument("pdfs", nargs="+", type=Path)
    r.add_argument("--parallel", type=int, default=2, help="volumes at once (default 2)")
    r.add_argument("--pages", help="PDF page selection, e.g. 1-20,35")
    llm_args(r)
    r.set_defaults(func=cmd_run)

    t = sub.add_parser("trial", help="random page windows from every volume, into a separate workdir")
    t.add_argument("pdfs", nargs="+", type=Path)
    t.add_argument("--windows", type=int, default=45)
    t.add_argument("--size", type=int, default=3, help="consecutive pages per window")
    t.add_argument("--seed", type=int, default=7)
    t.add_argument("--parallel", type=int, default=8)
    t.add_argument("--workdir", default="trial")
    llm_args(t)
    t.set_defaults(func=cmd_trial)

    sub.add_parser("status", help="progress per volume").set_defaults(func=cmd_status)
    sub.add_parser("pause", help="stop workers after their current page").set_defaults(func=cmd_pause)

    c = sub.add_parser("check", help="re-run deterministic checks on stored output")
    c.add_argument("volumes", nargs="*", type=int)
    c.add_argument("-v", "--verbose", action="store_true")
    c.set_defaults(func=cmd_check)

    b = sub.add_parser("rebuild", help="regenerate the mdx/ title tree")
    b.add_argument("volumes", nargs="*", type=int)
    b.set_defaults(func=cmd_rebuild)

    sub.add_parser("site-check", help="check the mdx/ tree is ready for a Next.js site").set_defaults(func=cmd_site_check)

    q = sub.add_parser("quran-refs", help="match <Quran> passages to verse references")
    q.add_argument("--quran-app", default="~/Documents/codes/quran-app", help="quran-app checkout (translations)")
    q.add_argument("--mdx", default="mdx")
    q.add_argument("--report", default="reports/quran-refs.json")
    q.add_argument("--site-out", default="web/data/quran-refs.json")
    q.set_defaults(func=cmd_quran_refs)

    v = sub.add_parser("verify", help="random-sample audit")
    sample = v.add_mutually_exclusive_group()
    sample.add_argument("--sample", type=int, default=30)
    sample.add_argument("--all", action="store_true", help="audit all matching saved MDX")
    v.add_argument("--kind", choices=("scan", "text"), help="filter by source type")
    v.add_argument("--status", choices=("ok", "warn", "failed"), help="filter by saved page status")
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--volumes", type=int, nargs="*")
    v.add_argument("--judge-model", default=DEFAULT_MODEL)
    v.add_argument("--reasoning-effort", default=DEFAULT_REASONING)
    v.add_argument("--no-judge", action="store_true", help="only build the review packet")
    v.add_argument("--workers", type=int, default=6)
    v.set_defaults(func=cmd_verify)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
