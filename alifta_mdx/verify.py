"""
Random-sample verification.

Picks pages at random (stratified by volume, flagged pages oversampled), then
for each sampled page:
  * an independent LLM judge compares the page image with the MDX;
  * the page image + MDX are written into a review folder (index.html for a
    human, page_NNNN.png / .mdx files for an agent to read directly).
The summary gives the judged pass rate with a 95% confidence interval, which
is the number to watch before trusting the corpus.
"""

from __future__ import annotations

import base64
import html
import json
import math
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Optional

import pymupdf

from .config import RENDER_DPI, REPORTS_ROOT
from .judge import judge_page
from .llm import make_client
from .state import State


def _all_pages(state: State, vols: Optional[list[int]], kind: Optional[str], status: Optional[str]) -> list[dict]:
    pdfs = {r["vol"]: r["pdf"] for r in state.db.execute("SELECT vol, pdf FROM volumes")}
    out = []
    for r in state.pages():
        if r["status"] not in ("ok", "warn", "failed") or not r["mdx"]:
            continue
        if vols and r["vol"] not in vols:
            continue
        if (kind and r["kind"] != kind) or (status and r["status"] != status):
            continue
        d = dict(r)
        d["issues"] = json.loads(d["issues"] or "[]")
        d["metrics"] = json.loads(d["metrics"] or "{}")
        d["source_pdf"] = pdfs[r["vol"]]
        out.append(d)
    return out


def sample_pages(state: State, n: Optional[int], seed: int, vols: Optional[list[int]] = None,
                 flagged_weight: float = 3.0, *, kind: Optional[str] = None,
                 status: Optional[str] = None) -> list[dict]:
    rng = random.Random(seed)
    pages = _all_pages(state, vols, kind, status)
    if n is None:
        return pages
    by_vol: dict[int, list[dict]] = {}
    for s in pages:
        by_vol.setdefault(s["vol"], []).append(s)
    # Round-robin over volumes so every volume is represented; flagged pages weighted up.
    picked: list[dict] = []
    while len(picked) < n and any(by_vol.values()):
        for v in sorted(by_vol):
            pool = by_vol[v]
            if not pool or len(picked) >= n:
                continue
            weights = [flagged_weight if s["status"] != "ok" else 1.0 for s in pool]
            picked.append(pool.pop(rng.choices(range(len(pool)), weights=weights)[0]))
    return picked


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


_TAG_HL = re.compile(r"(&lt;/?(?:Quran|Hadith|Quote|Person|Arabic|Basmala|PageMarker|Question|Signature)\b.*?&gt;)")


def _highlight(mdx: str) -> str:
    esc = html.escape(mdx)
    esc = _TAG_HL.sub(r'<span class="tag">\1</span>', esc)
    return re.sub(r"^(#{1,3} .*)$", r'<span class="h">\1</span>', esc, flags=re.M)


def verify(n: Optional[int], seed: int, vols: Optional[list[int]], judge_model: Optional[str], workers: int,
           reasoning_effort: Optional[str] = "max", *, kind: Optional[str] = None,
           status: Optional[str] = None) -> Path:
    state = State()
    picked = sample_pages(state, n, seed, vols, kind=kind, status=status)
    if not picked:
        raise SystemExit("No saved MDX matched the verification filters.")
    run_id = f"verify-{datetime.now():%Y%m%d-%H%M%S-%f}"
    out_dir = REPORTS_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    client = make_client() if judge_model else None
    docs: dict[str, pymupdf.Document] = {}

    items = []
    for s in picked:
        pdf = s["source_pdf"]
        if pdf not in docs:
            docs[pdf] = pymupdf.open(pdf)
        doc = docs[pdf]
        png = doc.load_page(s["pdf_page"] - 1).get_pixmap(dpi=RENDER_DPI).tobytes("png")
        stem = f"vol{s['vol']:02d}_page_{s['pdf_page']:04d}"
        (out_dir / f"{stem}.png").write_bytes(png)
        mdx = s["mdx"]
        (out_dir / f"{stem}.mdx").write_text(mdx + "\n", encoding="utf-8")
        previous = state.page(s["vol"], s["pdf_page"] - 1)
        previous_mdx = (previous["mdx"] or "")[-1000:] if previous else ""
        items.append({"state": s, "stem": stem, "png": png, "mdx": mdx, "previous_mdx": previous_mdx})

    for doc in docs.values():
        doc.close()

    def judge(item: dict) -> dict:
        url = "data:image/png;base64," + base64.b64encode(item["png"]).decode()
        report, _ = judge_page(client, judge_model, url, item["mdx"], reasoning_effort,
                               previous_mdx=item["previous_mdx"])
        return report

    if client:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(judge, item): item for item in items}
            for future in as_completed(futures):
                item, verdict = futures[future], future.result()
                item["judge"] = verdict
                state.record_verification(run_id, item["state"]["vol"], item["state"]["pdf_page"],
                                          str(verdict.get("verdict")), verdict)
                print(f"  {item['stem']}: {verdict.get('verdict')}  {verdict.get('notes', '')[:100]}", flush=True)

    verdicts = [i.get("judge", {}).get("verdict") for i in items]
    judged = [v for v in verdicts if v in ("pass", "minor", "fail")]
    ok = sum(1 for v in judged if v in ("pass", "minor"))
    lo, hi = wilson(ok, len(judged))
    summary = {
        "sampled": len(items), "seed": seed, "judge_model": judge_model,
        "kind_filter": kind, "status_filter": status,
        "judged": len(judged), "pass": verdicts.count("pass"), "minor": verdicts.count("minor"),
        "fail": verdicts.count("fail"), "judge_errors": verdicts.count("error"),
        "acceptable_rate": round(ok / len(judged), 3) if judged else None,
        "acceptable_rate_95ci": [round(lo, 3), round(hi, 3)],
        "pages": [{"page": i["stem"], "status": i["state"]["status"], "kind": i["state"]["kind"],
                   "metrics": i["state"].get("metrics"), "judge": i.get("judge")} for i in items],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    cards = []
    for i in items:
        j = i.get("judge") or {}
        s = i["state"]
        problems = "".join(f"<li>{html.escape(json.dumps(x, ensure_ascii=False) if not isinstance(x, str) else x)}</li>"
                           for k in ("omissions", "additions", "misclassified", "wrong_attributes", "structure")
                           for x in j.get(k, []) or [])
        checks = "".join(f"<li>[{html.escape(x['severity'])}] {html.escape(x['message'])}</li>" for x in s.get("issues", []))
        cards.append(f"""
<section class="card {html.escape(str(j.get('verdict', 'none')))}">
  <h2>{i['stem']} <small>{s['kind']} · checks: {s['status']} · judge: {html.escape(str(j.get('verdict', '—')))} · recall {s.get('metrics', {}).get('recall')} · precision {s.get('metrics', {}).get('precision')}</small></h2>
  <div class="grid">
    <img src="{i['stem']}.png" alt="page image">
    <pre>{_highlight(i['mdx'])}</pre>
  </div>
  {f'<h3>Judge findings</h3><ul>{problems}</ul>' if problems else ''}
  {f'<p class="note">{html.escape(str(j.get("notes", "")))}</p>' if j.get("notes") else ''}
  {f'<h3>Deterministic check findings</h3><ul>{checks}</ul>' if checks else ''}
</section>""")
    rate = f"{ok / len(judged):.1%} (95% CI {lo:.1%}–{hi:.1%})" if judged else "no judge verdicts"
    (out_dir / "index.html").write_text(f"""<!doctype html><meta charset="utf-8">
<title>MDX verification sample</title>
<style>
body{{font:14px/1.5 system-ui,sans-serif;margin:24px;background:#fafafa;color:#222}}
.card{{background:#fff;border:1px solid #ddd;border-left:6px solid #aaa;margin:0 0 24px;padding:12px 16px;border-radius:6px}}
.card.pass{{border-left-color:#2e7d32}}.card.minor{{border-left-color:#f9a825}}.card.fail{{border-left-color:#c62828}}
.grid{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px;align-items:start}}
img{{width:100%;border:1px solid #eee}} pre{{white-space:pre-wrap;font:12.5px/1.55 ui-monospace,monospace;background:#f6f6f6;padding:12px;margin:0;max-height:1100px;overflow:auto}}
.tag{{color:#1565c0;font-weight:600}} .h{{color:#6a1b9a;font-weight:700}} small{{color:#666;font-weight:400}}
</style>
<h1>Verification sample: {len(items)} pages, seed {seed}</h1>
<p>Judge ({html.escape(str(judge_model))}): pass {summary['pass']} · minor {summary['minor']} · fail {summary['fail']} · errors {summary['judge_errors']}. Acceptable rate {rate}.</p>
{''.join(cards)}""", encoding="utf-8")
    print(f"sampled {len(items)} pages -> {out_dir}/index.html  acceptable: {rate}")
    return out_dir
