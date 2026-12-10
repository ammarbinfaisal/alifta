"""Match every <Quran> passage in mdx/ to the verse(s) it quotes.

The English Majmoo' quotes the Qur'an mostly from the Hilali-Khan translation
("Allâh", "(Muhammad ﷺ)"), sometimes from Saheeh International or a free
rendering. Both translations come from the quran-app repo
(public/data/translations/{hilali-khan,saheeh}/pNNN.json, keyed "s:a").

Method: each translation becomes one token stream with its verse boundaries.
A quote's word 3-grams vote for an alignment offset in that stream; the best
offset's matched 3-grams give a coverage score and the verse span they fall in.
Quotes the source already references (`<Quran ref="s:a">`) serve as the check.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

K = 3  # shingle size in words
TRANSLATIONS = ("hilali-khan", "saheeh")
QURAN_RE = re.compile(r"<Quran(\s[^>]*)?>(.*?)</Quran>", re.S)
REF_RE = re.compile(r'ref="([^"]*)"')


def normalize(text: str) -> list[str]:
    text = re.sub(r"<[^>]+>", " ", text)  # nested <Arabic> etc.
    text = re.sub(r"[؀-ۿﭐ-﷿ﹰ-﻿]+", " ", text)  # Arabic script (ﷺ)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[’‘`'ʿʾ]", "", text.lower())
    return re.findall(r"[a-z0-9]+", text)


def quote_key(text: str) -> str:
    """Stable key for a passage: hash of its normalized words."""
    return hashlib.sha1(" ".join(normalize(text)).encode()).hexdigest()[:16]


@dataclass
class Stream:
    name: str
    tokens: list[str] = field(default_factory=list)
    starts: list[int] = field(default_factory=list)  # token index where each verse begins
    keys: list[str] = field(default_factory=list)  # verse key per verse
    primary: list[bool] = field(default_factory=list)  # token is translation text, not a bracketed note
    index: dict[tuple[str, ...], list[int]] = field(default_factory=lambda: defaultdict(list))

    def verse_at(self, pos: int) -> str:
        return self.keys[bisect.bisect_right(self.starts, pos) - 1]


def load_stream(quran_app: Path, name: str) -> Stream:
    verses: dict[str, list[dict]] = {}
    for f in sorted((quran_app / "public/data/translations" / name).glob("p*.json")):
        verses.update(json.loads(f.read_text()))
    s = Stream(name)
    for key in sorted(verses, key=lambda k: tuple(map(int, k.split(":")))):
        s.starts.append(len(s.tokens))
        s.keys.append(key)
        for part in verses[key]:
            if part.get("type") in ("text", "annotation"):
                words = normalize(part.get("text", ""))
                s.tokens.extend(words)
                s.primary.extend([part["type"] == "text"] * len(words))
    for i in range(len(s.tokens) - K + 1):
        s.index[tuple(s.tokens[i : i + K])].append(i)
    return s


@dataclass
class Match:
    translation: str
    start: str  # first verse key
    end: str  # last verse key
    coverage: float  # share of the quote's 3-grams found at the chosen alignment
    runner_up: float  # weighted score of the best alignment elsewhere (ambiguity)
    weighted: float = 0.0  # coverage with matches inside bracketed notes counted half
    candidates: list[str] = field(default_factory=list)  # other spans that fit about as well

    @property
    def ref(self) -> str:
        s1, a1 = self.start.split(":")
        s2, a2 = self.end.split(":")
        if self.start == self.end:
            return self.start
        return f"{s1}:{a1}-{a2}" if s1 == s2 else f"{self.start}-{self.end}"


# The source sometimes writes out the salutation the translation prints as a glyph.
SALUTATION = re.compile(r"\b(peace\s+(and\s+blessings\s+)?be\s+upon\s+him|sallallahu\s+\S+\s+wa\s*sallam)\b", re.I)


def align(words: list[str], s: Stream) -> Match | None:
    grams = [tuple(words[i : i + K]) for i in range(len(words) - K + 1)]
    if not grams:
        return None
    votes: Counter[int] = Counter()
    hits: list[tuple[int, int]] = []  # (quote gram index, stream pos)
    for qi, g in enumerate(grams):
        positions = s.index.get(g, ())
        if len(positions) > 400:  # too common to say anything ("and allah is")
            continue
        for p in positions:
            votes[(p - qi) // 8] += 1
            hits.append((qi, p))
    if not votes:
        return None

    def score(bucket: int) -> tuple[float, float, list[int]]:
        """(weighted, coverage, matched stream positions). A 3-gram found inside a
        bracketed note counts half: Hilali-Khan's notes often quote other verses."""
        lo, hi = (bucket - 1) * 8, (bucket + 2) * 8  # allow drift of insertions/omissions
        used: dict[int, int] = {}
        for qi, p in hits:
            if lo <= p - qi < hi and qi not in used:
                used[qi] = p
        if not used:
            return 0.0, 0.0, []
        weight = sum(1.0 if all(s.primary[p : p + K]) else 0.5 for p in used.values())
        return weight / len(grams), len(used) / len(grams), sorted(used.values())

    def span(positions: list[int]) -> tuple[str, str]:
        """Verses the match covers, ignoring a verse touched by a single stray 3-gram
        at either edge when the rest of the match is substantial."""
        per = Counter(s.verse_at(p + K // 2) for p in positions)
        keys = sorted(per, key=lambda k: tuple(map(int, k.split(":"))))
        while len(keys) > 1 and len(positions) >= 6 and per[keys[0]] == 1:
            keys.pop(0)
        while len(keys) > 1 and len(positions) >= 6 and per[keys[-1]] == 1:
            keys.pop()
        return keys[0], keys[-1]

    ranked = sorted(votes, key=lambda b: -votes[b])[:24]
    scored = sorted(((score(b), b) for b in ranked), key=lambda x: -x[0][0])
    (w, cov, used), best = scored[0]
    runner = next((sc[0] for sc, bk in scored[1:] if abs(bk - best) > 3), 0.0)
    m = Match(s.name, *span(used), round(cov, 3), round(runner, 3))
    m.weighted = round(w, 3)
    # Other places that fit as well: the candidates for context to choose between.
    seen = {m.ref}
    for (w2, _c, used2), _b in scored[1:]:
        if w2 >= w * 0.9 and used2:
            c = Match(s.name, *span(used2), 0, 0)
            if c.ref not in seen:
                seen.add(c.ref)
                m.candidates.append(c.ref)
    return m


def classify(m: Match | None, n_words: int) -> str:
    if m is None or m.coverage < 0.25:
        return "unmatched"
    if m.runner_up >= m.weighted * 0.9:
        return "ambiguous"
    return "matched" if m.coverage >= 0.5 else "weak"


SURAH_NAMES = [
    "Fatihah", "Baqarah", "Imran", "Nisa", "Maidah", "Anam", "Araf", "Anfal", "Tawbah", "Yunus", "Hud", "Yusuf",
    "Rad", "Ibrahim", "Hijr", "Nahl", "Isra", "Kahf", "Maryam", "Taha", "Anbiya", "Hajj", "Muminun", "Nur",
    "Furqan", "Shuara", "Naml", "Qasas", "Ankabut", "Rum", "Luqman", "Sajdah", "Ahzab", "Saba", "Fatir", "Yasin",
    "Saffat", "Sad", "Zumar", "Ghafir", "Fussilat", "Shura", "Zukhruf", "Dukhan", "Jathiyah", "Ahqaf", "Muhammad",
    "Fath", "Hujurat", "Qaf", "Dhariyat", "Tur", "Najm", "Qamar", "Rahman", "Waqiah", "Hadid", "Mujadilah", "Hashr",
    "Mumtahanah", "Saff", "Jumuah", "Munafiqun", "Taghabun", "Talaq", "Tahrim", "Mulk", "Qalam", "Haqqah", "Maarij",
    "Nuh", "Jinn", "Muzzammil", "Muddaththir", "Qiyamah", "Insan", "Mursalat", "Naba", "Naziat", "Abasa", "Takwir",
    "Infitar", "Mutaffifin", "Inshiqaq", "Buruj", "Tariq", "Ala", "Ghashiyah", "Fajr", "Balad", "Shams", "Layl",
    "Duha", "Sharh", "Tin", "Alaq", "Qadr", "Bayyinah", "Zalzalah", "Adiyat", "Qariah", "Takathur", "Asr", "Humazah",
    "Fil", "Quraysh", "Maun", "Kawthar", "Kafirun", "Nasr", "Masad", "Ikhlas", "Falaq", "Nas",
]
_NAME_TO_NUM = {n.lower(): i + 1 for i, n in enumerate(SURAH_NAMES)}
_SURAH_MENTION = re.compile(r"s[uû]ra[th]?\s+(?:[a-z]{1,2}-)?([a-z][a-z\-]{1,20})", re.I)


def surahs_mentioned(context: str) -> set[int]:
    """Surah numbers named near a quote: "Surah Al-Baqarah", "(2:255)", "Surah 112"."""
    flat = "".join(c for c in unicodedata.normalize("NFKD", context) if not unicodedata.combining(c))
    flat = re.sub(r"[’‘`'ʿʾ\\]", "", flat)
    found = {int(n) for n in re.findall(r"\b(\d{1,3})\s*:\s*\d{1,3}\b", flat) if 1 <= int(n) <= 114}
    found |= {int(n) for n in re.findall(r"s[uû]ra[th]?\s+(\d{1,3})\b", flat, re.I) if 1 <= int(n) <= 114}
    for name in _SURAH_MENTION.findall(flat):
        key = re.sub(r"[^a-z]", "", name.lower())
        if key in _NAME_TO_NUM:
            found.add(_NAME_TO_NUM[key])
    return found


def resolve_by_context(r: dict, before: str, after: str) -> str | None:
    """Pick the one candidate whose surah the surrounding text names."""
    named = surahs_mentioned(before[-300:] + " " + after[:160])
    if not named:
        return None
    fits = [c for c in [r["ref"], *r.get("candidates", [])] if int(c.split(":")[0]) in named]
    return fits[0] if len(fits) == 1 else None


def ref_agrees(given: str, m: Match) -> bool:
    """Does the source's ref overlap the matched span?"""
    try:
        sura, ayat = given.split(":")
        parts = re.split(r"[-–]", ayat)
        a1, a2 = int(parts[0]), int(parts[-1])
    except ValueError:
        return False
    s1, x1 = map(int, m.start.split(":"))
    s2, x2 = map(int, m.end.split(":"))
    if int(sura) not in (s1, s2):
        return False
    lo = x1 if s1 == int(sura) else 1
    hi = x2 if s2 == int(sura) else 10_000
    return a1 <= hi and a2 >= lo


OVERRIDES = Path(__file__).with_name("quran_ref_overrides.json")


def run(mdx_root: Path, quran_app: Path, out: Path, site_out: Path | None = None) -> dict:
    streams = [load_stream(quran_app, t) for t in TRANSLATIONS]
    results: dict[str, dict] = {}
    occurrences: list[dict] = []
    for f in sorted(mdx_root.rglob("*.mdx")):
        rel = str(f.relative_to(mdx_root))
        src = f.read_text()
        for i, m in enumerate(QURAN_RE.finditer(src)):
            attrs, inner = m.group(1) or "", m.group(2)
            given = REF_RE.search(attrs)
            key = quote_key(inner)
            occurrences.append({"file": rel, "n": i, "key": key, "given": given.group(1) if given else None,
                                "before": src[max(0, m.start() - 300) : m.start()], "after": src[m.end() : m.end() + 160]})
            if key in results:
                continue
            words = normalize(SALUTATION.sub(" ", inner))
            best = max((align(words, s) for s in streams), key=lambda x: x.weighted if x else -1)
            status = classify(best, len(words))
            results[key] = {
                "text": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", inner)).strip()[:400],
                "words": len(words),
                "status": status,
                **({"ref": best.ref, "translation": best.translation, "coverage": best.coverage,
                    "runner_up": best.runner_up} if best else {}),
                **({"candidates": best.candidates[:8]} if best and status == "ambiguous" else {}),
            }

    # Refrains that fit several verses: let a surah named nearby decide, per occurrence.
    overrides = json.loads(OVERRIDES.read_text()) if OVERRIDES.exists() else {}
    by_place: dict[str, str] = {}
    review = []
    for o in occurrences:
        r = results[o["key"]]
        place = f'{o["file"]}#{o["n"]}'
        if o["key"] in overrides:
            o["status"] = "override"
            continue
        o["status"] = r["status"]
        if r["status"] == "ambiguous":
            pick = resolve_by_context(r, o["before"], o["after"])
            if pick:
                by_place[place] = pick
                o["status"] = "context"
                continue
        if o["status"] in ("ambiguous", "unmatched", "weak"):
            review.append({"place": place, "key": o["key"], "status": o["status"], "text": r["text"][:300],
                           "best": r.get("ref"), "coverage": r.get("coverage"), "candidates": r.get("candidates", []),
                           "context": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", o["before"][-200:])).strip()})

    # Check against refs the source itself printed.
    checked = agree = 0
    disagreements = []
    for o in occurrences:
        r = results[o["key"]]
        if o["given"] and r["status"] in ("matched", "weak") and "ref" in r:
            checked += 1
            m = Match(r["translation"], *_span(r["ref"]), r["coverage"], r["runner_up"])
            if ref_agrees(o["given"], m):
                agree += 1
            else:
                disagreements.append({"file": o["file"], "given": o["given"], "matched": r["ref"],
                                      "coverage": r["coverage"], "text": r["text"][:160]})

    statuses = Counter(o["status"] for o in occurrences)
    summary = {
        "occurrences": len(occurrences),
        "distinct": len(results),
        "by_status": dict(statuses),
        "source_refs_checked": checked,
        "source_refs_agree": agree,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "passages": results}, ensure_ascii=False, indent=1))
    out.with_name(out.stem + "-disagreements.json").write_text(json.dumps(disagreements, ensure_ascii=False, indent=1))
    out.with_name(out.stem + "-review.json").write_text(json.dumps(review, ensure_ascii=False, indent=1))
    # What the site links: confident passage matches, context picks, manual overrides.
    by_key = {k: r["ref"] for k, r in results.items() if r["status"] in ("matched", "weak") and "ref" in r}
    by_key.update({k: v["ref"] for k, v in overrides.items()})
    if site_out:
        site_out.parent.mkdir(parents=True, exist_ok=True)
        site_out.write_text(json.dumps({"byKey": by_key, "byPlace": by_place}, ensure_ascii=False, separators=(",", ":")))
    return summary


def _span(ref: str) -> tuple[str, str]:
    if "-" not in ref:
        return ref, ref
    a, b = ref.split("-", 1)
    return a, (b if ":" in b else f"{a.split(':')[0]}:{b}")
