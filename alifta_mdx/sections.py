"""
Regroup per-page MDX (the harness's working unit) into a title tree: the
published output. PDF pages disappear; the only page reference left is
<PageMarker />, the printed book's own pagination, kept inline for citation.

    mdx/vol15/
      toc.json
      00-continued.mdx                      text before the volume's first title
      01-the-book-of-fasting/               # chapter (has sub-titles -> folder)
        index.mdx                           chapter intro text
        001-fasting-is-not-an-exclusive.mdx ## article with no sub-titles -> file
        002-3-merit-of-fasting/             ## article with ### sections -> folder
          index.mdx
          001-....mdx                       ### smallest section -> file

Every file is the smallest titled section; a title that has sub-titles
becomes a folder with index.mdx for the text before its first sub-title.
Rebuilt from scratch after every page; writes are atomic and only touch
files whose content changed, so the tree can be read while the harness runs.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .mdx import strip_frontmatter

_ART_NUM_RE = re.compile(r"^\s*(\d+)\s*[-.)–]")
_MARKER_RE = re.compile(r"<PageMarker part=\{(\d+)\} page=\{(\d+)\}\s*/>")
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")


# --------------------------------------------------------------------------
# 1. Pages -> one continuous stream, healing page-break splits
# --------------------------------------------------------------------------
def open_tail_element(mdx: str) -> Optional[str]:
    m = re.search(r"</(\w+)>\s*$", mdx)
    if not m:
        return None
    opens = list(re.finditer(rf"<{m.group(1)}(\s[^>]*)?>", mdx))
    if opens and re.search(r'cont="(next|both)"', opens[-1].group(0)):
        return m.group(1)
    return None


def head_cont_element(mdx: str) -> Optional[str]:
    m = re.match(r"\s*<(\w+)(\s[^>]*)?>", mdx)
    if m and re.search(r'cont="(prev|both)"', m.group(0)):
        return m.group(1)
    return None


def join_pages(bodies: list[str]) -> str:
    stream = ""
    for body in bodies:
        body = body.strip()
        if not body:
            continue
        tail = open_tail_element(stream) if stream else None
        if tail and head_cont_element(body) == tail:
            # Element split by the page break: drop the first half's closing tag
            # and the second half's opening tag, keep one element.
            close_at = stream.rstrip().rfind(f"</{tail}>")
            first_open = list(re.finditer(rf"<{tail}(\s[^>]*)?>", stream[:close_at]))[-1]
            head = re.match(rf"\s*<{tail}(\s[^>]*)?>", body)
            had_prev = bool(re.search(r'cont="(prev|both)"', first_open.group(0)))
            has_next = bool(re.search(r'cont="(next|both)"', head.group(0)))
            new_open = re.sub(r'\s*cont="[^"]*"', "", first_open.group(0))
            value = "both" if had_prev and has_next else "prev" if had_prev else "next" if has_next else None
            if value:
                new_open = new_open[:-1] + f' cont="{value}">'
            before, first_inner, rest = stream[:first_open.start()], stream[first_open.end():close_at], body[head.end():]
            # MDX treats a tag followed by text on its line as inline, and an
            # inline element cannot span paragraphs. If either half was written
            # in block form, keep the merged element in block form, with both
            # tags on their own lines.
            block = (not before or before.endswith("\n")) and (
                first_inner.startswith("\n") or rest.startswith("\n"))
            if block:
                rest = re.sub(rf"(?<!\n)</{tail}>", f"\n</{tail}>", rest.lstrip(), count=1)
                stream = before + new_open + "\n" + first_inner.strip() + " " + rest
            else:
                stream = before + new_open + first_inner.rstrip() + " " + rest.lstrip()
        elif stream and re.search(r"[A-Za-z,;]$", stream) and re.match(r"[a-z]", body):
            stream += " " + body  # sentence cut by the page break
        else:
            stream += ("\n\n" if stream else "") + body
    return stream


# --------------------------------------------------------------------------
# 2. Stream -> tree of titled sections
# --------------------------------------------------------------------------
@dataclass
class Section:
    level: int                 # 0 = volume root, 1 = #, 2 = ##, 3 = ###
    title: str
    content: str = ""
    children: list["Section"] = field(default_factory=list)
    start_page: Optional[int] = None   # book page the title is printed on

    @property
    def number(self) -> Optional[int]:
        m = _ART_NUM_RE.match(self.title)
        return int(m.group(1)) if m else None


def build_tree(stream: str) -> Section:
    root = Section(0, "")
    stack = [root]
    current = root
    last_page: Optional[int] = None
    buf: list[str] = []

    def flush() -> None:
        current.content = "\n".join(buf).strip()

    for line in stream.splitlines():
        h = _HEADING_RE.match(line)
        if not h:
            buf.append(line)
            for m in _MARKER_RE.finditer(line):
                last_page = int(m.group(2))
            continue
        # A page marker that sits right before a title belongs to the new section.
        carried: list[str] = []
        while buf and (not buf[-1].strip() or _MARKER_RE.fullmatch(buf[-1].strip())):
            line_ = buf.pop()
            if line_.strip():
                carried.insert(0, line_)
        flush()
        level = len(h.group(1))
        node = Section(level, h.group(2).strip())
        if carried:
            node.start_page = int(_MARKER_RE.search(carried[0]).group(2))
        else:
            node.start_page = last_page
        while stack[-1].level >= level:
            stack.pop()
        stack[-1].children.append(node)
        stack.append(node)
        current, buf = node, carried
    flush()
    return root


# --------------------------------------------------------------------------
# 3. Tree -> files
# --------------------------------------------------------------------------
def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower().replace("`", "").replace("’", "").replace("'", "")).strip("-")
    return s[:60].rstrip("-") or "untitled"


def _pages(sec: Section) -> tuple[Optional[int], Optional[int]]:
    inside = [int(m.group(2)) for m in _MARKER_RE.finditer(sec.content)]
    start = sec.start_page if sec.start_page is not None else (inside[0] if inside else None)
    end = inside[-1] if inside else start
    return start, end


def _front(sec: Section, vol: int, trail: list[str], order: int) -> str:
    start, end = _pages(sec)
    meta: dict = {"title": sec.title, "volume": vol, "level": sec.level, "order": order}
    if sec.number is not None:
        meta["number"] = sec.number
    if trail:
        meta["parents"] = trail
    if start is not None:
        meta["book_pages"] = f"{start}-{end}" if end and end != start else str(start)
    lines = ["---"] + [f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in meta.items()] + ["---", ""]
    return "\n".join(lines) + "\n"


def render_files(root: Section, vol: int) -> tuple[dict[str, str], list[dict]]:
    files: dict[str, str] = {}

    def walk(sec: Section, rel: Path, trail: list[str], order: int) -> dict:
        entry: dict = {"title": sec.title, "level": sec.level, "number": sec.number}
        start, end = _pages(sec)
        entry["book_pages"] = [start, end]
        if sec.children:
            folder = rel
            files[str(folder / "index.mdx")] = _front(sec, vol, trail, order) + sec.content + "\n"
            entry["path"] = str(folder / "index.mdx")
            entry["children"] = []
            for i, child in enumerate(sec.children, 1):
                name = f"{i:03d}-{_slug(child.title)}"
                entry["children"].append(walk(child, folder / name, trail + [sec.title], i))
        else:
            path = rel.with_name(rel.name + ".mdx")
            files[str(path)] = _front(sec, vol, trail, order) + sec.content + "\n"
            entry["path"] = str(path)
        return entry

    toc: list[dict] = []
    if root.content.strip():
        start, end = _pages(root)
        cont = Section(0, f"Volume {vol}: continued from the previous volume", root.content, start_page=start)
        files["000-continued.mdx"] = _front(cont, vol, [], 0) + root.content + "\n"
        toc.append({"title": cont.title, "level": 0, "path": "000-continued.mdx", "book_pages": [start, end]})
    for i, child in enumerate(root.children, 1):
        toc.append(walk(child, Path(f"{i:03d}-{_slug(child.title)}"), [], i))
    return files, toc


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def write_tree(out_dir: Path, files: dict[str, str], toc: list[dict], meta: dict) -> int:
    """Write only changed files, delete stale ones. Returns files changed."""
    changed = 0
    wanted = {out_dir / rel: content for rel, content in files.items()}
    wanted[out_dir / "toc.json"] = json.dumps({**meta, "sections": toc}, ensure_ascii=False, indent=1) + "\n"
    for path, content in wanted.items():
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            _atomic_write(path, content)
            changed += 1
    if out_dir.exists():
        for path in sorted(out_dir.rglob("*"), reverse=True):
            if path.is_file() and path not in wanted:
                path.unlink()
                changed += 1
            elif path.is_dir() and not any(path.iterdir()):
                path.rmdir()
    return changed


def build_volume(vol: int, bodies: list[str], out_dir: Path, source_pdf: str = "") -> dict:
    """bodies: the volume's per-page MDX, in page order."""
    tree = build_tree(join_pages([strip_frontmatter(b) for b in bodies]))
    files, toc = render_files(tree, vol)
    meta = {"volume": vol, "source_pdf": Path(source_pdf).name if source_pdf else None,
            "pages_converted": len(bodies)}
    changed = write_tree(out_dir, files, toc, meta)
    return {"files": len(files), "changed": changed}
