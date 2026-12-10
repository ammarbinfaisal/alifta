// Build-time access to the converted MDX tree (../mdx, or $CONTENT_DIR).
// Every function here runs during `next build` only: the site is a static export.
import fs from "node:fs";
import path from "node:path";
import { parse as parseYaml } from "yaml";

export const CONTENT_DIR = process.env.CONTENT_DIR
  ? path.resolve(process.env.CONTENT_DIR)
  : path.resolve(process.cwd(), "..", "mdx");

export const VOLUME_COUNT = 30;

/** Pages in each volume's source PDF (index 0 = volume 1). */
export const PDF_PAGES = [
  222, 187, 227, 274, 265, 322, 215, 291, 268, 360, 257, 290, 373, 264, 357, 257, 408, 279, 337, 302,
  302, 316, 282, 311, 238, 282, 266, 297, 287, 282,
];

// Conversion progress from the harness state DB (web/scripts/sync-content.sh). Counting
// toc.json's pages_converted against the PDF is wrong: title and blank pages never
// produce content, so finished volumes 3, 4 and 8 looked unfinished.
type Progress = Record<string, { done: number; total: number; state: string }>;
const PROGRESS: Progress = (() => {
  const f = path.join(process.cwd(), "data", "progress.json");
  return fs.existsSync(f) ? (JSON.parse(fs.readFileSync(f, "utf8")) as Progress) : {};
})();

/** Pages still to convert, or null when the volume is complete (or progress is unknown). */
export function volumeProgress(v: number): { done: number; total: number } | null {
  const p = PROGRESS[String(v)];
  return p && p.done < p.total ? { done: p.done, total: p.total } : null;
}

export type TocSection = {
  title: string;
  level: number;
  path: string;
  book_pages?: [number | null, number | null];
  children?: TocSection[];
};

export type Toc = { volume: number; pages_converted: number; sections: TocSection[] };

export type Entry = {
  volume: number;
  slug: string[]; // URL segments under /volume/N/
  title: string;
  level: number;
  pages: string | null; // "243-247"
  hasChildren: boolean;
  parents: { title: string; href: string }[];
};

export type Doc = Entry & { body: string; file: string };

/** The source writes `ayn as a backslash-escaped backtick; show it as a turned comma. */
export function cleanTitle(s: string): string {
  return s.replace(/\\`/g, "‘").replace(/`/g, "‘").replace(/\\(?=[*_[\]])/g, "");
}

const volDir = (v: number) => path.join(CONTENT_DIR, `vol${String(v).padStart(2, "0")}`);

export function volumeHref(v: number) {
  return `/volume/${v}`;
}

export function entryHref(e: Pick<Entry, "volume" | "slug">) {
  return `/volume/${e.volume}/${e.slug.join("/")}`;
}

function slugOf(tocPath: string): string[] {
  return tocPath.replace(/\.mdx$/, "").replace(/\/index$/, "").split("/");
}

function pageRange(bp?: [number | null, number | null]): string | null {
  if (!bp || bp[0] == null) return null;
  return bp[1] != null && bp[1] !== bp[0] ? `${bp[0]}–${bp[1]}` : String(bp[0]);
}

function fileOf(v: number, slug: string[]): string | null {
  const base = path.join(volDir(v), ...slug);
  if (fs.existsSync(`${base}.mdx`)) return `${base}.mdx`;
  const idx = path.join(base, "index.mdx");
  return fs.existsSync(idx) ? idx : null;
}

const tocCache = new Map<number, Toc | null>();
export function getToc(v: number): Toc | null {
  if (!tocCache.has(v)) {
    const f = path.join(volDir(v), "toc.json");
    tocCache.set(v, fs.existsSync(f) ? (JSON.parse(fs.readFileSync(f, "utf8")) as Toc) : null);
  }
  return tocCache.get(v)!;
}

const entryCache = new Map<number, Entry[]>();
/** Every section of a volume in reading order (depth-first through toc.json). */
export function getEntries(v: number): Entry[] {
  if (entryCache.has(v)) return entryCache.get(v)!;
  const toc = getToc(v);
  const out: Entry[] = [];
  const visit = (secs: TocSection[], parents: Entry["parents"]) => {
    for (const s of secs) {
      // A volume still converting is rebuilt on the server while we sync, so toc.json
      // can name a section whose file is not written yet: list only what exists.
      if (!fileOf(v, slugOf(s.path))) {
        if (s.children) visit(s.children, parents);
        continue;
      }
      const e: Entry = {
        volume: v,
        slug: slugOf(s.path),
        title: cleanTitle(s.title),
        level: s.level,
        pages: pageRange(s.book_pages),
        hasChildren: !!s.children?.length,
        parents,
      };
      out.push(e);
      if (s.children) visit(s.children, [...parents, { title: e.title, href: entryHref(e) }]);
    }
  };
  if (toc) visit(toc.sections, []);
  entryCache.set(v, out);
  return out;
}

export function availableVolumes(): number[] {
  return Array.from({ length: VOLUME_COUNT }, (_, i) => i + 1).filter((v) => getToc(v));
}

const GENERIC = /continued from the previous volume|^Majmoo.al-Fatawa of late Scholar/i;

/** A few headline topics for a volume card. */
export function volumeTopics(v: number, n = 4): string[] {
  const toc = getToc(v);
  if (!toc) return [];
  const top = toc.sections.filter((s) => !GENERIC.test(s.title));
  const pool = top.length >= 2 ? top : toc.sections.flatMap((s) => (GENERIC.test(s.title) ? s.children ?? [] : [s]));
  return pool.slice(0, n).map((s) => cleanTitle(s.title));
}

export function sectionCount(v: number): number {
  return getEntries(v).length;
}

export function getDoc(v: number, slug: string[]): Doc | null {
  const entry = getEntries(v).find((e) => e.slug.join("/") === slug.join("/"));
  if (!entry) return null;
  const file = fileOf(v, slug);
  if (!file) return null;
  const raw = fs.readFileSync(file, "utf8");
  const m = raw.match(/^---\n([\s\S]*?)\n---\n?/);
  const fm = m ? (parseYaml(m[1]) as Record<string, unknown>) : {};
  return {
    ...entry,
    title: typeof fm.title === "string" ? cleanTitle(fm.title) : entry.title,
    body: m ? raw.slice(m[0].length) : raw,
    file: path.relative(CONTENT_DIR, file),
  };
}

export function neighbours(v: number, slug: string[]) {
  const list = getEntries(v);
  const i = list.findIndex((e) => e.slug.join("/") === slug.join("/"));
  return { prev: i > 0 ? list[i - 1] : null, next: i >= 0 && i < list.length - 1 ? list[i + 1] : null };
}

export function childrenOf(v: number, slug: string[]): Entry[] {
  const key = slug.join("/");
  return getEntries(v).filter((e) => e.slug.slice(0, -1).join("/") === key && e.slug.length === slug.length + 1);
}

const ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩";
export function arabicNumeral(n: number): string {
  return String(n).replace(/\d/g, (d) => ARABIC_DIGITS[+d]);
}
