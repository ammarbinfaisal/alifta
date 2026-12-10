// Compile one MDX body at build time and render it with the site's components.
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { evaluate } from "@mdx-js/mdx";
import remarkGfm from "remark-gfm";
import * as runtime from "react/jsx-runtime";
import { components } from "@/components/mdx";

type Attr = { type: string; name?: string; value?: unknown };
type Node = {
  type: string;
  name?: string;
  value?: string;
  children?: Node[];
  attributes?: Attr[];
  position?: { start: { offset?: number }; end: { offset?: number } };
};

const BLOCKABLE = new Set(["Quran", "Hadith", "Quote", "Arabic", "Person"]);

// Verse references from `python -m alifta_mdx quran-refs` (see alifta_mdx/quranrefs.py).
type Refs = { byKey: Record<string, string>; byPlace: Record<string, string> };
const REFS: Refs = (() => {
  const f = path.join(process.cwd(), "data", "quran-refs.json");
  return fs.existsSync(f) ? (JSON.parse(fs.readFileSync(f, "utf8")) as Refs) : { byKey: {}, byPlace: {} };
})();

/** Mirror of quranrefs.normalize + quote_key: the same passage gets the same key in both. */
export function quoteKey(inner: string): string {
  const words = inner
    .replace(/<[^>]+>/g, " ")
    .replace(/[؀-ۿﭐ-﷿ﹰ-﻿]+/g, " ")
    .normalize("NFKD")
    .replace(/\p{M}/gu, "")
    .toLowerCase()
    .replace(/[’‘`'ʿʾ]/g, "")
    .match(/[a-z0-9]+/g);
  return createHash("sha1")
    .update((words ?? []).join(" "))
    .digest("hex")
    .slice(0, 16);
}

/**
 * Presentation fixes, applied to the tree, never to the stored text:
 * - Quran/Hadith/Quote/Arabic standing on their own line get a `block` flag, so the
 *   component can set them as a display passage instead of an inline run.
 * - Each Qur'an passage gets its matched verse reference as `verse`. The source's own
 *   `ref` is dropped: most are Hilali-Khan cross-references ("See V.2:2"), not the verse quoted.
 * - The `ayn the source types as a backtick is shown as a turned comma (‘).
 */
function remarkAlifta(source: string, file: string) {
  return () => (tree: Node) => {
    let n = 0;
    const walk = (node: Node) => {
      const jsx = node.type === "mdxJsxFlowElement" || node.type === "mdxJsxTextElement";
      if (jsx && node.name === "Quran") {
        const place = `${file}#${n++}`;
        const raw = source.slice(node.position?.start.offset ?? 0, node.position?.end.offset ?? 0);
        const inner = raw.replace(/^<Quran\b[^>]*>/, "").replace(/<\/Quran>$/, "");
        const verse = REFS.byPlace[place] ?? REFS.byKey[quoteKey(inner)];
        node.attributes = (node.attributes ?? []).filter((a) => a.name !== "ref");
        if (verse) node.attributes.push({ type: "mdxJsxAttribute", name: "verse", value: verse });
      }
      // A page break mid-sentence must not break the line.
      if (node.type === "mdxJsxTextElement" && node.name === "PageMarker") {
        node.attributes = [...(node.attributes ?? []), { type: "mdxJsxAttribute", name: "inline", value: null }];
      }
      // Hadith text that already carries its own quotation marks gets no second pair.
      if (jsx && node.name === "Hadith") {
        const raw = source.slice(node.position?.start.offset ?? 0, node.position?.end.offset ?? 0);
        const inner = raw.replace(/^<Hadith\b[^>]*>/, "").replace(/<\/Hadith>$/, "").trim();
        if (/^["“]/.test(inner) && /["”][.,;!?]?$/.test(inner)) {
          node.attributes = [...(node.attributes ?? []), { type: "mdxJsxAttribute", name: "quoted", value: null }];
        }
      }
      if (node.type === "mdxJsxFlowElement" && node.name && BLOCKABLE.has(node.name)) {
        node.attributes = [...(node.attributes ?? []), { type: "mdxJsxAttribute", name: "block", value: null }];
      }
      if (node.type === "inlineCode") node.type = "text";
      if (node.type === "text" && node.value) node.value = node.value.replace(/`/g, "‘");
      node.children?.forEach(walk);
    };
    walk(tree);
  };
}

const PAIRED = Object.keys(components)
  .filter((n) => n !== "PageMarker")
  .join("|");

/**
 * A section split can cut through a component, leaving `<Question>` open at the end
 * of one file and `</Question>` orphaned at the top of the next (site-check reports
 * these). Drop orphan closers and close what is left open, so the page still renders.
 */
export function balanceTags(body: string): string {
  const re = new RegExp(`<(/?)(${PAIRED})\\b[^>]*?(/?)>`, "g");
  const stack: string[] = [];
  const drop: [number, number][] = [];
  for (const m of body.matchAll(re)) {
    const [whole, closing, name, selfClose] = m;
    if (selfClose) continue;
    if (!closing) stack.push(name);
    else if (stack.at(-1) === name) stack.pop();
    else drop.push([m.index!, m.index! + whole.length]);
  }
  let out = body;
  for (const [a, b] of drop.reverse()) out = out.slice(0, a) + out.slice(b);
  return out + stack.reverse().map((n) => `\n\n</${n}>`).join("");
}

async function compile(body: string, file: string) {
  const { default: Content } = await evaluate(body, {
    ...runtime,
    remarkPlugins: [remarkGfm, remarkAlifta(body, file)],
  });
  return <Content components={components} />;
}

/** `file` is the path under mdx/ (e.g. vol05/…/033-….mdx), the key of per-place references. */
export async function renderMdx(body: string, file: string, where = file) {
  try {
    return await compile(body, file);
  } catch (first) {
    try {
      const out = await compile(balanceTags(body), file);
      console.warn(`[mdx] repaired unbalanced tags: ${where}`);
      return out;
    } catch {
      console.warn(`[mdx] rendering as plain text: ${where}: ${(first as Error).message}`);
      const plain = body.replace(/<\/?[A-Z][^>]*>/g, "");
      return (
        <>
          {plain.split(/\n{2,}/).map((p, i) => (
            <p key={i}>{p}</p>
          ))}
        </>
      );
    }
  }
}

/** Distinct verse references of a body, for structured data. */
export function quranCitations(body: string, file: string): string[] {
  const out = new Set<string>();
  let n = 0;
  for (const m of body.matchAll(/<Quran(\s[^>]*)?>([\s\S]*?)<\/Quran>/g)) {
    const v = REFS.byPlace[`${file}#${n++}`] ?? REFS.byKey[quoteKey(m[2])];
    if (v) out.add(v);
  }
  return [...out];
}
