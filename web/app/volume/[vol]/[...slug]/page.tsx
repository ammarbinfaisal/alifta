import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Divider } from "@/components/ornament";
import { availableVolumes, childrenOf, entryHref, getDoc, getEntries, neighbours, volumeHref } from "@/lib/content";
import { quranCitations, renderMdx } from "@/lib/render";
import { fatwaLd, ldJson } from "@/lib/site";

/** First ~160 characters of the answer, as plain text, for the meta description. */
function summary(body: string): string {
  const text = body
    .replace(/<PageMarker[^>]*\/>/g, " ")
    .replace(/<\/?[A-Z][^>]*>/g, " ")
    .replace(/\|[^\n]*\|/g, " ")
    .replace(/[*_#>]/g, "")
    .replace(/\\`|`/g, "‘")
    .replace(/\\/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (text.length <= 160) return text;
  const cut = text.slice(0, 160);
  return cut.slice(0, cut.lastIndexOf(" ")) + "…";
}

export const dynamicParams = false;

export function generateStaticParams() {
  return availableVolumes().flatMap((v) => getEntries(v).map((e) => ({ vol: String(v), slug: e.slug })));
}

export async function generateMetadata({ params }: PageProps<"/volume/[vol]/[...slug]">): Promise<Metadata> {
  const { vol, slug } = await params;
  const doc = getDoc(+vol, slug);
  if (!doc) return {};
  const description = summary(doc.body) || `${doc.title} — Majmoo‘ al-Fatawa of Ibn Baz, volume ${vol}.`;
  const url = entryHref(doc) + "/";
  return {
    title: doc.title,
    description,
    alternates: { canonical: url },
    openGraph: { type: "article", url, title: doc.title, description, section: `Volume ${vol}` },
    twitter: { title: doc.title, description },
  };
}

export default async function DocPage({ params }: PageProps<"/volume/[vol]/[...slug]">) {
  const { vol, slug } = await params;
  const v = Number(vol);
  const doc = getDoc(v, slug);
  if (!doc) notFound();
  const { prev, next } = neighbours(v, slug);
  const kids = doc.hasChildren ? childrenOf(v, slug) : [];
  const content = await renderMdx(doc.body, doc.file, entryHref(doc));
  const cite = `Majmoo‘ al-Fatawa of Ibn Baz, vol. ${v}${doc.pages ? `, p. ${doc.pages}` : ""}`;
  const ld = fatwaLd({
    title: doc.title,
    path: entryHref(doc) + "/",
    description: summary(doc.body),
    volume: v,
    pages: doc.pages,
    isQa: doc.body.includes("<Question"),
    citations: quranCitations(doc.body, doc.file),
    crumbs: [
      { name: "All volumes", path: "/" },
      { name: `Volume ${v}`, path: volumeHref(v) + "/" },
      ...doc.parents.map((p) => ({ name: p.title, path: p.href + "/" })),
      { name: doc.title, path: entryHref(doc) + "/" },
    ],
  });

  return (
    <article className="doc">
      <script type="application/ld+json" dangerouslySetInnerHTML={ldJson(ld)} />
      <nav aria-label="Breadcrumb" className="crumbs">
        <Link href={volumeHref(v)}>Volume {v}</Link>
        {doc.parents.map((p) => (
          <span key={p.href}>
            <span className="crumb-sep" aria-hidden="true">
              ›
            </span>
            <Link href={p.href}>{p.title}</Link>
          </span>
        ))}
      </nav>

      <header className="doc-head">
        <p className="eyebrow">
          Volume {v}
          {doc.pages && <> · page {doc.pages}</>}
        </p>
        <h1 className="doc-title" data-pagefind-meta="title">
          {doc.title}
        </h1>
        <Divider />
      </header>

      <div className="prose" data-pagefind-body>
        <span hidden data-pagefind-meta="volume">
          {v}
        </span>
        {doc.pages && (
          <span hidden data-pagefind-meta="pages">
            {doc.pages}
          </span>
        )}
        <span hidden data-pagefind-filter="volume">
          {v}
        </span>
        {content}
      </div>

      {kids.length > 0 && (
        <nav className="subsections" aria-labelledby="in-section">
          <h2 id="in-section" className="section-title">
            In this section
          </h2>
          <ol className="toc">
            {kids.map((k) => (
              <li key={k.slug.join("/")}>
                <Link href={entryHref(k)} className="toc-link">
                  <span className="toc-title">{k.title}</span>
                  {k.pages && <span className="toc-pages">{k.pages}</span>}
                </Link>
              </li>
            ))}
          </ol>
        </nav>
      )}

      <p className="cite">
        <span className="cite-label">Cite</span> {cite}
      </p>

      <nav className="pager" aria-label="Previous and next">
        {prev ? (
          <Link href={entryHref(prev)} rel="prev" className="pager-link">
            <span className="pager-dir">← Previous</span>
            <span className="pager-title">{prev.title}</span>
          </Link>
        ) : (
          <span />
        )}
        {next ? (
          <Link href={entryHref(next)} rel="next" className="pager-link pager-link--next">
            <span className="pager-dir">Next →</span>
            <span className="pager-title">{next.title}</span>
          </Link>
        ) : (
          <span />
        )}
      </nav>
    </article>
  );
}
