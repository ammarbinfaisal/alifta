import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Band } from "@/components/ornament";
import {
  PDF_PAGES,
  arabicNumeral,
  availableVolumes,
  cleanTitle,
  entryHref,
  getToc,
  volumeHref,
  volumeProgress,
  volumeTopics,
  type TocSection,
} from "@/lib/content";
import { ldJson, volumeLd } from "@/lib/site";

export const dynamicParams = false;

export function generateStaticParams() {
  return availableVolumes().map((v) => ({ vol: String(v) }));
}

export async function generateMetadata({ params }: PageProps<"/volume/[vol]">): Promise<Metadata> {
  const { vol } = await params;
  const topics = volumeTopics(+vol, 6);
  const title = `Volume ${vol}: ${topics.slice(0, 3).join(", ")}`;
  const description = `Fatwas of Shaykh Ibn Baz in volume ${vol} of Majmoo‘ al-Fatawa: ${topics.join("; ")}. Full contents with printed page numbers.`;
  const url = volumeHref(+vol) + "/";
  return {
    title,
    description,
    alternates: { canonical: url },
    openGraph: { type: "book", url, title, description },
    twitter: { title, description },
  };
}

function pages(s: TocSection) {
  const [a, b] = s.book_pages ?? [null, null];
  if (a == null) return null;
  return b != null && b !== a ? `${a}–${b}` : String(a);
}

function Tree({ sections, volume, depth = 0 }: { sections: TocSection[]; volume: number; depth?: number }) {
  return (
    <ol className={`toc toc--d${depth}`}>
      {sections.map((s) => {
        const slug = s.path.replace(/\.mdx$/, "").replace(/\/index$/, "").split("/");
        const p = pages(s);
        return (
          <li key={s.path}>
            <Link href={entryHref({ volume, slug })} className="toc-link">
              <span className="toc-title">{cleanTitle(s.title)}</span>
              {p && <span className="toc-pages">{p}</span>}
            </Link>
            {s.children && s.children.length > 0 && <Tree sections={s.children} volume={volume} depth={depth + 1} />}
          </li>
        );
      })}
    </ol>
  );
}

export default async function VolumePage({ params }: PageProps<"/volume/[vol]">) {
  const { vol } = await params;
  const v = Number(vol);
  const toc = getToc(v);
  if (!toc) notFound();
  const total = PDF_PAGES[v - 1];
  const partial = volumeProgress(v);

  return (
    <article className="volume">
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={ldJson(volumeLd(v, volumeHref(v) + "/", volumeTopics(v, 8), total))}
      />
      <nav aria-label="Breadcrumb" className="crumbs">
        <Link href="/">All volumes</Link>
      </nav>
      <header className="vol-head">
        <Band id={`vol-band-${v}`} />
        <p className="vol-head-ar" lang="ar" aria-hidden="true">
          المجلد {arabicNumeral(v)}
        </p>
        <h1 className="vol-head-title">Volume {v}</h1>
        <p className="vol-head-topics">{volumeTopics(v, 5).join(" · ")}</p>
        <Band id={`vol-band-${v}-b`} />
      </header>
      {partial && (
        <p className="notice">
          Transcription of this volume is in progress: {partial.done} of {partial.total} pages so far.
        </p>
      )}
      <h2 className="section-title">Contents</h2>
      <Tree sections={toc.sections} volume={v} />
    </article>
  );
}
