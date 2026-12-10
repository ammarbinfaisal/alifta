import type { Metadata } from "next";
import Link from "next/link";
import { Band, Divider } from "@/components/ornament";
import { SearchBox } from "@/components/search";
import { VOLUME_COUNT, arabicNumeral, getToc, sectionCount, volumeHref, volumeProgress, volumeTopics } from "@/lib/content";

// The canonical lives here, not in the layout: inherited, it made every 404 claim to be "/".
export const metadata: Metadata = { alternates: { canonical: "/" } };

export default function Home() {
  const volumes = Array.from({ length: VOLUME_COUNT }, (_, i) => i + 1);
  return (
    <>
      <section className="hero">
        <Band id="hero-band" />
        <div className="cartouche">
          <p className="hero-ar" lang="ar" dir="rtl">
            مجموع فتاوى ومقالات متنوعة
          </p>
          <h1 className="hero-title">
            Majmoo‘ <span className="nowrap">al-Fatawa</span>
          </h1>
          <p className="hero-sub">
            The collected fatwas and treatises of Shaykh <span className="nowrap">‘Abdul-‘Aziz ibn ‘Abdullah</span> ibn Baz
          </p>
        </div>
        <Band id="hero-band-2" />
      </section>

      <section className="home-search" aria-labelledby="ask">
        <h2 id="ask" className="eyebrow">
          Find a ruling
        </h2>
        <SearchBox />
      </section>

      <Divider />

      <section aria-labelledby="vols" className="volumes">
        <h2 id="vols" className="section-title">
          The thirty volumes
        </h2>
        <ol className="vol-grid">
          {volumes.map((v) => {
            const toc = getToc(v);
            const topics = volumeTopics(v, 3);
            const partial = toc && volumeProgress(v);
            const inner = (
              <>
                <span className="vol-num">
                  <span className="vol-num-ar" lang="ar" aria-hidden="true">
                    {arabicNumeral(v)}
                  </span>
                  <span className="vol-num-en">Volume {v}</span>
                </span>
                {toc ? (
                  <>
                    <span className="vol-topics">{topics.join(" · ")}</span>
                    <span className="vol-meta">
                      {sectionCount(v)} sections
                      {partial ? ` · in progress` : ""}
                    </span>
                  </>
                ) : (
                  <span className="vol-meta">In preparation</span>
                )}
              </>
            );
            return (
              <li key={v} className={toc ? "vol-card" : "vol-card vol-card--pending"}>
                {toc ? <Link href={volumeHref(v)}>{inner}</Link> : <div>{inner}</div>}
              </li>
            );
          })}
        </ol>
      </section>
    </>
  );
}
