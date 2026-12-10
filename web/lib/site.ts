// Site identity and structured-data builders. SITE_URL is a build-time setting
// (Coolify build arg / env); canonical URLs, the sitemap and JSON-LD all derive from it.
export const SITE_URL = (process.env.SITE_URL ?? process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000").replace(/\/$/, "");
export const SITE_NAME = "Majmoo‘ al-Fatawa of Ibn Baz";
export const SITE_DESCRIPTION =
  "The collected fatwas and treatises of Shaykh ‘Abdul-‘Aziz ibn ‘Abdullah ibn Baz in English: rulings on belief, prayer, fasting, Zakah, Hajj, trade, marriage and more, searchable and cited to the printed volumes.";
export const AUTHOR = {
  "@type": "Person",
  name: "‘Abdul-‘Aziz ibn ‘Abdullah ibn Baz",
  alternateName: ["Ibn Baz", "Shaykh Ibn Baz", "عبد العزيز بن عبد الله بن باز"],
  deathDate: "1999-05-13",
  sameAs: ["https://en.wikipedia.org/wiki/Abd_al-Aziz_ibn_Baz"],
} as const;

export const abs = (path: string) => `${SITE_URL}${path.startsWith("/") ? path : `/${path}`}`;

const COLLECTION_ID = abs("/#collection");

export function websiteLd() {
  return {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "WebSite",
        "@id": abs("/#website"),
        url: abs("/"),
        name: SITE_NAME,
        description: SITE_DESCRIPTION,
        inLanguage: "en",
        potentialAction: {
          "@type": "SearchAction",
          target: { "@type": "EntryPoint", urlTemplate: `${abs("/search/")}?q={search_term_string}` },
          "query-input": "required name=search_term_string",
        },
      },
      {
        "@type": "BookSeries",
        "@id": COLLECTION_ID,
        name: "Majmoo‘ Fatawa wa Maqalat Mutanawwi‘ah",
        alternateName: ["Majmoo‘ al-Fatawa of Ibn Baz", "مجموع فتاوى ومقالات متنوعة"],
        author: AUTHOR,
        inLanguage: "en",
        url: abs("/"),
      },
    ],
  };
}

export function breadcrumbLd(items: { name: string; path: string }[]) {
  return {
    "@type": "BreadcrumbList",
    itemListElement: items.map((it, i) => ({ "@type": "ListItem", position: i + 1, name: it.name, item: abs(it.path) })),
  };
}

export function volumeLd(v: number, path: string, topics: string[], printedPages: number) {
  return {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "Book",
        "@id": abs(`${path}#book`),
        name: `Majmoo‘ al-Fatawa of Ibn Baz — Volume ${v}`,
        volumeNumber: String(v),
        isPartOf: { "@id": COLLECTION_ID },
        author: AUTHOR,
        inLanguage: "en",
        url: abs(path),
        about: topics,
        numberOfPages: printedPages,
      },
      breadcrumbLd([
        { name: "All volumes", path: "/" },
        { name: `Volume ${v}`, path },
      ]),
    ],
  };
}

export function fatwaLd(o: {
  title: string;
  path: string;
  description: string;
  volume: number;
  pages: string | null;
  crumbs: { name: string; path: string }[];
  isQa: boolean;
  citations: string[];
}) {
  const [first, last] = (o.pages ?? "").split("–");
  return {
    "@context": "https://schema.org",
    "@graph": [
      {
        "@type": "Article",
        "@id": abs(`${o.path}#fatwa`),
        headline: o.title.length > 110 ? `${o.title.slice(0, 107)}…` : o.title,
        name: o.title,
        description: o.description,
        url: abs(o.path),
        mainEntityOfPage: abs(o.path),
        inLanguage: "en",
        author: AUTHOR,
        genre: o.isQa ? "Fatwa (question and answer)" : "Islamic jurisprudence",
        isPartOf: {
          "@type": "Book",
          "@id": abs(`/volume/${o.volume}/#book`),
          name: `Majmoo‘ al-Fatawa of Ibn Baz — Volume ${o.volume}`,
          volumeNumber: String(o.volume),
        },
        ...(first ? { pageStart: first, pageEnd: last ?? first, pagination: o.pages } : {}),
        ...(o.citations.length
          ? { citation: o.citations.slice(0, 20).map((c) => ({ "@type": "CreativeWork", name: `Qur’an ${c}` })) }
          : {}),
      },
      breadcrumbLd(o.crumbs),
    ],
  };
}

/** Serialize JSON-LD safely inside a <script> tag. */
export function ldJson(data: unknown) {
  return { __html: JSON.stringify(data).replace(/</g, "\\u003c") };
}
