// The renderer side of the harness's component vocabulary (alifta_mdx/config.py COMPONENTS).
import type { ReactNode } from "react";
import { Star } from "./ornament";

type P = { children?: ReactNode; block?: boolean; cont?: unknown };

const SURAHS = [
  "Al-Fatihah", "Al-Baqarah", "Al ʿImran", "An-Nisa'", "Al-Ma'idah", "Al-An'am", "Al-A'raf", "Al-Anfal", "At-Tawbah", "Yunus",
  "Hud", "Yusuf", "Ar-Ra'd", "Ibrahim", "Al-Hijr", "An-Nahl", "Al-Isra'", "Al-Kahf", "Maryam", "Ta-Ha",
  "Al-Anbiya'", "Al-Hajj", "Al-Mu'minun", "An-Nur", "Al-Furqan", "Ash-Shu'ara'", "An-Naml", "Al-Qasas", "Al-'Ankabut", "Ar-Rum",
  "Luqman", "As-Sajdah", "Al-Ahzab", "Saba'", "Fatir", "Ya-Sin", "As-Saffat", "Sad", "Az-Zumar", "Ghafir",
  "Fussilat", "Ash-Shura", "Az-Zukhruf", "Ad-Dukhan", "Al-Jathiyah", "Al-Ahqaf", "Muhammad", "Al-Fath", "Al-Hujurat", "Qaf",
  "Adh-Dhariyat", "At-Tur", "An-Najm", "Al-Qamar", "Ar-Rahman", "Al-Waqi'ah", "Al-Hadid", "Al-Mujadilah", "Al-Hashr", "Al-Mumtahanah",
  "As-Saff", "Al-Jumu'ah", "Al-Munafiqun", "At-Taghabun", "At-Talaq", "At-Tahrim", "Al-Mulk", "Al-Qalam", "Al-Haqqah", "Al-Ma'arij",
  "Nuh", "Al-Jinn", "Al-Muzzammil", "Al-Muddaththir", "Al-Qiyamah", "Al-Insan", "Al-Mursalat", "An-Naba'", "An-Nazi'at", "'Abasa",
  "At-Takwir", "Al-Infitar", "Al-Mutaffifin", "Al-Inshiqaq", "Al-Buruj", "At-Tariq", "Al-A'la", "Al-Ghashiyah", "Al-Fajr", "Al-Balad",
  "Ash-Shams", "Al-Layl", "Ad-Duha", "Ash-Sharh", "At-Tin", "Al-'Alaq", "Al-Qadr", "Al-Bayyinah", "Az-Zalzalah", "Al-'Adiyat",
  "Al-Qari'ah", "At-Takathur", "Al-'Asr", "Al-Humazah", "Al-Fil", "Quraysh", "Al-Ma'un", "Al-Kawthar", "Al-Kafirun", "An-Nasr",
  "Al-Masad", "Al-Ikhlas", "Al-Falaq", "An-Nas",
];

const tidy = (s?: string) => s?.replace(/\\?`/g, "‘");

/** "2:255" | "2:1-5" | "2:285-3:2" → a readable citation and a quran.tarteel.tv link. */
function verseLink(ref?: string): { label: string; href: string } | null {
  const m = ref?.match(/^(\d{1,3}):(\d{1,3})(?:-(?:(\d{1,3}):)?(\d{1,3}))?$/);
  if (!m) return null;
  const [, s1, a1, s2, a2] = m;
  const name = SURAHS[+s1 - 1];
  if (!name) return null;
  const end = a2 ? (s2 && s2 !== s1 ? ` – ${SURAHS[+s2 - 1] ?? ""} ${s2}:${a2}` : `–${a2}`) : "";
  return { label: `${name} ${s1}:${a1}${end}`, href: `https://quran.tarteel.tv/v/s/${s1}?verse=${s1}:${a1}` };
}

function VerseCite({ verse }: { verse?: string }) {
  const v = verseLink(verse);
  if (!v) return null;
  return (
    <a className="verse-link" href={v.href} target="_blank" rel="noopener" title="Read this verse on quran.tarteel.tv">
      {v.label}
    </a>
  );
}

// In English the bracket opens like "(": ﴾ U+FD3E opens, ﴿ U+FD3F closes.
const OPEN = "﴾";
const CLOSE = "﴿";

function Quran({ children, verse, block }: P & { verse?: string }) {
  if (block) {
    return (
      <figure className="quran quran--block">
        <blockquote>
          <span className="orn" aria-hidden="true">{OPEN}</span>
          {children}
          <span className="orn" aria-hidden="true">{CLOSE}</span>
        </blockquote>
        {verse && (
          <figcaption>
            <VerseCite verse={verse} />
          </figcaption>
        )}
      </figure>
    );
  }
  return (
    <>
      <q className="quran">
        <span className="orn" aria-hidden="true">{OPEN}</span>
        {children}
        <span className="orn" aria-hidden="true">{CLOSE}</span>
      </q>
      {verseLink(verse) && (
        <cite className="quran-src">
          {" "}
          (<VerseCite verse={verse} />)
        </cite>
      )}
    </>
  );
}

function Hadith({ children, source, narrator, block, quoted }: P & { source?: string; narrator?: string; quoted?: boolean }) {
  const by = [tidy(narrator) && `narrated by ${tidy(narrator)}`, tidy(source)].filter(Boolean).join(" · ");
  if (block) {
    return (
      <figure className={`hadith hadith--block${quoted ? " is-quoted" : ""}`}>
        <blockquote>{children}</blockquote>
        {by && <figcaption>{by}</figcaption>}
      </figure>
    );
  }
  return (
    <>
      <q className={`hadith${quoted ? " is-quoted" : ""}`}>{children}</q>
      {by && <cite className="hadith-src"> ({by})</cite>}
    </>
  );
}

function Quote({ children, by, type, block }: P & { by?: string; type?: string }) {
  const poetry = type === "poetry";
  if (block || poetry) {
    return (
      <figure className={`quote${poetry ? " quote--poetry" : ""}`}>
        <blockquote>{children}</blockquote>
        {by && <figcaption>{tidy(by)}</figcaption>}
      </figure>
    );
  }
  return <q className="quote">{children}</q>;
}

function Person({ children }: P) {
  return <span className="person">{children}</span>;
}

function Arabic({ children, block }: P) {
  const Tag = block ? "p" : "span";
  return (
    <Tag className={block ? "arabic arabic--block" : "arabic"} lang="ar" dir="rtl">
      {children}
    </Tag>
  );
}

function Basmala({ children }: P) {
  return (
    <div className="basmala">
      <p className="basmala-ar" lang="ar" dir="rtl" aria-hidden="true">
        بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ
      </p>
      <p className="basmala-en">{children}</p>
    </div>
  );
}

function PageMarker({ part, page, inline }: { part?: number; page?: number; inline?: boolean }) {
  if (page == null) return null;
  if (inline) {
    return (
      <span className="pm pm--inline" id={`p${page}`}>
        <a href={`#p${page}`} className="pm-label" aria-label={`Page ${page} of volume ${part} in the printed edition`}>
          p. {page}
        </a>
      </span>
    );
  }
  return (
    <div className="pm" id={`p${page}`} role="note" aria-label={`Page ${page} of volume ${part} in the printed edition`}>
      <a href={`#p${page}`} className="pm-label">
        <span className="pm-vol">vol. {part}</span> p. {page}
      </a>
    </div>
  );
}

function Question({ children, n }: P & { n?: string | number }) {
  return (
    <div className="question" id={n != null ? `q${n}` : undefined}>
      {children}
    </div>
  );
}

function Signature({ children }: P) {
  return (
    <div className="signature">
      <Star size={12} className="signature-star" />
      {children}
    </div>
  );
}

export const components = { Quran, Hadith, Quote, Person, Arabic, Basmala, PageMarker, Question, Signature };
