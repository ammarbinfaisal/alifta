import type { Metadata } from "next";
import { SearchResults } from "@/components/search";

export const metadata: Metadata = {
  title: "Search the fatwas",
  description: "Search every transcribed volume of Majmoo‘ al-Fatawa of Ibn Baz by topic, word or phrase.",
  alternates: { canonical: "/search/" },
  robots: { index: false, follow: true },
};

export default function SearchPage() {
  return (
    <article className="search">
      <h1 className="doc-title">Search the fatwas</h1>
      <p className="lede">Search every transcribed volume by topic, word or phrase.</p>
      <SearchResults />
    </article>
  );
}
