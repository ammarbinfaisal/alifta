import type { Metadata } from "next";
import Link from "next/link";
import { Divider } from "@/components/ornament";
import { SearchBox } from "@/components/search";

export const metadata: Metadata = { title: "Page not found", robots: { index: false, follow: true } };

export default function NotFound() {
  return (
    <article className="search">
      <h1 className="doc-title">This page was not found</h1>
      <Divider />
      <p className="lede">
        It may belong to a volume still being transcribed. Try searching, or <Link href="/">browse the volumes</Link>.
      </p>
      <SearchBox />
    </article>
  );
}
