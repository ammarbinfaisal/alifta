"use client";
// Full-text search over the static Pagefind index (built after `next build` into out/pagefind).
import { useEffect, useRef, useState } from "react";

type Result = { url: string; excerpt: string; meta: { title?: string; volume?: string; pages?: string } };
type Pagefind = {
  options: (o: object) => Promise<void>;
  debouncedSearch: (q: string, o?: object, ms?: number) => Promise<{ results: { data: () => Promise<Result> }[] } | null>;
};

let loader: Promise<Pagefind | null> | null = null;
function loadPagefind(): Promise<Pagefind | null> {
  // A runtime URL the bundler must not try to resolve.
  const load = new Function("u", "return import(u)") as (u: string) => Promise<Pagefind>;
  loader ??= load("/pagefind/pagefind.js")
    .then(async (pf) => {
      await pf.options({ excerptLength: 28 });
      return pf;
    })
    .catch(() => null);
  return loader;
}

export function SearchBox({ autoFocus = false, initial = "" }: { autoFocus?: boolean; initial?: string }) {
  return (
    <form className="searchbox" action="/search/" method="get" role="search">
      <label htmlFor="q" className="sr-only">
        Search the fatwas
      </label>
      <svg width="20" height="20" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6">
        <circle cx="10.5" cy="10.5" r="6.5" />
        <path d="m15.5 15.5 5 5" />
      </svg>
      <input
        id="q"
        name="q"
        type="search"
        defaultValue={initial}
        autoFocus={autoFocus}
        placeholder="Ask about a ruling — e.g. shortening prayer while travelling"
        autoComplete="off"
      />
      <button type="submit">Search</button>
    </form>
  );
}

export function SearchResults() {
  const [q, setQ] = useState("");
  const [results, setResults] = useState<Result[] | null>(null);
  const [state, setState] = useState<"idle" | "loading" | "ready" | "unavailable">("idle");
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const initial = new URLSearchParams(window.location.search).get("q") ?? "";
    setQ(initial);
    input.current?.focus();
  }, []);

  useEffect(() => {
    let live = true;
    const url = new URL(window.location.href);
    if (q) url.searchParams.set("q", q);
    else url.searchParams.delete("q");
    window.history.replaceState(null, "", url);
    if (!q.trim()) {
      setResults(null);
      return;
    }
    setState("loading");
    loadPagefind().then(async (pf) => {
      if (!pf) return live && setState("unavailable");
      const search = await pf.debouncedSearch(q, {}, 250);
      if (!search || !live) return; // superseded by a newer keystroke
      const data = await Promise.all(search.results.slice(0, 20).map((r) => r.data()));
      if (live) {
        setResults(data);
        setState("ready");
      }
    });
    return () => {
      live = false;
    };
  }, [q]);

  return (
    <div className="search-page">
      <div className="searchbox">
        <label htmlFor="sq" className="sr-only">
          Search the fatwas
        </label>
        <svg width="20" height="20" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6">
          <circle cx="10.5" cy="10.5" r="6.5" />
          <path d="m15.5 15.5 5 5" />
        </svg>
        <input
          id="sq"
          ref={input}
          type="search"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Ask about a ruling — e.g. Zakah on gold jewellery"
          autoComplete="off"
        />
      </div>

      <div aria-live="polite" className="search-status">
        {state === "unavailable" && <p>The search index is built with the site and is not available in development.</p>}
        {state === "ready" && results && (
          <p>{results.length === 0 ? `No fatwas match “${q}”.` : `${results.length === 20 ? "Top 20" : results.length} results for “${q}”`}</p>
        )}
      </div>

      {results && results.length > 0 && (
        <ol className="results">
          {results.map((r) => (
            <li key={r.url}>
              <a href={r.url}>
                <span className="result-meta">
                  Volume {r.meta.volume}
                  {r.meta.pages ? ` · p. ${r.meta.pages}` : ""}
                </span>
                <span className="result-title">{r.meta.title}</span>
                <span className="result-excerpt" dangerouslySetInnerHTML={{ __html: r.excerpt }} />
              </a>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
