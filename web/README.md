# Majmoo' al-Fatawa — reading site

Static Next.js site over the converted volumes in `../mdx` (one page per section in each
volume's `toc.json`), with Pagefind search, Qur'an verse links to quran.tarteel.tv, and full
SEO output (canonical URLs, Open Graph, JSON-LD, sitemap.xml, robots.txt) generated at build.

```sh
scripts/sync-content.sh          # pull mdx/ + progress from the conversion server, refresh verse refs
npm run build                    # next build (SITE_URL defaults to https://alifta.xyz) -> out/, then pagefind indexes out/
npm run serve                    # preview out/ on :3210
```

- `data/quran-refs.json` comes from `python -m alifta_mdx quran-refs` (see `alifta_mdx/quranrefs.py`);
  the MDX `ref` attributes are not used, since most are Hilali-Khan cross-references.
- `data/progress.json` marks volumes still converting.
- Unbalanced component tags from section splits are repaired at render time and logged as `[mdx] repaired`.

## Deploy (Coolify)

Dockerfile build, base directory `/` (the image needs `mdx/` and `web/`), Dockerfile `/web/Dockerfile`,
port 80; domain alifta.xyz (`SITE_URL` build arg overrides). nginx serves `out/` (`web/nginx.conf`).

## Design

Warm paper and ink, Cormorant Garamond for display, Source Serif 4 for text, Amiri for Arabic.
Ornament (eight-pointed star, interlace band) only at structural moments. Qur'an in deep green
inside ornate brackets that open like "(" in English; hadith in indigo; printed-edition page numbers
in the margin. All text colours meet WCAG AA in both themes.
