# Majmoo' al-Fatawa (Ibn Baz): PDF → MDX

Converts the 30 English volumes in `pdfs/` into MDX organised by titles
(chapter → subchapter → section), keeping every element of the page:
Qur'an, hadith, quotes, names, Arabic, questions, signatures, and the printed
book's page numbers.

## Output

```
mdx/vol15/
  toc.json                         nested titles, paths, book-page ranges
  000-continued.mdx                text before the volume's first title
  001-the-book-of-fasting/         # chapter (has sub-titles -> folder)
    index.mdx                      chapter intro
    001-fasting-is-not-an-exclusive-feature.mdx   ## smallest section -> file
```

Each file is the smallest titled section; frontmatter carries `title`,
`volume`, `level`, `parents`, `number` and `book_pages`. PDF pages don't appear
anywhere; the only page reference is `<PageMarker part={15} page={105} />`,
the printed book's pagination, inline for citation.

### Components (the renderer must implement these)

| Component | Meaning | Attributes (only when printed) |
|---|---|---|
| `<Quran>` | Qur'an (green ﴿ ﴾ brackets) | `ref="4:65"`, `cont` |
| `<Hadith>` | hadith (blue-grey ⟮ ⟯ brackets) | `source`, `narrator`, `cont` |
| `<Quote>` | other quotations; `type="poetry"` for verse | `by`, `type`, `cont` |
| `<Person>` | highlighted name | |
| `<Arabic>` | Arabic script | |
| `<Basmala>` | "In the Name of Allah…" | |
| `<PageMarker />` | printed book page | `part`, `page` |
| `<Question>` | fatwa question | `n`, `cont` |
| `<Signature>` | signing block | `cont` |

`cont="prev|next|both"` remains only where an element continues across a
volume boundary; page-break splits inside a volume are healed on assembly.

## How it works

`alifta_mdx/` is an agentic harness around `hyde/kimi-k3.1-pro`
(reasoning effort `max`):

1. **Source**: render the page. Extract styled words and bracket positions
   from the PDF text layer where available. Scanned pages use the image.
2. **Convert**: the LLM sees the page image (plus the annotated text layer
   on vols 01–10), the previous page's verified MDX and running state
   (current titles, next article number, last book page), and a preview of
   the next page.
3. **Check**: validate MDX syntax and compilation, page-marker attributes,
   chrome, Arabic wrapping, and page-break flags. Compare embedded text and
   its roles directly where available. For scans, make a separate vision call
   using the conversion model to check wording, bracket roles, and printed page
   markers. A scan is skipped automatically only when its image is all white.
   For other scans, a blank result requires a vision pass and no visible marks
   outside the website bands.
4. **Repair**: validation failures go back to the LLM as concrete instructions (up to
   3 rounds); the best attempt is kept.
5. **Volume pass**: book-page continuity, article numbering and page-break
   pairs across pages; implicated pages get one more repair round.
6. **Tree**: pages are regrouped into `mdx/volNN/` after every page.
7. **Verify**: random sample → LLM judge + `reports/verify-*/index.html`
   (page image beside its MDX).

Everything is recorded in `work/state.sqlite` (pages, every attempt, volumes,
verifications).

## Publishing on Next.js

`mdx/` is the content root; copy or mount it into the site as-is.

- **Routes**: one page per `.mdx` file; the path without `.mdx` is the URL
  (`vol22/002-chapter-on-swearing-an-oath-of-talaq/001-43-ruling-on-…`).
  Folder `index.mdx` is the chapter page. Every segment is `[a-z0-9-]`.
- **Navigation**: `volNN/toc.json` lists every file in reading order, nested,
  with titles and book-page ranges. Use it for `generateStaticParams` and
  sidebars rather than walking the filesystem.
- **Frontmatter**: YAML (`gray-matter` or `remark-frontmatter`), with `title`,
  `volume`, `level`, `order` always present; `number`, `parents`,
  `book_pages` when known.
- **Body**: MDX 3 + `remark-gfm` (`next-mdx-remote/rsc` or `@next/mdx`).
  Provide the nine components in the table above; no others appear.
  `<Arabic>` should render with `dir="rtl" lang="ar"`.

`python -m alifta_mdx site-check` checks exactly this: it parses the
frontmatter with a YAML parser, evaluates every body with stub components
(an unknown tag or attribute fails), and checks that `toc.json` and the files
on disk agree. Run it before each publish.

## Running

```bash
python -m alifta_mdx run pdfs/*.pdf            # 2 volumes at a time; Ctrl+C pauses
python -m alifta_mdx run pdfs/*.pdf            # ...the same command resumes
python -m alifta_mdx status
python -m alifta_mdx pause                     # from another shell: stop after current pages
python -m alifta_mdx verify --sample 60
python -m alifta_mdx verify --kind scan --status failed --all  # review saved failed scan pages
python -m alifta_mdx verify --kind scan --status ok --sample 20
python -m alifta_mdx trial pdfs/*.pdf --windows 45   # pre-deploy test into trial/
ALIFTA_WORKDIR=trial python -m alifta_mdx status     # inspect the trial
```

Server: `./deploy.sh` syncs and installs; `./deploy.sh start` starts or
resumes the run in tmux session `alifta`.

Setup: `.env` with `HYDE_INFERENCE_API_KEY`; `pip install -r requirements.txt`;
`npm ci` in `tools/mdx-check`.
