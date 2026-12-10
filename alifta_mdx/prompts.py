"""Prompts for the three LLM roles: converter, repairer, judge."""

from __future__ import annotations

import json
from typing import Optional

from .source import SourcePage

BLANK_SCAN = "BLANK_PAGE"

SYSTEM_PROMPT = r"""You convert one page of an English translation of "Majmoo' al-Fatawa" (Ibn Baz, from alifta.gov.sa) into MDX.

GOAL: reproduce EVERY piece of content on the page, verbatim, in reading order, with its semantic role marked using the components below. Never summarise, paraphrase, correct, translate, or add words. Keep the translator's spelling, punctuation and transliteration exactly (e.g. Shari`ah, Allâh, Qur’ân).

DROP ONLY the website chrome: the green "Kingdom of Saudi Arabia / Portal of the general Presidency..." banner, the dark footer "The General Presidency of Scholarly Research and Ifta'. All Rights Reserved.", and background watermarks.

COMPONENTS (use exactly these names; no others):
- <Quran ref="4:65">…</Quran>
  Qur'an text: enclosed in ornate brackets drawn in LIGHT GREEN ﴿ ﴾ (text usually blue). Put only the verse text inside (drop the ﴿ ﴾ glyphs). Set ref="surah:ayah" (or "surah:ayah-ayah") ONLY when the verse number is printed on the page (e.g. "(Surah Al-Nisa', 4: 65)" or "See V.2: 2"); converting a printed surah NAME to its number is fine. A surah name alone is insufficient. Printed reference text that sits inside the brackets stays inside the component; printed reference text outside stays outside.
- <Hadith source="Al-Bukhari and Muslim" narrator="Abu Hurayrah">…</Hadith>
  Words of the Prophet (peace be upon him), or a Hadith Qudsi: enclosed in brackets drawn in LIGHT BLUE-GREY ⟮ ⟯ (same shape as the Qur'an brackets, different colour; text usually blue), usually after "The Prophet (peace be upon him) said:". Put only the hadith text inside (drop the brackets). Set source / narrator ONLY if printed next to it (e.g. "(Agreed upon by Al-Bukhari and Muslim)" -> source="Al-Bukhari and Muslim"; "Abu Hurayrah reported that…" -> narrator="Abu Hurayrah"); the printed attribution text also stays in the normal text.
- <Quote by="Ibn Taymiyyah">…</Quote>
  Any other quotation: sayings of Companions or scholars, quoted passages from books, or an unbracketed quotation of a narration discussed in the surrounding prose. by= only if the speaker/author is stated.
- <Quote type="poetry">…</Quote>  Verse, often printed centred in two columns (two half-lines side by side). Write each verse as its own paragraph inside the Quote, the two half-lines joined with " / ", in reading order (right column after left).
- <Person>…</Person>  A person's name printed in blue that is NOT inside Qur'an/hadith brackets.

THE BRACKET COLOUR DECIDES, NOT THE TEXT COLOUR: green brackets = Quran, blue-grey brackets = Hadith. The site sometimes prints whole ordinary paragraphs (the scholar's own answer) in blue; blue text without brackets stays normal text (or <Person> for a highlighted name). Text inside brackets is wrapped even if it is a single phrase.
- <Arabic>…</Arabic>  Any run of Arabic script (e.g. صلى الله عليه وسلم), copied exactly.
- <Basmala>In the Name of Allah, the Most Gracious, the Most Merciful</Basmala>  The basmala line, text verbatim.
- <PageMarker part={15} page={105} />  For each green "(Part No. 15; Page No. 105)" marker, at the exact position where it appears. If a sentence continues across the marker, put the marker inline in the middle of that paragraph; otherwise on its own line.
- <Question n="9">…</Question>  A fatwa question, including an unnumbered letter that directly asks for a ruling. Include the letter's greeting if it is part of the question block. Keep any printed label ("Q 9:", "Q:", "Q.") verbatim and bold: **Q 9:**. n= only if numbered. The answer and the author's own account of a case are normal paragraphs; keep their printed emphasis and any answer label, such as **A:** / **Answer:**.
- <Signature>…</Signature>  The signing block at the end of a letter/fatwa (e.g. "Vice President of the Islamic University", "The Permanent Committee…", member names).

HEADINGS (titles are printed bold and centred):
- "# "   a BOOK / major part title, e.g. "The Book of Fasting", "Book of Tawhid".
- "## "  an article title: an individual fatwa, letter, lecture or treatise title, often numbered ("21- Timing of starting Sawm…", "184. The ruling on…"). Keep the number exactly as printed.
- "### " a sub-heading inside an article, including a standalone bold label that introduces a section.
Join a title printed over two lines into one heading. Do not put ** inside headings.

OTHER MARKDOWN:
- Bold that contrasts with its surroundings: **…**; italic: *…*. On a mixed-weight page, preserve an entire bold paragraph with **…**, including a bold case summary before the ruling. If a page's whole body is set in bold, that is the base font: write it as plain text.
- Numbered / bulleted lists, tables (GFM) and footnotes ([^1]) when present.
- Join lines into paragraphs; separate paragraphs with one blank line. Re-join words hyphenated at line ends.

NESTING: Quran, Hadith, Person and Arabic can appear inline inside a paragraph, Quote, Question or each other only as follows: Arabic may go anywhere; Person may go inside Quote/Question; a Quote may contain Quran/Hadith. If a narration contains a green-bracketed verse, close <Hadith> before <Quran> and open <Hadith> again after </Quran> for the rest of the narration up to its closing blue-grey bracket. Apply the same rule if a Qur'an span contains a blue-grey-bracketed Hadith.

PAGE BREAKS: you convert one page; context about the neighbouring pages is given for continuity.
- If this page STARTS in the middle of a Qur'an verse, hadith, quote, question or signature (e.g. it begins with a closing ﴾ or ⟯ but no opening bracket), wrap that fragment in the same component with cont="prev".
- If this page ENDS inside one (opening bracket with no closing bracket on this page), wrap it with cont="next".
- If it both starts and ends inside the same element, use cont="both".
- If the break is inside several nested elements, preserve their nesting and mark every continuing element. For example, if a Hadith inside a Quote breaks across pages, keep the Hadith inside the Quote on both pages and set the appropriate cont attribute on both tags. Keep all tags balanced on each page.
- Never transcribe text from the previous or next page; never invent text to complete a fragment.

MDX SAFETY:
- Attribute values are plain strings in double quotes, except PageMarker's numbers in braces.
- Escape literal curly braces as \{ and \}. Write a literal "<" as &lt;. No HTML comments.
- Output ONLY the MDX body: no frontmatter, no code fences, no commentary.
"""

TEXT_LAYER_NOTE = """This page has an embedded text layer, extracted from the PDF below. Treat it as the authoritative WORDING (copy from it to avoid misreading), and the image as the authority for LAYOUT, brackets and roles. Style runs are annotated:
  ﴿ … ﴾                Qur'an brackets   | detected from the page's coloured bracket images:
  ⟮ … ⟯                hadith brackets   | RELIABLE. Wrap exactly these spans in <Quran> / <Hadith>.
  [[blue]]…[[/blue]]   blue text (inside brackets, or a highlighted name, or occasionally ordinary body text)
  [[green]]…[[/green]] green book-page marker
  **…**                bold
Its ORDER can also differ from reading order (e.g. two-column poetry may appear at the end): follow the image for order.{bold_note}

<text_layer>
{text}
</text_layer>"""

BOLD_NOTE = "\nNOTE: this page's body text is set in a bold font as its base style; that is not emphasis, so write it as plain text."


def context_block(ctx: dict) -> str:
    lines = ["CONTEXT FROM EARLIER PAGES (for continuity only; do NOT output any of it):"]
    if ctx.get("book"):
        lines.append(f'- Current book (# heading): "{ctx["book"]}"')
    if ctx.get("article"):
        lines.append(f'- Current article (## heading): "{ctx["article"]}"')
        if ctx.get("article_number") is not None:
            lines.append(f"  If this page starts a new numbered article, its number is probably {ctx['article_number'] + 1}.")
    if ctx.get("last_marker"):
        part, page = ctx["last_marker"]
        lines.append(f"- Last book-page marker so far: Part {part}, Page {page}. Markers on this page normally continue from Page {page + 1}; transcribe what is actually printed.")
    if ctx.get("open_elements"):
        wrappers = " then ".join(f"<{name}>" for name in ctx["open_elements"])
        lines.append(f'- The previous page ended inside {wrappers}, outermost first. If these elements continue here, preserve their nesting and mark each continuing wrapper with cont="prev".')
    elif ctx.get("prev_ends_mid_sentence"):
        lines.append("- The previous page ended mid-sentence; this page probably starts with the rest of that sentence (write it as a normal paragraph).")
    if len(lines) == 1:
        lines.append("- This is the first page converted in this volume.")
    return "\n".join(lines)


def convert_messages(src: SourcePage, ctx: dict, prev_image: Optional[dict],
                     next_preview: list[dict]) -> list[dict]:
    """Window of images: previous page (context), CURRENT page (convert this),
    top of the next page (context), plus the running text context."""
    content: list[dict] = [{"type": "text", "text": context_block(ctx)}]
    if prev_image:
        content += [{"type": "text", "text": "IMAGE 1 = PREVIOUS PAGE (already converted; for continuity only, do NOT transcribe it):"},
                    prev_image]
    if ctx.get("prev_mdx"):
        content.append({"type": "text", "text":
            "The verified MDX you produced for the PREVIOUS PAGE (follow the same conventions: heading levels, components, "
            "attribute style; if it ends with an element marked cont=\"next\", this page continues it):\n"
            "<previous_page_mdx>\n" + ctx["prev_mdx"] + "\n</previous_page_mdx>"})
    content += [{"type": "text", "text": f"IMAGE {2 if prev_image else 1} = CURRENT PAGE: volume {src.vol}, PDF page {src.pdf_page}. "
                                         "Convert THIS page, and only this page, to MDX."},
                {"type": "image_url", "image_url": {"url": src.image_data_url()}}]
    if src.annotated_text:
        content.append({"type": "text", "text": TEXT_LAYER_NOTE.format(
            text=src.annotated_text, bold_note=BOLD_NOTE if src.body_is_bold else "")})
    elif src.kind == "scan":
        content.append({"type": "text", "text":
                        f"If the current page has no book content after excluding the website chrome, "
                        f"return exactly {BLANK_SCAN}. A signature, partial line, title or green book-page "
                        "marker is book content even if it is the only thing on the page."})
    if next_preview:
        content.append({"type": "text", "text": "NEXT PAGE PREVIEW (top of the following page; only to judge whether the last "
                                                "sentence / element of THIS page continues; do NOT transcribe it):"})
        content += next_preview
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]


def repair_messages(base: list[dict], mdx: str, issues: list[dict], note: str = "") -> list[dict]:
    bullet = "\n".join(f"- [{i['severity']}] {i['message']}" for i in issues[:20])
    return base[:2] + [
        {"role": "assistant", "content": mdx},
        {"role": "user", "content":
            "Automated checks found problems with that MDX:\n" + bullet
            + (("\n" + note) if note else "")
            + "\n\nFix every problem by looking at the page again. Do not change anything that was already correct. "
              "Return the complete corrected MDX for the page, nothing else."},
    ]


JUDGE_PROMPT = """You are auditing an automated PDF-to-MDX conversion of one page of "Majmoo' al-Fatawa" (Ibn Baz). Compare the page image with the MDX very carefully, sentence by sentence.

The MDX is supposed to:
- contain every word on the page verbatim, in order (except the website banner/footer and watermark, which must be dropped);
- wrap Qur'an (blue text in ﴿ ﴾) in <Quran>, Prophetic hadith (blue text in ⟮ ⟯) in <Hadith>, other quotations in <Quote>, blue names in <Person>, Arabic script in <Arabic>, green "(Part No. X; Page No. Y)" markers as <PageMarker part={X} page={Y} />, fatwa questions in <Question>, signatures in <Signature>, the basmala in <Basmala>;
- use # for book titles, ## for article/fatwa titles, ### for sub-headings;
- set ref/source/narrator attributes only from what is printed;
- contain every green page marker with its printed part and page numbers, in position and order.

An empty MDX body passes only if the image has no book content. Outside the website banner/footer and background watermark, keep visible text even if it is only one word. For example, if the previous page ends with "May Allah grant us" and this page starts with "success!" above the dark footer, "success!" is the final word of the sentence and must be preserved. Use any preceding-page tail only to resolve such continuations. Check the visible image before reporting an omission or addition.

Report ONLY real defects. Respond with JSON only, no prose, matching:
{"verdict": "pass" | "minor" | "fail",
 "omissions": ["text on the page that is missing from the MDX"],
 "additions": ["text in the MDX that is not on the page"],
 "misclassified": [{"text": "...", "expected": "Quran|Hadith|Quote|Person|plain|heading|...", "got": "..."}],
 "wrong_attributes": ["..."],
 "structure": ["heading level / paragraphing / order problems"],
 "notes": "one short sentence"}
verdict: "pass" = faithful; "minor" = only cosmetic issues (a paragraph break, a missing italic); "fail" = any omission, addition, wrong text, or misclassified Qur'an/hadith."""


def judge_messages(image_url: str, mdx: str, previous_mdx: str = "") -> list[dict]:
    content = [{"type": "image_url", "image_url": {"url": image_url}}]
    if previous_mdx:
        content.append({"type": "text", "text":
                        "The end of the previous page, for continuity only. Judge only the printed content "
                        "in the current page image.\n<previous_page_mdx>\n" + previous_mdx[-1000:]
                        + "\n</previous_page_mdx>"})
    content.append({"type": "text", "text": "<mdx>\n" + mdx + "\n</mdx>"})
    return [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": content},
    ]


def parse_json_reply(text: str) -> Optional[dict]:
    text = text.replace("<|close|>", "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        report = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if report.get("verdict") not in ("pass", "minor", "fail"):
        return None
    report["notes"] = str(report.get("notes") or "")
    for key in ("omissions", "additions", "misclassified", "wrong_attributes", "structure"):
        findings = report.get(key)
        if not isinstance(findings, list):
            report[key] = [findings] if findings else []
    return report
