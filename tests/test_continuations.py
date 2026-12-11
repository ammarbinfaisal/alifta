import unittest
from types import SimpleNamespace

from alifta_mdx.checks import check_hygiene
from alifta_mdx.harness import Running, running_before, volume_issues
from alifta_mdx.mdx import MdxCompiler
from alifta_mdx.sections import join_pages
from alifta_mdx.source import SourcePage


class ContinuationTests(unittest.TestCase):
    def test_nested_continuations_across_three_pages(self):
        pages = [
            '<Quote by="Author" cont="next">\nHe said <Hadith cont="next">the first</Hadith>\n</Quote>',
            '<Quote cont="both">\n<Hadith cont="both">part and</Hadith>\n</Quote>',
            '<Quote cont="prev">\n<Hadith cont="prev">the second part.</Hadith> He continued.\n</Quote>',
        ]
        for i, page in enumerate(pages, 1):
            self.assertEqual([], check_hygiene(page, SourcePage(1, i, "scan", b"")))
        self.assertEqual({}, volume_issues(1, list(enumerate(pages, 1))))
        running = Running(prev_mdx=pages[0])
        self.assertEqual(["Quote", "Hadith"], running.context()["open_elements"])
        joined = join_pages(pages)
        self.assertEqual('<Quote by="Author">\nHe said <Hadith>the first part and the second part.</Hadith> '
                         'He continued.\n</Quote>', joined)
        self.assertIsNone(MdxCompiler().check(joined))

    def test_nested_same_name_pairs_with_its_own_closing_tag(self):
        pages = ['<Quote cont="next">\n<Quote>Earlier.</Quote>\n<Quote cont="next">Next</Quote>\n</Quote>',
                 '<Quote cont="prev">\n<Quote cont="prev"> line.</Quote>\n</Quote>']
        self.assertEqual([], check_hygiene(pages[0], SourcePage(1, 1, "scan", b"")))
        joined = join_pages(pages)
        self.assertEqual('<Quote>\n<Quote>Earlier.</Quote>\n<Quote>Next line.</Quote>\n</Quote>', joined)
        self.assertIsNone(MdxCompiler().check(joined))

    def test_block_join_keeps_paragraphs_and_unmatched_flags(self):
        joined = join_pages(['<Quote cont="both">before</Quote>',
                             '<Quote cont="both">\nafter\n\nA new paragraph.\n</Quote>'])
        self.assertEqual('<Quote cont="both">\nbefore after\n\nA new paragraph.\n</Quote>', joined)
        self.assertIsNone(MdxCompiler().check(joined))

    def test_still_flags_content_outside_the_continuation(self):
        bad = '<Hadith cont="next">one</Hadith> extra text'
        self.assertEqual(["cont"], [i.code for i in check_hygiene(bad, SourcePage(1, 1, "scan", b""))])
        parts = [(1, '<Quote cont="next">\n<Hadith cont="next">one</Hadith>\n</Quote>'),
                 (2, '<Quote cont="prev">two</Quote>')]
        self.assertEqual({1, 2}, set(volume_issues(1, parts)))
        self.assertEqual(parts[0][1] + "\n\n" + parts[1][1],
                         join_pages([p[1] for p in parts], page_numbers=[1, 3]))

    def test_blank_previous_page_does_not_supply_continuation_context(self):
        state = SimpleNamespace(page_mdx=lambda vol: [(1, '<Quote cont="next">One</Quote>')],
                                page=lambda vol, page: {"mdx": ""})
        self.assertNotIn("open_elements", running_before(state, 1, 3).context())


if __name__ == "__main__":
    unittest.main()
