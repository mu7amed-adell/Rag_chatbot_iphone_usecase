"""Parser tests; the real-PDF tests are skipped when the PDF is absent."""

from pathlib import Path

import pytest

from backend.ingestion.models import Block
from backend.ingestion.parsing.parser import Heading, _join, build_tree, normalize, parse_pdf

PDF = Path(__file__).resolve().parents[3] / "data" / "iphone_user_guide.pdf"


def para(text: str, page: int = 1) -> Block:
    return Block(kind="paragraph", page=page, parts=[text])


# --- unit ---------------------------------------------------------------------


def test_normalize_collapses_special_spaces():
    assert normalize("iPhone\u00a05s\u202f\u202f  rocks ") == "iPhone 5s rocks"


def test_join_keeps_hyphen_and_slash_wraps_tight():
    assert _join("built-", "in speaker") == "built-in speaker"
    assert _join("and/", "or") == "and/or"
    assert _join("the Home ", "button") == "the Home button"


def test_build_tree_nests_by_level_and_sets_paths():
    root = build_tree(
        [
            Heading(1, "Basics", 21),
            Heading(2, "Use apps", 21),
            para("intro", 21),
            Heading(3, "Start at home", 21),
            para("Tap an app", 21),
            Heading(2, "Search", 30),
            para("Drag down", 30),
        ],
        title="guide",
    )
    basics = root.children[0]
    use_apps, search = basics.children
    assert [c.title for c in basics.children] == ["Use apps", "Search"]
    assert use_apps.children[0].path == ("Basics", "Use apps", "Start at home")
    assert use_apps.blocks[0].text == "intro"
    assert search.page == 30


def test_build_tree_drops_cover_text_and_contents():
    root = build_tree(
        [para("iPhone User Guide"), Heading(1, "Contents", 2), para("8 iPhone overview", 2),
         Heading(1, "Basics", 21), para("body", 21)],
        title="guide",
    )
    assert root.blocks == []
    assert [c.title for c in root.children] == ["Basics"]


def test_page_end_covers_descendants():
    root = build_tree(
        [Heading(1, "A", 10), Heading(2, "B", 10), para("x", 12), Heading(3, "C", 13), para("y", 14)],
        title="guide",
    )
    assert root.children[0].page_end == 14


def test_list_block_renders_items():
    b = Block(kind="list", page=1, parts=["one", "two"])
    assert b.text == "- one\n- two"


# --- integration (real PDF) ------------------------------------------------------

requires_pdf = pytest.mark.skipif(not PDF.exists(), reason="guide PDF not present in data/")


@pytest.fixture(scope="module")
def tree():
    return parse_pdf(PDF)


@requires_pdf
def test_detects_all_chapters_and_sections(tree):
    levels = [s.level for s in tree.walk() if s.level]
    assert levels.count(1) == 36
    assert levels.count(2) == 212


@requires_pdf
def test_no_running_footer_or_badge_text(tree):
    texts = [b.text for s in tree.walk() for b in s.blocks]
    assert not any(t.startswith("Chapter ") and t[8:9].isdigit() for t in texts)
    assert "Appendix" not in texts


@requires_pdf
def test_lists_and_tables_are_recovered(tree):
    setup = next(s for s in tree.walk() if s.title == "Set up and activate iPhone")
    lst = next(b for b in setup.blocks if b.kind == "list")
    assert any(item.startswith("Signing in with or creating a free Apple ID") and item.endswith("and more)")
               for item in lst.parts)

    icons = next(s for s in tree.walk() if s.title == "Status icons")
    table = next(b for b in icons.blocks if b.kind == "table")
    assert table.header == "Status icon | What it means"
    assert table.parts[0].startswith("Cell signal: ")


@requires_pdf
def test_every_block_has_a_content_page(tree):
    pages = [b.page for s in tree.walk() for b in s.blocks]
    assert min(pages) >= 8 and max(pages) <= 162
