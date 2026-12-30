from conftest import PAGE, PAPER

from agml_viewer.kb_page import locate, page


def cut(texts, quote):
    return [texts[i][a:b] for place in locate(texts, [quote])[0] for i, a, b in place]


def test_locate_ignores_case_and_whitespace():
    assert cut(["Orange  pustules\nform on LEAVES."], "orange pustules form ON leaves") == \
        ["Orange  pustules\nform on LEAVES"]


def test_locate_over_two_sections():
    assert cut(["one two", "three four"], "two three") == ["two", "three"]


def test_locate_after_a_character_that_lowercases_to_two():
    assert cut(["İİ then wheat"], "wheat") == ["wheat"]


def test_locate_missing_or_empty():
    assert locate(["abc"], ["xyz", "  "]) == ([], ["xyz"])


def test_every_match_of_every_quote_in_reading_order():
    places, missing = locate(["rust on leaves, rust on stems", "no rust"], ["stems", "Rust", "smut"])
    assert places == [[(0, 0, 4)], [(0, 16, 20)], [(0, 24, 29)], [(1, 3, 7)]] and missing == ["smut"]


def test_overlapping_quotes_become_one_highlight():
    assert locate(["a b c d e"], ["b c d", "c", "d e"])[0] == [[(0, 2, 9)]]


def test_page_marks_the_quote(kb_root):
    p = page(kb_root, PAGE, ["pustules form on leaves", "varieties"])
    assert p["ok"] and p["title"] == "Wheat rust" and p["highlights"] == 2
    s = p["sections"][0]
    assert [s["text"][a:b] for a, b, n in s["marks"]] == ["pustules\nform on LEAVES"]
    assert p["sections"][1]["marks"] == [[14, 23, 1]]


def test_page_by_doi_without_a_quote(kb_root):
    p = page(kb_root, "doi:10.1000/xyz")
    assert p["url"] == PAPER and p["highlights"] == 0 and p["quotes_not_found"] == []


def test_page_says_when_the_quote_is_absent(kb_root):
    assert page(kb_root, PAGE, ["blue pustules"])["quotes_not_found"] == ["blue pustules"]


def test_missing_page_and_missing_kb(kb_root, tmp_path):
    assert page(kb_root, "https://nowhere.example")["ok"] is False
    assert page(tmp_path / "none", PAGE)["ok"] is False


def test_agrees_with_the_card_quote_check(kb_root):
    """The viewer highlights a quote exactly when the card validation accepts it."""
    from agml_agent.cards import check_quotes
    for quote in ("Orange pustules form", "leaves. use RESISTANT", "blue pustules"):
        errors = check_quotes({"sources": [{"ref": PAGE, "quote": quote}]}, kb_root / "kb.sqlite")
        assert bool(page(kb_root, PAGE, [quote])["highlights"]) is (not errors)
