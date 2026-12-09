import pytest

from agml_agent import kb_wikipedia as kw


@pytest.mark.parametrize("wikitext, expect", [
    # the two cases found in the KB check (2026-12-07)
    ("a thousand-kernel weight of up to {{convert|60|g|oz|abbr=off}}.", "a thousand-kernel weight of up to 60 g."),
    ("cultivated barley of {{convert|0.5|in|cm}} in length", "cultivated barley of 0.5 in in length"),
    ("plants {{convert|2|-|4|ft|m}} tall", "plants 2–4 ft tall"),
    ("plants {{cvt|30|to|50|cm}} high", "plants 30 to 50 cm high"),
    ("a man {{convert|5|ft|6|in|cm}} tall", "a man 5 ft 6 in tall"),
    ("leaves {{convert|10|x|2|cm|in}}", "leaves 10 × 2 cm"),
    ("about {{convert|1,200|m|ft|sigfig=2}} above sea level", "about 1,200 m above sea level"),
    ("spikes {{nowrap|5–10 cm}} long", "spikes 5–10 cm long"),
    ("2{{ndash}}6 flowers", "2–6 flowers"),
    ("{{val|1.5|0.2|u=mm}} wide", "1.5 ± 0.2 mm wide"),
    ("{{frac|1|2}} inch", "1/2 inch"),
    # other templates are still removed
    ("Wheat{{citation needed|date=May 2020}} is a grass.", "Wheat is a grass."),
    ("{{Short description|A grass}}Wheat is a grass.", "Wheat is a grass."),
])
def test_templates_in_sentences(wikitext, expect):
    assert kw._plain(wikitext) == expect


def test_convert_without_a_number_is_dropped():
    assert kw._plain("height {{convert|lk=on}} unknown") == "height unknown"
