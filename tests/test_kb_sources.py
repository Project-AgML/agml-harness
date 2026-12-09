from agml_agent import kb_ontology, kb_papers, kb_wikipedia

OBO = """format-version: 1.2

[Term]
id: PO:0009051
name: spikelet
def: "An inflorescence axis (PO:0020122) that bears one or more florets." [POC:curators]
synonym: "espiguilla (Spanish, exact)" EXACT Spanish [POC:Maria_Alejandra_Gandolfo]
synonym: "grass spikelet" NARROW []
is_a: PO:0009081 ! inflorescence branch
relationship: part_of PO:0009049 ! inflorescence

[Term]
id: PO:0000000
name: old term
is_obsolete: true

[Typedef]
id: part_of
name: part of
"""

JATS = b"""<article><front><article-meta><title-group><article-title>Spike traits of bread wheat</article-title>
</title-group><abstract><p>Spikes had 15 to 25 spikelets.</p></abstract></article-meta></front>
<body><sec><title>Materials and methods</title><sec><title>Plant material</title>
<p>Plants were sown at 20 cm row spacing<xref ref-type="bibr">1</xref>.</p>
<p>See table.<table-wrap><label>Table 1</label><caption><p>Spike length (cm)</p></caption>
<table><tr><th>Cultivar</th><th>Length</th></tr><tr><td>A</td><td>9.5</td></tr></table></table-wrap></p>
</sec></sec></body></article>"""


def test_obo_terms_and_sections(tmp_path):
    f = tmp_path / "po.obo"
    f.write_text(OBO)
    ts = kb_ontology.terms(f)
    assert [t["id"][0] for t in ts] == ["PO:0009051"]  # obsolete term and typedef left out
    s = kb_ontology.term_section(ts[0])
    assert s["title"] == "spikelet" and s["heading"] == "PO:0009051"
    assert s["url"] == "http://purl.obolibrary.org/obo/PO_0009051"
    assert "Definition: An inflorescence axis (PO:0020122) that bears one or more florets." in s["text"]
    assert "Synonyms: grass spikelet." in s["text"] and "espiguilla" not in s["text"]
    assert "Is a: PO:0009081 (inflorescence branch)." in s["text"]
    assert "Part of: PO:0009049 (inflorescence)." in s["text"]


def test_jats_sections():
    title, secs = kb_papers.jats_sections(JATS)
    assert title == "Spike traits of bread wheat"
    d = dict(secs)
    assert d["Abstract"] == "Spikes had 15 to 25 spikelets."
    assert d["Materials and methods / Plant material"] == "Plants were sown at 20 cm row spacing.\nSee table."
    assert d["Table 1"] == "Spike length (cm)\nCultivar | Length\nA | 9.5"


def test_query_string():
    q = kb_papers.query_string(["bread wheat"], ["spike length", "awn length"], ["deep learning"])
    assert q == ('(TITLE:"bread wheat" OR ABSTRACT:"bread wheat") AND (ABSTRACT:"spike length" OR ABSTRACT:"awn length")'
                 ' AND OPEN_ACCESS:y AND IN_EPMC:y NOT (ABSTRACT:"deep learning")')


def test_wikipedia_botany_rule():
    page = ("<page><title>Spikelet</title><ns>0</ns><revision><text>A '''spikelet''' is a unit of a grass "
            "inflorescence, with one or more florets and two glumes at its base, found in all grasses and sedges."
            "\n[[Category:Plant morphology]]</text></revision></page>")
    arts, _, n = kb_wikipedia.parse_pages(page)
    assert n["botany"] == 1 and arts[0]["why"] == "botany"
    arts, _, n = kb_wikipedia.parse_pages(page.replace("Plant morphology", "Plant morphologists"))
    assert arts == []
