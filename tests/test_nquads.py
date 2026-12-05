from pathlib import Path

from aife import nquads

PAGE = "<http://jobs.example/1>"


def quads(*rows: str) -> list[str]:
    return [f"{r} {PAGE} ." for r in rows]


def test_parse_decodes_escapes_and_keeps_graph_label() -> None:
    line = r'_:b0 <http://schema.org/title> "Ing\u00E9nieur \"Lead\"\nC:\\new"@fr <http://x/p> .'
    assert nquads.parse(line) == ("_:b0", "title", 'Ing\u00e9nieur "Lead"\nC:\\new', "http://x/p")


def test_parse_rejects_malformed_lines() -> None:
    assert nquads.parse("not a quad") is None


def test_blank_node_posting_resolves_organization_and_country() -> None:
    lines = quads(
        "_:p <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://schema.org/JobPosting>",
        '_:p <http://schema.org/title> "Data Scientist"',
        '_:p <http://schema.org/description> "Build models"',
        '_:p <http://schema.org/datePosted> "2023-04-01"',
        '_:p <http://schema.org/inLanguage> "en-US"',
        "_:p <http://schema.org/hiringOrganization> _:o",
        '_:o <http://schema.org/name> "Acme GmbH"',
        "_:p <http://schema.org/jobLocation> _:l",
        "_:l <http://schema.org/address> _:a",
        '_:a <http://schema.org/addressCountry> "DE"',
        "_:w <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://schema.org/WebSite>",
    )
    (posting,) = nquads.postings(lines)
    assert posting == nquads.Posting(
        url="http://jobs.example/1",
        title="Data Scientist",
        description="Build models",
        organization="Acme GmbH",
        date_posted="2023-04-01",
        country="DE",
        language="en-US",
    )


def test_literal_organization_and_page_boundaries() -> None:
    first = quads(
        "_:p <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://schema.org/JobPosting>",
        '_:p <http://schema.org/hiringOrganization> "Literal Ltd"',
    )
    second = [line.replace("jobs.example/1", "jobs.example/2") for line in first]
    found = list(nquads.postings(first + second))
    assert [p.url for p in found] == ["http://jobs.example/1", "http://jobs.example/2"]
    assert all(p.organization == "Literal Ltd" for p in found)


def test_real_wdc_excerpts(sample_dir: Path) -> None:
    for name, postings, titled in (
        ("wdc-2023-12-jobposting.nq.gz", 62, 62),
        ("wdc-2024-12-jobposting.nq.gz", 200, 126),
    ):
        found = list(nquads.read(sample_dir / name))
        assert len(found) == postings
        assert sum(bool(p.title) for p in found) == titled
        assert all(p.url.startswith("http") for p in found)
