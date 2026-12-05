import json
from pathlib import Path

import pandas as pd

from aife import corpus
from aife.llm import LLMConfig, Teacher


def test_clean_strips_escaped_html() -> None:
    assert corpus.clean("&lt;p&gt;Hello&amp;nbsp;<b>world</b>&lt;/p&gt;") == "Hello world"


def test_country_code() -> None:
    assert [corpus.country_code(c) for c in ("DE", "United States", "USA", "Atlantis", "")] == [
        "DE",
        "US",
        "US",
        "",
        "",
    ]


def test_build_dedups_and_assigns_years(sample_dir: Path) -> None:
    df = corpus.build(
        [(2023, sample_dir / "wdc-2023-12-jobposting.nq.gz"), (2024, sample_dir / "wdc-2024-12-jobposting.nq.gz")]
    )
    assert not df.duplicated(["title", "description", "organization"]).any()
    assert df.posting_id.is_unique
    assert (df.year <= df.release).all()
    assert (df.description != "").all()
    assert set(df.country) <= set(corpus.economies().index) | {""}


def test_link_and_longest() -> None:
    postings = pd.DataFrame(
        {
            "posting_id": ["a", "b", "c", "d"],
            "organization": ["Acme", "ACME Inc.", "Acme", "Nobody"],
            "year": [2023, 2023, 2024, 2023],
            "tokens": [10, 30, 5, 99],
        }
    )
    crosswalk = pd.DataFrame(
        {"organization": ["Acme", "ACME Inc.", "Nobody"], "firm": ["Acme Inc.", "Acme Inc.", "UNKNOWN"]}
    )
    linked = corpus.link(postings, crosswalk)
    assert set(linked.posting_id) == {"a", "b", "c"}
    assert list(corpus.longest(linked).posting_id) == ["b", "c"]


def test_canonicalize_sends_each_name_alone(tmp_path: Path) -> None:
    seen: list[str] = []

    def fake(text: str, schema: dict[str, object]) -> tuple[str, int, int]:
        seen.append(text.splitlines()[-1])
        name = json.loads(text.splitlines()[-1])[0]
        return json.dumps({"canonical_name": "UNKNOWN" if name == "?" else name.upper(), "notes": ""}), 10, 5

    out = corpus.canonicalize(["acme", "?"], Teacher(LLMConfig(workers=1), tmp_path / "c.jsonl", fake))
    assert seen == ['["acme"]', '["?"]']
    assert list(out.firm) == ["ACME", "UNKNOWN"]
