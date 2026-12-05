"""Corpus construction, entity canonicalization and sample extraction (paper section 4.1, App. B)."""

from __future__ import annotations

import hashlib
import html
import json
import re
from dataclasses import asdict
from functools import cache
from importlib import resources
from pathlib import Path

import pandas as pd
import pycountry
from pydantic import BaseModel

from aife import nquads
from aife.llm import Teacher, prompt

UNKNOWN = "UNKNOWN"
_TAG = re.compile(r"<[^>]+>")
_TOKEN = re.compile(r"\w+|[^\w\s]")


def clean(text: str) -> str:
    """Strip HTML (WDC descriptions are often entity-escaped HTML) and collapse whitespace."""
    text = _TAG.sub(" ", html.unescape(html.unescape(text)))
    return " ".join(_TAG.sub(" ", text).split())


def token_count(text: str) -> int:
    return len(_TOKEN.findall(text))


@cache
def economies() -> pd.DataFrame:
    """ISO country table with UN M49 economy group and World Bank FY2024 income group."""
    with resources.files("aife.data").joinpath("economies.csv").open(encoding="utf-8") as handle:
        return pd.read_csv(handle, keep_default_na=False).set_index("iso2")


def country_code(raw: str) -> str:
    """ISO 3166 alpha-2 code for a schema.org addressCountry value, or an empty string."""
    raw = raw.strip()
    try:
        return str(pycountry.countries.lookup(raw).alpha_2) if raw else ""
    except LookupError:
        return ""


def build(inputs: list[tuple[int, Path]]) -> pd.DataFrame:
    """Read (release year, N-Quads file) pairs into one deduplicated postings table.

    The year is the year of ``datePosted`` when it parses to a date no later than the release, and
    the release year otherwise. Deduplication is on the (title, description, hiringOrganization)
    triple; the first occurrence is kept.
    """
    frames = []
    for release, path in inputs:
        frame = pd.DataFrame([asdict(p) for p in nquads.read(path)])
        if frame.empty:
            continue
        frame["release"] = release
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    for column in ("title", "description", "organization"):
        df[column] = df[column].map(clean)
    df = df[df.description != ""].drop_duplicates(["title", "description", "organization"])
    posted = pd.to_datetime(df.date_posted, errors="coerce", utc=True, format="mixed").dt.year
    df["year"] = posted.where(posted.between(1995, df.release), df.release).astype(int)
    df["country"] = df.country.map(country_code)
    df["language"] = df.language.str.lower().str[:2]
    df["tokens"] = (df.title + " " + df.description).map(token_count)
    key = df.title + "\x1f" + df.description + "\x1f" + df.organization
    df.insert(0, "posting_id", key.map(lambda k: hashlib.sha1(k.encode()).hexdigest()[:16]))
    return df.drop(columns="date_posted").reset_index(drop=True)


class Canonical(BaseModel):
    """Appendix B output format."""

    canonical_name: str
    notes: str = ""


def canonicalize(names: list[str], teacher: Teacher) -> pd.DataFrame:
    """Map raw employer-name strings to legal entity names with the Appendix B prompt.

    Each string is sent on its own as a one-element JSON array, which keeps every mapping
    independent (instruction 6) and matches the single-object output format.
    """
    template = prompt("canonicalize")
    texts = [f"{template}\n{json.dumps([n], ensure_ascii=False)}" for n in names]
    answers = teacher.ask_all(texts, Canonical)
    return pd.DataFrame(
        {
            "organization": names,
            "firm": [a.canonical_name.strip() if isinstance(a, Canonical) else UNKNOWN for a in answers],
            "notes": [a.notes if isinstance(a, Canonical) else "no valid response" for a in answers],
        }
    )


def link(postings: pd.DataFrame, crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Attach canonical firms to postings, dropping those whose employer resolved to UNKNOWN."""
    linked = postings.merge(crosswalk[["organization", "firm"]], on="organization", how="inner")
    return linked[linked.firm.str.upper() != UNKNOWN].reset_index(drop=True)


def longest(postings: pd.DataFrame) -> pd.DataFrame:
    """Longest-posting heuristic: the posting with the most tokens per canonical firm-year."""
    order = postings.sort_values(["tokens", "posting_id"], ascending=[False, True])
    return order.drop_duplicates(["firm", "year"]).sort_values(["firm", "year"]).reset_index(drop=True)
