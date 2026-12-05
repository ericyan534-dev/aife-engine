"""Stream schema.org JobPosting records out of Web Data Commons N-Quads (paper section 3)."""

from __future__ import annotations

import gzip
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

_TERM = r'(<[^>]*>|_:\S+|"(?:[^"\\]|\\.)*"(?:@[\w-]+|\^\^<[^>]*>)?)'
_QUAD = re.compile(rf"^{_TERM}\s+{_TERM}\s+{_TERM}\s+(<[^>]*>|_:\S+)\s*\.\s*$")
_ESCAPE = re.compile(r"\\(u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8}|.)")
_SIMPLE = {"t": "\t", "b": "\b", "n": "\n", "r": "\r", "f": "\f", '"': '"', "'": "'", "\\": "\\"}


@dataclass(frozen=True)
class Posting:
    """One JobPosting node with the fields the paper uses."""

    url: str
    title: str
    description: str
    organization: str
    date_posted: str
    country: str
    language: str


def _unescape(match: re.Match[str]) -> str:
    code = match.group(1)
    return chr(int(code[1:], 16)) if code[0] in "uU" and len(code) > 1 else _SIMPLE.get(code, code)


def _term(raw: str) -> str:
    """Return an IRI without brackets, a literal's decoded lexical form, or a blank-node label."""
    if raw.startswith("<"):
        return raw[1:-1]
    if raw.startswith('"'):
        return _ESCAPE.sub(_unescape, raw[1 : raw.rindex('"')])
    return raw


def _local(iri: str) -> str:
    return re.split(r"[/#]", iri)[-1]


def parse(line: str) -> tuple[str, str, str, str] | None:
    """Split one N-Quads line into (subject, local predicate, object, graph label)."""
    match = _QUAD.match(line)
    if match is None:
        return None
    s, p, o, g = match.groups()
    return s, _local(p[1:-1]), _term(o), g[1:-1]


def _pages(lines: Iterable[str]) -> Iterator[tuple[str, list[tuple[str, str, str]]]]:
    """Group consecutive quads by graph label; WDC writes each page's quads contiguously."""
    graph, triples = "", list[tuple[str, str, str]]()
    for line in lines:
        quad = parse(line)
        if quad is None:
            continue
        if quad[3] != graph and triples:
            yield graph, triples
            triples = []
        graph = quad[3]
        triples.append(quad[:3])
    if triples:
        yield graph, triples


Nodes = dict[str, dict[str, list[str]]]


def _first(nodes: Nodes, node: str, *path: str) -> str:
    """First literal or IRI reached from ``node`` along ``path``, skipping nodes with properties."""
    values = [node]
    for prop in path:
        values = [v for n in values for v in nodes.get(n, {}).get(prop, [])]
    return next((v for v in values if v not in nodes), "")


def postings(lines: Iterable[str]) -> Iterator[Posting]:
    """Assemble every typed JobPosting node, resolving blank-node organizations and places."""
    for graph, triples in _pages(lines):
        nodes: Nodes = defaultdict(lambda: defaultdict(list))
        for s, p, o in triples:
            nodes[s][p].append(o)

        for subject, props in list(nodes.items()):
            if not any(_local(t) == "JobPosting" for t in props.get("type", [])):
                continue
            org = _first(nodes, subject, "hiringOrganization", "name") or _first(nodes, subject, "hiringOrganization")
            country = _first(nodes, subject, "jobLocation", "address", "addressCountry", "name")
            yield Posting(
                url=graph,
                title=_first(nodes, subject, "title"),
                description=_first(nodes, subject, "description"),
                organization=org,
                date_posted=_first(nodes, subject, "datePosted"),
                country=country or _first(nodes, subject, "jobLocation", "address", "addressCountry"),
                language=_first(nodes, subject, "inLanguage"),
            )


def read(path: Path) -> Iterator[Posting]:
    """Stream postings from a plain or gzip-compressed N-Quads file."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        yield from postings(handle)
