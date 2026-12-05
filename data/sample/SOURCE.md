# Sample data

## WDC excerpts

`wdc-2023-12-jobposting.nq.gz` and `wdc-2024-12-jobposting.nq.gz` are the first pages of two
Web Data Commons Schema.org class-specific files for `JobPosting`, downloaded on 2026-12-06:

| File | Source | Bytes requested | Pages kept | Quads | JobPosting nodes |
|---|---|---|---|---|---|
| `wdc-2023-12-jobposting.nq.gz` | `https://data.dws.informatik.uni-mannheim.de/structureddata/2023-12/quads/classspecific/JobPosting/part_0.gz` | 0-4,000,000 | first 60 graph labels | 3,397 | 62 |
| `wdc-2024-12-jobposting.nq.gz` | `https://data.dws.informatik.uni-mannheim.de/structureddata/2024-12/quads/classspecific/JobPosting/part_0.gz` | 0-4,000,000 | first 200 graph labels | 3,569 | 200 |

Each file was fetched with an HTTP range request, decompressed as far as the prefix allows, and cut
after the last quad of the N-th distinct graph label, so every page in the fixture is complete. The
quads are otherwise unchanged.

SHA-256:

```
4341d00bd1d29b52fd468d35ffdcaf74a09fce4d6578f0ffb8d3bd59ea3eca68  wdc-2023-12-jobposting.nq.gz
2f4328ec6ce2feb18b4684b1d48ab86566e5d56ae8caa35d7d75fb5209343b86  wdc-2024-12-jobposting.nq.gz
```

Web Data Commons extracts this markup from the Common Crawl, and its use is governed by the
[Common Crawl terms of use](https://commoncrawl.org/terms-of-use). The posting text belongs to the
sites that published it and is included here only so the pipeline can be run and tested end to end.

## Replayed teacher responses

`llm-responses.jsonl` holds one response per prompt for the sample run, keyed by the SHA-256 of the
model name and the full rendered prompt, in the format `aife.llm.Teacher` writes as its cache. The
sample configuration names its model `sample-fixture` and replays these responses offline.

They are not model output. Each of the 65 employer names was mapped to a legal entity or `UNKNOWN`
by following the Appendix B instructions, and each of the 38 longest postings was scored and
classified by following the Box 4.2.2 rubric and the Appendix C decision rules. They exist so the
whole pipeline runs without an API key. With a key, `aife teacher` under `configs/paper.toml`
sends the same prompts to Gemini and writes its own cache in the same format.
