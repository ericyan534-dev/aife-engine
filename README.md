# AIFE Engine

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
  <img src=".github/assets/banner-light.svg" alt="AIFE Engine: Measuring firm-level AI adoption from online job postings." width="1200" height="200">
</picture>
</p>

<p align="center">
  <a href="https://github.com/ericyan534-dev/aife-engine/commits/main"><img src="https://img.shields.io/github/last-commit/ericyan534-dev/aife-engine?style=flat-square&labelColor=17181A&color=1F6F6B" alt="Last commit" height="20"></a>
  <a href="https://github.com/ericyan534-dev/aife-engine/stargazers"><img src="https://img.shields.io/github/stars/ericyan534-dev/aife-engine?style=flat-square&labelColor=17181A&color=1F6F6B" alt="Stars" height="20"></a>
  <a href="https://liqianyan.com/aife-engine/"><img src="https://img.shields.io/badge/paper-liqianyan.com-1F6F6B?style=flat-square&labelColor=17181A" alt="Paper" height="20"></a>
</p>

[![CI](https://github.com/ericyan534-dev/aife-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ericyan534-dev/aife-engine/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)

The AIFE Engine reads schema.org job postings from the Web Data Commons, scores each one for how
deeply the role engages with AI, and turns the scores into a firm-year panel that we use to
estimate and forecast how AI adoption shifts hiring between routine, complex and creative work.

Regeneron ISEF 2026 · [paper](https://liqianyan.com/aife-engine/) · Liqian Yan, Yintong Chen and Zichun Qiu

![The pipeline, stage by stage, with the command that runs each stage](docs/pipeline.svg)

Every box is one command, and every command maps to a section of the paper.
[`docs/PIPELINE.md`](docs/PIPELINE.md) lists all of them with the module and the tests behind each.

## What a score looks like

Two postings from the bundled sample, as `make sample` scores them. The teacher label is the
response replayed for the sample run (see [`data/sample/SOURCE.md`](data/sample/SOURCE.md)); the
student score is the output of the distilled model the run trains.

| Employer (canonical) | Posting | Teacher | Student |
|---|---|---|---|
| Deloitte Touche Tohmatsu Limited | *US E-Consulting – Workday Adaptive Planning – Manager.* "You will team with EERPS-Workday colleagues as well as members from the client team on comprehensive, large enterprise full-lifecycle implementation initiatives…" | AIFE 2, Complex: "Configures Workday Adaptive Planning, enterprise software with embedded forecasting features, without touching the underlying models." | 0.51, Complex |
| Deutsche Post AG | *Postbote für Pakete und Briefe (m/w/d).* "Werde Postbote für Pakete und Briefe in Ochsenhausen oder Berkheim…" | AIFE 0, Routine: "Letter and parcel delivery; no AI content." | 0.51, Complex |

The sample student is a two-layer ModernBERT trained on 26 postings in under a minute on a CPU, so
its scores sit near the sample mean. The full configuration trains ModernBERT-large on one teacher
label per firm-year.

The rubric runs from 0 (no AI in the role) through 1–3 (uses software with AI features) and 4–7
(applies AI tools to business problems) to 8–10 (builds and trains models). The prompt discounts any AI
buzzword that has no technical requirement behind it. The prompts are in
[`src/aife/prompts/`](src/aife/prompts/), word for word from Box 4.2.2 and Appendices B and C.

## Install

```bash
git clone https://github.com/ericyan534-dev/aife-engine && cd aife-engine
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make sample
```

`make sample` runs every stage on two real WDC excerpts (262 JobPosting nodes from the December 2023
and December 2024 releases) and writes everything to `out/sample/`. It takes about a minute on a
laptop and needs no API key and no GPU; CI runs it on every push.

## Run it

Each stage reads the previous stage's files. `--config` picks the settings: `configs/paper.toml`
holds every constant the paper fixes, and `configs/sample.toml` shrinks them for the sample run.

| Stage or exhibit | Command | Output | Data required |
|---|---|---|---|
| Corpus, dedup, year (§3, §4.1) | `aife corpus --input 2024=part_0.gz …` | `postings.csv` | WDC JobPosting N-Quads |
| Entity resolution (§4.1.1, App. B) | `aife canonicalize --postings postings.csv` | `crosswalk.csv` | Gemini access, or a replay cache |
| Longest posting per firm-year (§4.1.2) | `aife extract --postings … --crosswalk …` | `linked.csv`, `longest.csv` | crosswalk |
| Teacher labels (§4.2) | `aife teacher --postings longest.csv` | `teacher.csv` | Gemini access, or a replay cache |
| Gold standard (§4.4.1) | `aife gold-draw --set calibration\|evaluation` | coding template | linked corpus |
| Coder agreement (§4.4.2, App. E) | `aife gold-agree --coded …` | consensus labels, κ, ICC(2,1) | two coders' labels, third coder for disputes |
| Isotonic calibration (§4.4.4) | `aife calibrate --teacher … --consensus …` | `isotonic.json` | calibration consensus |
| Student (§4.3) | `aife student-train --calibration isotonic.json` | model directory | teacher labels |
| Corpus scores and [CLS] embeddings (§4.3.3) | `aife student-score --postings linked.csv` | `scores.csv`, `embeddings.npy` | trained student |
| Tables 1, 2 and 4, ECE (§4.6) | `aife evaluate --gold … --teacher … --student … --full …` | `evaluation.csv`, `-strata.csv`, `-tfidf.csv` | evaluation consensus |
| Table 3 ablations (§4.6.4) | `aife student-train` with `lam = 0`, another `backbone`, or no `--calibration` | model directories | teacher labels |
| Table 7, Figures 5-6 (§4.7) | `aife panel --postings linked.csv --scores scores.csv` | `panel.csv`, `descriptives.csv`, `figure5-6-descriptives.png`, `estimation-sample.csv` | scored corpus; `--firms` for NAICS, founding year, revenue |
| Tables 8, 9, 11, robustness (§5) | `aife estimate --panel estimation-sample.csv` | `table8-twfe.csv`, `table9-event-study.csv`, `robustness.csv`, `threshold-sweep.csv`, `causal.json` | estimation sample |
| Table 10 (§5.4) | `aife estimate … --occupations occupations.csv` | `table10-iv.csv` | postings coded to SOC occupations, from 2012 |
| Tables 13-16, early warnings (§6) | `aife forecast --panel … --postings … --scores … --embeddings … --causal causal.json` | `table13-granger.csv`, `table14-16-accuracy-coverage.csv`, `early-warnings.csv` | panel, embeddings, `causal.json` |
| Estimator validation | `aife validate-estimators`, `aife validate-forecast` | planted against estimated effects | none (simulated panels) |
| Model simulation | `aife theory` | `simulation-panels.png`, `growth-sensitivity.png`, `simulation_results.csv` | none |

At full scale the same commands take `--config configs/paper.toml` and the ten WDC releases from
2015 to 2024; each release's JobPosting files are listed at
`https://webdatacommons.org/structureddata/<release>/stats/schema_org_subsets.html`. The teacher
reads credentials from the environment (`GOOGLE_API_KEY`, or `GOOGLE_GENAI_USE_VERTEXAI=true` with
`GOOGLE_CLOUD_PROJECT`), prints the estimated cost of the calls it still has to make, appends every
validated response to a cache it resumes from, and stops at `budget_usd`. The student wants a GPU
with room for ModernBERT-large at 8,192 tokens.

## How the measure is built

**Records come from the graph, one page at a time.** WDC writes each JobPosting as a blank node
whose quads share the page URL as their graph label. The reader groups quads by that label and
follows blank nodes to the employer's name and the job's country, so memory stays bounded by one
page and every field traces back to its source URL.

**One posting per firm-year teaches; every posting is scored.** The teacher sees the longest
posting of each canonical firm in each year, which keeps high-volume hirers from dominating the
training set and gives the model the most detail per call. The student then scores the whole
corpus, and the firm's index is the mean of all its postings (equations 3 and 4).

**Humans sit between the two models.** Isotonic regression maps teacher scores onto human
consensus before distillation, so a systematic teacher bias is corrected once, upstream, instead of
being learned by the student.

**A failed response is dropped.** Each answer is validated against the output schema; one that
fails every retry leaves the posting unlabelled, because a default score would pull every firm's
mean toward it.

## The model behind the hypotheses

![Numerical simulation of the quality-ladder model](docs/figures/simulation-panels.png)

AI raises the productivity of R&D labour, χ(θ) = χ₀(1 + γθ), and displaces routine labour, whose
effective input falls to (1 − θ)L_R. Households split labour so that L_RD / L_R equals the relative
wage μχ(θ)/(1 − θ). `aife theory` solves that condition on the θ grid exactly as the original
MATLAB does and draws the four panels above; the tests check it against the MATLAB output to twelve
decimal places and against the closed form L_RD = r/(1 + r).

## Development

```bash
make check     # ruff format, ruff, mypy --strict, pytest with coverage
make figures   # redraw docs/pipeline.svg and docs/figures/
```

## Citation

```bibtex
@misc{yan2026aife,
  title  = {The {AIFE} Engine: A Computational Framework to Quantify and Forecast the Great Labor Reallocation},
  author = {Yan, Liqian and Chen, Yintong and Qiu, Zichun},
  year   = {2026},
  note   = {Regeneron International Science and Engineering Fair},
  url    = {https://liqianyan.com/aife-engine/}
}
```

Liqian Yan led the project and built the theoretical model and its simulation; Yintong Chen
designed the empirical strategy; Zichun Qiu built the data engineering and the teacher-student
pipeline. See [`CITATION.cff`](CITATION.cff).

## License

[Apache License 2.0](LICENSE).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <img src=".github/assets/divider-light.svg" alt="Decorative wave divider" width="1200" height="40">
</picture>
</p>
