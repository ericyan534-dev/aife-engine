# Pipeline map

Every stage of the manuscript, in paper order, with the code that implements it. Section and
equation numbers refer to *The AIFE Engine: A Computational Framework to Quantify and Forecast the
Great Labor Reallocation* ([paper](https://liqianyan.com/aife-engine/)). Constants the paper fixes
live in `configs/paper.toml`; `configs/sample.toml` scales them down for `make sample`.

![Pipeline](pipeline.svg)

`python scripts/pipeline_figure.py docs/pipeline.svg` redraws the figure above.

## Data engineering and corpus (§3, §4.1)

| # | Stage | Paper | Module | Command | Tests |
|---|---|---|---|---|---|
| D1 | WDC JobPosting N-Quads as input | §3 | `aife.nquads.read` | `aife corpus --input YEAR=PATH` | `test_nquads.py::test_real_wdc_excerpts` |
| D2 | Quad parsing and posting reassembly: graph label as provenance, typed `JobPosting` nodes, blank-node organizations and places, title, description, hiringOrganization, datePosted, jobLocation | §3 | `aife.nquads` | `aife corpus` | `test_nquads.py` |
| D3 | Deduplication on (title, description, hiringOrganization) | §4.1 | `aife.corpus.build` | `aife corpus` | `test_corpus.py::test_build_dedups_and_assigns_years` |
| D4 | Year assignment, January 2015 to December 2024 | §3 | `aife.corpus.build` | `aife corpus` | same |
| D5 | Entity canonicalization with the Appendix B prompt, UNKNOWN dropped | §4.1.1, App. B | `aife.corpus.canonicalize`, `aife.corpus.link`, `prompts/canonicalize.txt` | `aife canonicalize`, `aife extract` | `test_corpus.py::test_canonicalize_sends_each_name_alone`, `::test_link_and_longest` |
| D6 | Longest posting by token count per canonical firm-year | §4.1.2 | `aife.corpus.longest` | `aife extract` | `test_corpus.py::test_link_and_longest` |
| D7 | Firm covariates: age, NAICS, country, income group, revenue | §5.1, §5.5 | `aife.panel.build` (merges a firm table), `aife/data/economies.csv` | `aife panel --firms` | `test_panel.py::test_equations_3_and_4` |
| D8 | Occupation coding for the Bartik shares | §4.6.2, §5.4 | input to `aife.econ.bartik` | `aife estimate --occupations` | `test_econ.py::test_bartik_is_leave_one_out` |

## Teacher, student and calibration (§4.2-§4.5)

| # | Stage | Paper | Module | Command | Tests |
|---|---|---|---|---|---|
| M1 | Teacher decoding: Gemini 2.0 Flash, temperature 0, top-k 1, safety filters off, JSON mime type, no truncation | §4.2.1, App. C | `aife.llm.gemini`, `aife.teacher.render` | `aife teacher` | `test_llm.py::test_label_renders_whole_posting_and_drops_failures` |
| M2 | AIFE scoring prompt, integer 0-10 with reasoning | §4.2.2, Box 4.2.2 | `prompts/aife_score.txt`, `aife.teacher.Score` | `aife teacher` | `test_llm.py::test_prompts_match_the_manuscript` |
| M3 | Task-content prompt, Routine / Complex / Creative | §4.2.2, App. C | `prompts/task_category.txt`, `aife.teacher.Task` | `aife teacher` | same |
| M4 | ModernBERT-large student, [CLS] pooling, 2-layer GELU regression head (hidden 1,024), linear 3-way head, L = MSE + λ CE, λ = 1 | §4.3.1-4.3.2, eq. 1-2 | `aife.student.Student`, `aife.student.loss` | `aife student-train` | `test_student.py::test_loss_is_mse_plus_lambda_cross_entropy` |
| M5 | Training protocol: 70/15/15 split stratified by year and sector, AdamW 2e-5, 10% linear warmup, batch 32, weight decay 0.01, 3 epochs, early stopping patience 1 | §4.3.3, App. G | `aife.student.split`, `aife.student.train` | `aife student-train` | `test_student.py::test_split_is_70_15_15`, `::test_tiny_student_learns_and_round_trips` |
| M6 | 1,024-d [CLS] embeddings from the scoring pass | §4.3.3 | `aife.student.score` | `aife student-score --embeddings` | `test_student.py::test_tiny_student_learns_and_round_trips` |
| M7 | Gold standard: 500 per year, stratified on UN M49 economy × firm-size tercile × length tercile, one posting per firm-year, calibration and evaluation sets disjoint; two coders, κ on AIFE ≥ 5, ICC(2,1), third-coder adjudication above 1.5 points | §4.4.1-4.4.2, App. D-E | `aife.calibrate.draw`, `aife.calibrate.consensus`, `aife.calibrate.icc21` | `aife gold-draw`, `aife gold-agree` | `test_calibrate.py` |
| M8 | Iterative prompt refinement until accuracy ≥ 92%, ρ ≥ 0.88, MAE ≤ 0.95 | §4.4.3, App. F | the metrics of `aife evaluate` on the calibration set; prompts are files under version control | `aife evaluate` | `test_evaluate.py` |
| M9 | Isotonic calibration of teacher scores, fitted on the calibration set, applied before distillation | §4.4.4 | `aife.calibrate.fit`, `aife.calibrate.apply` | `aife calibrate`, `aife student-train --calibration` | `test_calibrate.py::test_isotonic_recovers_monotone_distortion` |
| M10 | Firm-year AIFE and task shares | §4.5, eq. 3-4 | `aife.panel.build` | `aife panel` | `test_panel.py::test_equations_3_and_4` |

## Evaluation (§4.6, App. H-J)

| # | Stage | Paper | Module | Command | Tests |
|---|---|---|---|---|---|
| E1 | Pearson, Spearman, MAE, RMSE, R²; accuracy, precision, recall, macro-F1, AUC at AIFE ≥ 5; BCa intervals; paired bootstrap against the full pipeline | §4.6.1 | `aife.evaluate.METRICS`, `aife.evaluate.score_table` | `aife evaluate` | `test_evaluate.py::test_metrics_against_references`, `::test_score_table_and_strata` |
| E2 | Baselines: KW-Dict (10·min(1, count/8)); TF-IDF 1-2 grams, 50k features, sublinear TF, ridge and L2 logistic with 5-fold CV on a 3,500/1,500 split; teacher only; student without calibration; full pipeline | §4.6.2 | `aife.evaluate.keyword_scores`, `aife.evaluate.tfidf_scores` | `aife evaluate` | `test_evaluate.py::test_keyword_scores_saturate_at_k`, `::test_tfidf_baseline_learns_from_text` |
| E3 | Ablations | §4.6.4 | configuration: `student.lam = 0` (no auxiliary loss), `student.backbone` (BERT-base, DistilBERT, DeBERTa-v3-base), `student-train` without `--calibration` (no HITL) | `aife student-train` | as M4-M5 |
| E4 | Stratified ρ by length, language, economy; ECE and MCE over 10 equal-width bins | §4.6.5-4.6.6, App. H | `aife.evaluate.strata_table`, `aife.calibrate.ece` | `aife evaluate` | `test_evaluate.py`, `test_calibrate.py` |
| E5 | Cost accounting | §4.6.7 | `aife.llm.Teacher.estimate_usd`, `Teacher.spent_usd`, `budget_usd` cap | `aife teacher` | `test_llm.py::test_cache_is_checkpoint_and_replay` |

## Descriptive evidence and causal analysis (§4.7, §5, App. K-Q)

| # | Stage | Paper | Module | Command | Tests |
|---|---|---|---|---|---|
| C1 | Yearly posting-weighted mean and P75 AIFE, task shares; Figures 5-6 | §4.7, Table 7 | `aife.panel.describe`, `aife.panel.figure` | `aife panel` | `test_panel.py::test_adoption_year_and_descriptives` |
| C2 | Estimation sample: ≥ 3 consecutive years, ≥ 5 postings per year, non-missing controls | §5.1, App. L | `aife.panel.restrict` | `aife panel` | `test_panel.py::test_restrict_keeps_three_year_runs_with_five_postings` |
| C3 | TWFE on lagged AIFE with firm and industry×year FE, firm-clustered SEs | §5.2, eq. 5, Table 8 | `aife.econ.twfe`, `aife.econ.table8` | `aife estimate` | `test_econ.py::test_twfe_recovers_planted_slope` |
| C4 | Pipeline bootstrap, 500 iterations | §5.1, App. M | not implemented (see below) | | |
| C5 | Event study, adoption = first year above the cross-sectional P75, k ∈ [−3, 3], k = −1 omitted | §5.3, eq. 6, Table 9 | `aife.econ.event_study` | `aife estimate` | `test_econ.py::test_event_study_and_callaway_santanna_recover_dynamics` |
| C6 | Callaway and Sant'Anna, not-yet-treated controls, event-time aggregation | §5.3 | `aife.econ.event_study` (via `moderndid`) | `aife estimate` | same |
| C7 | Shift-share instrument with pre-period shares and leave-one-out shifts; 2SLS; Kleibergen-Paap F | §5.4, eq. 7-9, Table 10 | `aife.econ.bartik`, `aife.econ.shift_share_iv` (via `pyfixest`) | `aife estimate --occupations` | `test_econ.py::test_bartik_is_leave_one_out`, `::test_shift_share_iv_removes_endogeneity_bias` |
| C8 | HIC vs LMIC (World Bank FY2024), large vs SME at the within-year median, Wald equality tests, sectors | §5.5, Table 11, App. P | `aife.econ.robustness` | `aife estimate` | `test_econ.py::test_robustness_and_threshold_sweep_run` |
| C9 | Threshold sweep, excluding NAICS 51, manufacturing only, industry and two-way clustering, revenue control, country×year FE, ≥ 20 postings, no lagged DV | §5.6, App. K, N, Q | `aife.econ.robustness`, `aife.econ.threshold_sweep` | `aife estimate` | same |

## Theory and simulation

| # | Stage | Source | Module | Command | Tests |
|---|---|---|---|---|---|
| T1 | Quality-ladder channels: L_R^eff = (1−θ)L_R, δ = χ(θ)L_RD, g = μχ(θ)L_RD | owner's model | `aife.theory` | `aife theory` | `test_theory.py` |
| T2 | Equilibrium L_RD / L_R = μχ(θ)/(1−θ), χ(θ) = χ0(1+γθ), solved by bracketing root finder | `equilibrium_conditions.m` | `aife.theory.equilibrium`, `aife.theory.simulate`, `aife.theory.closed_form` | `aife theory` | `test_theory.py::test_matches_matlab_output_row_by_row`, `::test_root_finder_agrees_with_closed_form` |
| T3 | Panels A-D and the γ ∈ {1, 2, 3} growth sensitivity | `simulate_ai_model.m` | `aife.theory.figure`, `aife.theory.sensitivity` | `aife theory` | `test_theory.py::test_figures` |

## Forecasting (§6, App. R-Z)

| # | Stage | Paper | Module | Command | Tests |
|---|---|---|---|---|---|
| F1 | Target AIFE(t+h), h ∈ {1, 2, 3}; information set: AIFE(t), AIFE(t−1), Bartik exposure, industry momentum, log postings, age, country, NAICS, size tercile, SLIs | §6.1 | `aife.forecast.prepare`, `aife.forecast.features` | `aife forecast` | `test_forecast.py::test_backtest_runs_every_model` |
| F2 | Semantic velocity, dispersion, frontier distance (Mahalanobis in the top-k PCs of the AIFE ≥ 8 frontier); Granger tests with firm and year FE | §6.2, eq. 11-14, Table 13 | `aife.forecast.slis`, `aife.forecast.granger` | `aife forecast` | `test_forecast.py::test_slis_geometry` |
| F3 | Temporal Fusion Transformer: static encoders, variable selection, LSTM encoder-decoder, static enrichment, interpretable multi-head attention, quantile outputs; hidden 128, 4 heads, dropout 0.1, Adam 1e-3, cosine annealing, batch 256, 100 epochs, patience 10, lookback 4, weight decay 1e-4 | §6.3.1, App. R | `aife.forecast.TFT`, `aife.forecast.tft` | `aife forecast` | `test_forecast.py::test_backtest_runs_every_model` |
| F4 | Causal-consistency hinge penalty, γ = 0.1, bound from the 99% event-study interval | §6.3.2, eq. 15-16 | `aife.forecast.causal_penalty`, `aife.cli.bound` | `aife forecast --causal` | `test_forecast.py::test_causal_penalty_and_pinball_by_hand` |
| F5 | AR(2) with firm FE; XGBoost per horizon (500 trees, depth 6, η 0.05, min child weight 10, subsampling 0.8, L2 1, early stopping 20) with and without SLIs; TFT without SLIs | §6.3.3, App. R | `aife.forecast.ar2`, `aife.forecast.xgb` | `aife forecast` | same as F1 |
| F6 | Split conformal on \|Y − q̂(0.5)\|, weighted variant w = exp(−λ\|t_k − t_test\|), λ = 0.3 | §6.4, eq. 17, App. U | `aife.forecast.conformal_radius` | `aife forecast` | `test_forecast.py::test_split_conformal_coverage_on_exchangeable_data`, `::test_weighted_radius_reduces_to_split_conformal_with_equal_weights` |
| F7 | Four expanding windows; MAE, RMSE, R²; coverage, width, Winkler; Diebold-Mariano | §6.5, Tables 14-16, App. V, Y | `aife.forecast.backtest`, `aife.forecast.summarise`, `aife.forecast.diebold_mariano` | `aife forecast` | `test_forecast.py::test_backtest_runs_every_model` |
| F8 | Displacement interval β_IV × conformal set | §6.6, eq. 10, 18 | `aife.forecast.displacement` | | `test_forecast.py::test_causal_penalty_and_pinball_by_hand` |

## Estimator validation

`aife validate-estimators` and `aife validate-forecast` run C3, C5-C7 and F1-F7 on simulated panels
from `aife.simulate` whose effects are planted in `configs/*.toml` (`[validation]`), and write the
planted value next to each estimate. They check the estimators; they say nothing about labour
markets.

## Choices the manuscript leaves open

- **Year (D4).** The year of `datePosted` when it parses to a date no later than the release; the
  WDC release year otherwise.
- **Token count (D6).** Word and punctuation tokens (`\w+|[^\w\s]`) of title and description, so the
  rule does not depend on which student tokenizer is used later.
- **Canonicalization input (D5).** Appendix B's input is a JSON array and its output a single
  object; each name is sent as a one-element array, which keeps instruction 6 ("process each input
  independently") exact and every response aligned with its input.
- **Teacher message (M1).** Appendix C describes the prompt as a single system message; the Gemini
  API needs a user turn, so the rendered prompt is sent as the only message of the request.
- **Gold-standard firm size (M7).** The firm table's `employees` column when supplied; otherwise the
  firm's posting count in that year.
- **Task disagreements (M7).** Appendix D adjudicates score gaps above 1.5 points; task labels the
  two coders disagree on also go to the third coder.
- **Shift growth (C7).** The relative change of the leave-one-out occupation mean between
  consecutive years; occupation-years with a zero or missing previous mean contribute nothing.
- **AR(2) start-up (F5).** A firm's first observed year has no AIFE(t−1); it reuses AIFE(t), and a
  training window too short for within-firm variation falls back to pooled OLS.

## Not implemented as written

- **Pipeline bootstrap (C4, App. M).** Each of the 500 iterations re-trains the student and re-scores
  100 million postings, about 127,800 GPU-hours at the paper's 9.2 ms per posting.
- **Occupation-level indices (Tier 2 of E2).** Webb (2020) and Felten et al. (2021) need SOC codes
  from the BLS O*NET-SOC AutoCoder, which this repository does not call.
- **GPT-4o zero-shot (Tier 3 of E2).** A paid API; the baseline needs a key and a client of its own.
- **KW-Dict lexicon (E2).** The paper's 247-term list is not published. `aife/data/ai_terms.txt` is
  a lexicon compiled from the same three sources and says so in its header.
- **Human labels (M7-M8).** The gold-standard sampler, agreement statistics, adjudication and
  calibration are implemented; the 9,500 coded postings are not in this repository. The sample run
  fills the coder columns with `aife simulate-coders`.
