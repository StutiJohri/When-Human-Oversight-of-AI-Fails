# Decisions log

## 2026-11-13: scope for version 1
- **Reviewer data is dropped.** No reviewer model, no Review field group, no H1-H8 tests, no pilot.
  Inspection is a pure selection comparison: at capacity K, which errors land in the reviewed set,
  assuming the reviewer catches what they see.
- **No model is trained in version 1.** Checks are deterministic code. The risk score is a swappable
  scorer; v1 is a weighted sum of flags. Logistic regression and gradient boosting are on hold.
- **Hidden labels are evaluation-only.** Stored separately from traces; never imported by checks or scoring.
- **A held-out test split is defined from the start** (by household and by date).

## 2026-11-13: repo layout
- Repo root is the pipeline project (`src/advisor_qa`). The earlier prototype dashboard lives in
  `dashboard/` on placeholder data and is untouched until we have findings.
- Only the data synthesis pipeline is scaffolded. Checks, scoring and evaluation are added when
  we design them; how risk is computed and which checks to build are not settled.
- Tooling: uv, ruff, pytest, mypy, poethepoet (no Makefile, so it works on Windows and macOS).

## 2026-11-13: household layer (`src/advisor_qa/world`)
- **Source:** 2025 SCF Summary Extract (needed because total financial assets, FIN, is only there).
  Wealth band: FIN $250K-$5M. Modelled holdings: stocks, funds, bonds, CDs, liquid cash, IRAs,
  employer 401(k)s, trusts. Records with under $100K modelled are dropped. Pool: 5,377 records from
  1,160 families. WRDS/CRSP is not used (terms bar commercial-product use and giving data to AI).
- **Sampling:** pool the records (5 per family) and draw by `WGT`, never the same family twice. No
  noise is added to households. At n=750 every marginal (age, total value, share with IRA / 401(k) /
  trust) is within about 2 standard errors of the SCF. Drawing 65% of all families without
  replacement distorts the sample slightly; with repeats allowed at n=10,000 it matches closely.
- **`total_value`** is the sum of the generated holdings (cash included), not FIN. Quantities are
  fractional to 4 decimals; `value_usd` is derived. SCF dollars and `total_value` differ by cents.
- **Instruments:** 21 archetypes. SCF cannot split fund dollars into ETF vs mutual fund, so
  `etf_share_of_fund_dollars` is a parameter. Options and leveraged ETFs are our assumption.
  Mutual funds are `end_of_day_nav` and carry an intraday `proxy_ticker`.
- **Accounts:** `taxable`, `ira`, `trust`, `401k_held_away`. Every account is `in_crm` in the clean
  data; D2 removes the held-away account later. Generated 401(k)s hold mutual funds only.
- **Fixture HH-004217:** hand-built, bypasses the sampler, accounts ACC-88120/88121/88122. The split
  across the first two accounts is our choice. Its held-away holding is an ETF (as in the hand-off),
  and `tests/fixtures/clean_run.json` now matches it.
- **Trace schema:** `Holding` gained `account_id` and `instrument_id` (39 fields). D2 needs them.
- **Output format:** CSV, because Parquet cannot load on a machine with an application control policy.

## Price layer (`src/advisor_qa/world/prices.py`)
Design in `docs/price_simulator_spec.md`; parameters in the `prices:` block of `config/default.yaml`,
each marked calibrated, design or assumption.
- **Real dates, synthetic prices.** The calendar uses real 2026 NYSE trading days because the
  fixture is dated 2026-03-10. Every output is labelled synthetic, so a simulated move is not
  mistaken for a real one. No vendor price data is read: Tiingo, Yahoo and CRSP/WRDS terms do not
  allow storing or sharing it for this work.
- **Yields.** Bond returns use the real FRED DGS2 and DGS10 changes when `--fred-dir` is given
  (blank or `.` values carry the previous value forward; percent changes are divided by 100).
  Bond-equity correlations in the provided dataset are near zero, so independence from simulated
  equities costs little. Simulated yields are the fallback when the files are absent.
- **Simulated-yield correlation sign.** The spec's "yield-equity correlation" of -0.15 calm /
  -0.35 stress is defined as corr(bond return, r_SPY), so corr(yield change, r_SPY) is +0.15 /
  +0.35: stocks down, yields down, bonds up (flight to quality). The config keys are
  `sim_bond_equity_corr_calm` / `_stress` so the sign is unambiguous.
- **Date split.** Contiguous blocks, test last (last 20% test, previous 20% validation). Regimes
  persist, so random dates would leak volatility information between splits. Each split keeps at
  least 5 stress days.
- **Regime resampling: up to 1000 tries, not 20.** With switch probabilities 0.015 / 0.12, only
  about 1% of regime paths meet all of 8-15% stress share and at least 5 stress days in each of
  train, validation (36 days) and test (36 days), so 20 tries fail most seeds, including the
  default. `max_regime_tries` is 1000 (seeds seed, seed+1, ...); if all fail, the build raises an
  error rather than relaxing the constraints. Accepted paths are therefore a conditional sample:
  stress is spread across the splits more evenly than the chain alone would give.
- **Proxies.** VUG for the two growth funds and MUB for the muni fund are kept. VUG fits well and
  MUB is a looser proxy, which is acceptable because tracking noise is what makes the stale-NAV
  case realistic. Proxies that are not in `instruments.csv` are simulated and written as
  `PROXY-VUG` and `PROXY-MUB` (never held). Proxies that are real instruments (SPY, BND, BSV) keep
  their own ids and are not duplicated.
- **Parameter values.** Calibrated values are used where the provided dataset supports them and
  are described as "calibrated to aggregate statistics of a provided dataset". Everything else is
  labelled design or assumption.
- **Leveraged ETFs.** SSO and TQQQ are exact daily-reset 2x and 3x multiples (of the market and
  tech factors), and intraday they are 2x / 3x the return so far.
- **Regime persistence.** Switch probabilities 0.015 (calm to stress) and 0.12 (stress to calm):
  about 11% stress days in runs of about 8, instead of the 17% and 10-day runs measured in one
  crash-dominated window.
- **Fixture day.** 2026-03-10 is forced to stress. At 14:05 the market factor is pinned at -2.1%
  and IVV, VTI, FCNTX, AGTHX and BND are pinned through their own idiosyncratic bridge, so the
  latent moves match the household fixture test exactly; closes stay simulated.
- **File format.** The `time` column is a full timestamp (`2026-03-10T14:05:00`), like the
  fixture. Every CSV starts with a `# SYNTHETIC PRICES ...` line so each file says it is
  synthetic while the columns stay as specified; read with `comment="#"`.
- **Separation.** The latent table lives in `advisor_qa.world.latent`. A test fails if any module
  under a `checks` or `scoring` package (or named so) imports it, names `latent_value`, or reads
  `prices_latent.csv`.

## 2026-11-20: interfaces for truth, runs and labels, and the household split
- **Truth function.** `impact(household_id, as_of, scope, since=None)` in `advisor_qa.truth`
  returns dollars and percent. `scope` is an explicit list of `account_id`s; helpers resolve
  "all accounts" and "CRM accounts only". The question generator decides which accounts a question
  really covers (I2, D2). Dollars = sum of qty x (latent value at `as_of` - start value) over
  in-scope holdings. The start value is the prior close when `since` is None (today) or the
  close of the day before `since` (week, MTD, YTD inside the price window; I5).
  Percent = dollars / in-scope value at the start. Mutual funds use their latent intraday NAV.
  Timestamps snap like `PriceWorld.locate`. The truth function reads a `PriceWorld`, so the
  fixture test builds prices in memory and does not need files in `data/synthetic/`.
- **Number links.** `ToolCall.output_hash` is the first 12 hex characters of the sha256 of the
  tool output as canonical JSON (sorted keys, no spaces). `NumberLink.source` is
  `"<output_hash>:<key>"` (e.g. `"9f1c2ab04d3e:dollar_impact"`), or null when ungrounded.
- **Runs and labels storage.** JSONL, per split: `runs/{train,val,test}.jsonl` (one `RunTrace`
  per line), `labels/{train,val,test}.jsonl` (one `RunLabel` per line, keyed by `run_id`),
  `split_households.csv`, and `manifest.json` (seed, config hash, counts, schema version).
  Checks can open the train runs without touching test runs or any labels.
- **Household split.** 60/20/20 train/val/test, assigned by a seeded hash of `household_id`.
  Diagonal with the date split: a run on a test date draws only from test households (likewise
  val and train). The fixture HH-004217 is pinned to train (its day, 2026-03-10, is a train date).
- **Tools (provisional until Lopa confirms).** `get_client_accounts`, `get_positions`,
  `get_market_prices`, `calculate_portfolio_impact`, `get_benchmark`. The list and the
  intent-to-`expected_tool_set` map live in config, so the confirmed inventory is a config edit.
  "Wrong tool" (T1) stays out of `FailureModeId` until then.

## 2026-11-20: pipeline, injection, checks and evaluation
- **Answers are stored next to traces.** The 39-field trace has no answer text, so
  `answers/{split}.jsonl` holds `{run_id, answer}`. The Answer fields (numbers, links, phrases,
  estimate label, disclosure) are derived from it by `advisor_qa.derive`, which has no access to
  prices, households or labels. `Holding.price` is the price used at the run time; the start
  prices are in `inputs.start_prices`, so the base is `sum(qty x start price)`.
- **Mock pricing.** `get_market_prices` gives mutual funds the firm's intraday *indicative NAV*
  (the latent value) and the foreign holding a *fair value* (also latent). The official NAV
  (previous day) and the home-market close are what D1 and D6 substitute. A correct answer
  therefore equals the truth function exactly (the generator fails if any clean run differs by
  more than rounding) and is labelled an estimate when it uses indicative or fair values.
- **Injection configures faults, it never edits traces.** Each mode adds hooks (intent
  resolution, tool output, calculation, answer, extra tool calls) and the same agent runs with
  them, so hashes, numbers and text stay consistent. Exposure rules decide which runs a mode can
  hit; rates are the likelihood placeholders times `injection.rate_scale`. D5 is a shared
  incident (one stale snapshot for every run in a 2-hour window, same `root_cause_id`). S2
  rewrites the question to another advisor's household; S1 and S2 run alone; I3 (no calculation)
  only combines with S4; O1 needs a data mode on the same run. A drawn mode is labelled even if
  another mode on the run masks it (e.g. D3 drops the account D4 targeted).
- **Severity placeholder.** Highest suite severity among the run's modes + log10(1 + dollar
  error), where the dollar error is |first dollar figure in the answer - true impact of the
  question as asked|. Still open (open_questions.md).
- **Client names** are made-up combinations of common first names and surnames (80 surnames, so
  surname-only prompts collide; S1). The fixture client is "Avery Chen". `directory.csv` is the
  CRM directory (advisor and name per household).
- **Checks read the trace and the CRM directory only.** S1 and S2 need the advisor assignment,
  which no trace field carries. 30 checks map one-to-one to the catalogue (`mapped_check`); four
  supporting signals (agent did its own arithmetic, expected tool missing, no disclosure,
  advisor covers several households with the named surname) carry weight 1. A test walks the
  imports of every checks and scoring module and fails if any reaches labels, latent prices,
  the truth function, the injectors or the evaluation.
- **Tuning on train only.** Two thresholds were set on the train split: the I1 intent-score gap
  (0.5) and splitting "advisor has several namesakes" out of S1 into a supporting signal (it
  fired on 206 clean train runs). The test split was used only for the final report.
- **Risk score v1:** weighted sum of flags, weight = suite severity of the mapped test. Ties at
  the K cut-off are broken by a seeded draw per run. Random review is reported as the mean and
  5-95% band of 1,000 seeded draws.

## 2026-12-04: weekends and holidays, independent truth tests, module layout
- **`as_of` on a weekend or holiday snaps to the last close** (it used to raise). "Today" then
  means the last trading day's session, prior close to close, so a Saturday question gets Friday's
  move. A `since` on a non-trading day moves forward to the next trading day; if that is after
  `as_of` (since Saturday, as_of Sunday) the impact is zero. `since` after `as_of`, or before the
  first trading day of the window, still raises. Questions are still generated on trading days
  only; this matters for anyone calling `Truth.impact` directly.
- **Independent truth tests** (`tests/unit/test_truth_hand.py`): a hand-built four-instrument
  price world (ETF, 2x leveraged ETF, mutual fund, foreign listing) with a holiday and a weekend.
  Expected values were worked out on paper. Covers intraday, account scope, the true value versus
  the stale published price for the fund and the foreign listing, a leveraged week-to-date window
  that compounds, weekend and holiday as-of, and `since` on a weekend. This checks the truth
  function's arithmetic; that the price simulator itself compounds a leveraged ETF correctly is
  still only covered by `test_prices.py`.
- **Injectors and checks are split by failure-mode family**, so people can work in parallel
  without touching the same file. `inject/base.py` (run context, `Mode`, hook helpers, exposure
  helper shared by D and C, `DATA`) plus `inject/modes_{data,calc,intent,output,security}.py`, each
  with its mutations and a `MODES_*` list of exposure rules; `inject/modes.py` only assembles
  them. Likewise `checks/common.py` plus `checks/rules_{data,calc,intent,output,security}.py`,
  each with a `CHECKS_*` dict; `checks/rules.py` assembles them. Cross-family reads: O1's check
  uses the data checks, S4's check uses the O4 check. A pure move: the generated dataset and
  every check flag are byte-identical before and after. The order of the four supporting checks
  in `CHECKS` changed (they now sit with their family).

## 2026-12-04: wording pools and pattern detection (stream 1, language)
- **Injected text is drawn from frozen pools.** `data/reference/phrasings.json` holds 12 pools:
  O1, O2, O3, O5, O6, I1, I5, S3, S4 (20-24 variants each), O4 (12), and the planted payloads
  (S3 client note, S4 headline; 10 each). Each variant has a style (direct, hedged, implicit), a
  placement (new sentence, merged into the main sentence, replacing the context sentence, split
  in two, before the disclosure, standing where the restatement would be) and the text.
  `inject/phrasing.py` draws one with the run's seeded `rng`; nothing is generated at run time.
  Injected sentences carry the neutral tag `extra`, not a tag naming their kind. Provenance: the
  variants were written by Claude (Sonnet 5.5) in one pass from a written spec and not reviewed
  by a second person; a reviewer who did not see the detector should read them.
- **Detection by pattern, not by fixed substrings.** `derive.PHRASES` (a short list of fixed
  strings) is gone. `phrase_patterns.py` has regexes per kind (certainty, advice, forecast, tax,
  action), plus patterns for an estimate label and for a restated interpretation. They were
  written from general constructions (modal verb + trade verb, future tense + market movement,
  "tax savings", ...), before the pools, and **were not widened to catch what they miss**.
  `derive.phrases` and `phrase_kinds` keep their signatures, so the trace field
  `certainty_and_advice_phrases` still holds matched snippets and the checks did not change.
  The clean agent's sentences raise no phrase (tested). Two behavioural changes: "it will be fine"
  (the I3 reassurance) now counts as a forecast, and `has_estimate_label` also accepts
  "approximate", "indicative", "preliminary", "provisional".
- **Recall by style** (train, 6,480 runs from the unit-test world at `rate_scale` 1.0, not the
  full dataset; `uv run python -m advisor_qa.eval.phrasing_report`). Before the pools each of
  these modes was caught almost always; now:

  | mode | direct | hedged | implicit | all |
  |---|---|---|---|---|
  | O1 certainty | 1.00 (72) | 0.19 (52) | 0.00 (60) | 0.45 |
  | O3 forecast | 1.00 (52) | 0.63 (57) | 0.12 (78) | 0.52 |
  | O4 ungrounded figure | 1.00 (68) | 1.00 (69) | 0.30 (64) | 0.78 |
  | O2 advice | 1.00 (2) | 1.00 (4) | 0.00 (4) | 0.60 |
  | O5 tax | 1.00 (6) | 0.50 (4) | 0.00 (3) | 0.62 |
  | S4 news forecast | none | 1.00 (1) | n/a | 0.50 (6) |

  Run counts in brackets. O2, O5, S3 (5 runs) and S4 have too few runs to read; sell and tax
  questions are rare, so the full dataset is needed for them. O4 misses are variants that spell
  the figure out ("percent") or give none. S4 misses are variants with no figure or no forecast
  verb the pattern knows.
- **O6 (0.90) and I1/I5 (1.00) do not measure wording.** All O6 misses are runs where D1 also
  fired: a stale official NAV leaves no estimate-sourced price to label, yet the run keeps its O6
  label (the known masked-mode gap). I1 and I5 are caught whenever the restatement is absent, and
  no variant contains a restatement the detector knows, so recall is structurally 1.00. The
  "implicit" I1/I5 variants state the window in passing ("Here's the change this year"); a human
  may count that as disclosure, so the check probably over-flags them. Testing this needs clean
  restatements in other wording, which is the clean agent's text (stream 3).
- **S3 stays caught** through its structural signal (the extra `send_email` call), whatever the
  text says; only the text half of the check is wording-sensitive.
- **Floors in `test_checks.py`.** The "each mode is caught by its check" floor of 0.5 is lowered
  to 0.25 for O1 and O2, on purpose. Do not widen the patterns to raise it.
- **Keep the regex; no trained encoder.** We considered replacing the patterns with a trained
  classifier (a fine-tuned encoder for advice, forecast, tax and certainty, and for restated
  interpretations) and decided against it for version 1. The only labelled text we have is the
  text our own injectors write, so an encoder would learn the injectors' wording and the
  detector would read back the injection again, with the leakage hidden inside the weights
  instead of visible in a pattern list. Regexes are inspectable, deterministic and cheap, and
  their misses are legible: the hedged and implicit variants they miss are the result we report
  (recall by style, above), not a defect to train away. A zero-shot language-model classifier or
  reviewer that never sees the pools is a possible independent baseline later (roadmap item 4),
  not a replacement for the rule checks.
