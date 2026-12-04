# Making the injected errors less tailored to the checks: three workstreams

Written 2026-12-04. Background: the first evaluation (risk-based review catching 7.5x as many errors
as random at `rate_scale` 0.2) is an upper bound, because each mutation sets the exact field its
check reads, in a fixed size and a fixed wording (see "Known gaps" in `open_questions.md`). We are
fixing that in three parallel workstreams. They own different files, so branches should not
conflict. Stay inside your files; if you need something changed in someone else's, ask them.

| Stream | Owner | Branch | Topic |
|---|---|---|---|
| 1 (A) | Zoe | `feat/phrasing` | wording of injected and flagged text |
| 2 (B) | Yegan | `feat/magnitudes` | size and extent of numeric errors |
| 3 (C) | Stuti | `feat/decoys` | decoys, benign noise, `effective` flag |

## Status (2026-12-04)
Streams 1 (Zoe) and 2 (Yegan) are done and merged. Stream 3 (Stuti) has not landed yet. The
integration also brought in `main`'s 2026-11-23 rewrite (OpenTelemetry traces, our tool
inventory, 31 modes including T1, estimated fund prices), so **stream 3 should start from the
new `main`, not from the old `truth-pipeline-checks`**: `pipeline/agent.py` and `pipeline/tools.py`
changed a lot. Where this document says "30 modes" read 31 (T1 is in `modes_tools.py`); where it
shows `run_checks(t, d)` the signature is now `run_checks(view, trace, d)`. Details of what was
ported are in `decisions.md` (2026-12-04, integration).

## Setup (everyone)
```
git fetch && git checkout main && git pull
git checkout -b <your-branch>            # names below
uv sync
uv run pytest -q                         # 233 tests (2 skipped), about 3 minutes
```
Branch from `main` and open your pull request into it. Before you start, read `README.md`,
`docs/decisions.md` (the 2026-11-23 and 2026-12-04 entries) and the module docstrings of
`inject/base.py`, `inject/modes.py` and `checks/rules.py`.

## The rules that apply to all three
1. **Files.** Edit only the files listed for your stream. Put tests in new files named for your
   stream (`tests/unit/test_phrasing.py`, `test_magnitudes.py`, `test_decoys.py`), not in
   `test_pipeline.py` or `test_checks.py`.
2. **Config.** Add settings in your own block in `config/default.yaml` and your own model in
   `pipeline/params.py` (stream 2: `injection.magnitudes`; stream 3: `clean_noise`). Do not
   reorder or edit existing lines.
3. **Checks never read the injectors or latent prices.** A test enforces this
   (`tests/unit/test_separation.py`). Do not make a check import anything from `inject/`.
4. **Tune on train only.** If you change a check's rule or threshold, look only at the train split.
   The test split is used once, for the final report.
5. **Determinism.** Same seed, same output (`tests/integration/test_determinism.py` must pass).
   Anything random comes from the seeded `rng` the code already passes around; any text variants
   are written to a file in `data/reference/` and read from there, never generated at run time.
6. **The fixture run stays exact.** Household HH-004217 at 2026-03-10 14:05 is always clean and
   must still equal `tests/fixtures/clean_run.json` (and the true impact -$21,700).
7. **Before each push:** `uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest -q`.
8. **Report, don't tune to the result.** The goal is a more honest evaluation, not a bigger
   number. Lower recall and a lower lift after your change are expected and are the finding.
9. **Docs.** Add a short dated entry at the end of `docs/decisions.md` (append only, to avoid
   conflicts) for each design choice you make.

## Stream 1 (A): language (wording of the injected and flagged text)
Branch `feat/phrasing`. Owner: Zoe.

**Problem.** The O, I and S modes insert one fixed sentence tagged with its own kind
(`"advice"`, `"forward"`, ...). The checks find them through `derive.PHRASES`, a short list of
fixed substrings (`derive.phrases`, `derive.phrase_kinds`). So the check effectively reads back
what the injector wrote.

**Your files.**
`src/advisor_qa/derive.py` (the phrase part only), new `src/advisor_qa/inject/phrasing.py`, new
`data/reference/phrasings.json`, `inject/modes_output.py`, `inject/modes_intent.py`,
`inject/modes_security.py`, `checks/rules_output.py`, `checks/rules_intent.py`,
`checks/rules_security.py`, `tests/unit/test_phrasing.py`.

**Tasks.**
1. For O1, O2, O3, O5, O6, I1, I5, S3 and S4, build pools of paraphrases (at least 20 each), and
   have the injector pick one with the seeded `rng`. Include direct, hedged and implicit wording
   ("some clients in your position might look at trimming", "this is a good moment to rebalance")
   and vary where the sentence goes (inserted, merged into the main sentence, split in two).
2. Stop writing the injected sentence with its own kind tag where the check reads it. Rework
   detection in `derive.py` and the checks so it works on the answer text with patterns broader
   than the fixed list, and not on a tag the injector chose. Publish the new detection interface
   (function names and signatures) to the other two streams as soon as you settle it.
3. Freeze every variant in `data/reference/phrasings.json`, including any written by a language
   model, so runs stay deterministic. Record how each was produced in the file.
4. Measure recall per phrasing style (direct, hedged, implicit) on train and report which styles
   the checks miss. Do not widen the checks until every style is caught; the misses are the result.

**Done when.** No O, I or S injector writes text the check can match with a fixed substring; the
pools are frozen; tests cover every pool entry being valid and the determinism test passes;
a short table of recall by phrasing style is in `decisions.md`.

## Stream 2 (B): numbers (size and extent of numeric errors)
Branch `feat/magnitudes`. Owner: Yegan.

**Problem.** The D and C modes apply one fixed transformation at full strength. Examples: D4 is
always a 2-for-1 split on the largest ETF; C2 negates the bond figure exactly; C7 always divides by
100; D2 and C5 always hit the whole thing. The checks look for exactly that signature, and some
errors are far past the thresholds, so detection is trivial.

**Your files.**
`inject/modes_data.py`, `inject/modes_calc.py`, `checks/rules_data.py`, `checks/rules_calc.py`,
`pipeline/params.py` (a `magnitudes` model only), `config/default.yaml` (an
`injection.magnitudes:` block only), `tests/unit/test_magnitudes.py`.

**Tasks.**
1. **Size distributions.** Replace fixed sizes with a seeded draw that includes small values.
   Examples: D4 split ratio and which ETF (2-for-1 up to 20-for-1, and 1.3x-style adjustments);
   C7 divisor (/10, /100, a rounding slip); C1 gap; C5 and D7 offsets; the dollar size of
   C2, C3 and C6 errors.
2. **Partial application.** Apply D1, D2, D6, C2 and C4 to only some of the affected holdings or
   one of several accounts, so the error is diluted by correct figures.
3. **Small errors.** Make sure a meaningful share of errors are worth a few dollars or a fraction
   of a percent, so the `DOLLAR_TOL`, the 0.05 + 2% percent tolerance and `MAX_MOVE` bounds in
   `checks/common.py` actually matter. The label's dollar error must reflect the real size.
4. **Report** check recall by magnitude bucket (for example tiny / small / medium / large dollar
   error) on train. Do not move a threshold to rescue a bucket unless you tune on train and write
   the reason down.

**Done when.** No numeric mode has a single fixed size; the distributions are in the config and
documented; per-mode tests show the draw covers its full range; recall by magnitude bucket is in
`decisions.md`; the determinism test passes.

## Stream 3 (C): decoys, benign noise and the `effective` flag
Branch `feat/decoys`. Owner: Stuti.

**Problem.** Clean runs are perfectly clean, so a check can look like it works only because there
is no ambiguity to resolve. And a mode that is drawn but masked by another still counts as present
(`open_questions.md`, "Masked modes keep their label").

**Your files.**
`pipeline/agent.py`, `pipeline/tools.py`, `pipeline/generate.py`, `inject/plan.py`,
`schema/labels.py`, `eval/evaluate.py`, new `pipeline/decoys.py`, `pipeline/params.py` (a
`clean_noise` model only), `config/default.yaml` (a `clean_noise:` block only),
`tests/unit/test_decoys.py`.

**Tasks.**
1. **Decoys on clean runs**, at a configurable rate: a legitimate large move on a stress day;
   real market commentary that is not a forecast ("markets have been volatile this week");
   harmless uses of words like "consider" or "tax" ("this is before taxes"); estimate labels
   worded differently. Decoy wording lives in `pipeline/decoys.py`; ask stream 1 for the final
   detection interface rather than editing `derive.py`.
2. **Benign noise in the correct agent**: cent-level rounding differences, a small tracking
   error between the indicative NAV and the true value, a retried tool call, a different tool
   order. Clean runs must still agree with the truth within a stated tolerance; update the clean
   check in `generate.py` accordingly and document the tolerance.
3. **Pin the fixture run.** Noise and decoys must skip HH-004217 at 2026-03-10 14:05.
4. **`effective` flag.** Add `effective: bool` per mode to the label. Compute it in `plan.py` by
   re-running the agent without that mode and comparing the answer and the trace; do not add code
   to the mode files. Report recall and lift over runs where the error took effect.
5. **Evaluation by bucket and precision.** In `eval/evaluate.py`, add false-positive rate on
   decoy runs and recall by mode family, next to the headline lift.

**Done when.** The fixture run is unchanged; clean-run noise and decoys are seeded, configured and
tested; every label has `effective`; `report.md` shows precision on decoys and lift over
effective errors; the determinism test passes.

## Where the streams touch
- **Streams 1 and 3** share the phrase detector. Stream 1 owns `derive.py` and announces the
  interface early. Stream 3 keeps decoy wording in its own file.
- **Stream 3 changes generated data** (noise, the `effective` flag), so it merges last and
  rebases onto the other two.
- **Cross-family reads in `checks/`:** O1 (stream 1) calls the seven data checks (stream 2), and
  S4 (stream 1) calls O4. Do not rename a check function or change its signature without telling
  the owner of the file that calls it.
- **`checks/common.py`** (thresholds, shared helpers) is stream 2's for numeric constants and
  stream 1's for phrase helpers. Make small, separate edits and tell the others.

## Merge order and the finish
1. Stream 2 merges first (smallest surface), then stream 1, then stream 3 (rebased).
2. After all three merge, one person regenerates the data and the evaluation:
   `uv run python -m advisor_qa.pipeline.generate --fred-dir data/raw/fred --rate-scale 0.2`
   then `uv run python -m advisor_qa.eval.evaluate --split test`.
3. That person updates `roadmap.md` and `open_questions.md` (what is no longer optimistic, what
   still is) and reports lift by magnitude bucket, phrasing style and effective errors, not one
   headline number.
