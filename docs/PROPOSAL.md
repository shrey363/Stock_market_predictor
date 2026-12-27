# Proposal: From Direction Prediction to News-Impact Measurement

**Status:** proposed future work — **not implemented**. No code, tests, or artifacts exist for anything below.
**Date:** 2026-12-02
**Scope:** redesigns the research target and evaluation before any new data or model work.
**Rule:** this document does **not** change `PROJECT_DESCRIPTION.md`. If the team adopts it, the spec question should be raised separately.

---

## 1. Why change anything

The current pipeline is honest but answers a narrow question with very little statistical power:

| Result (held-out, 182 sessions, SPY) | Value |
|---|---|
| Market-only balanced accuracy | 0.506 |
| Market + news balanced accuracy | 0.514 |
| Naive baseline | 0.500 |
| News classifier balanced accuracy (200 human labels) | 0.423 |
| PPO mean held-out return | −4.94% |

Three separate constraints are being conflated:

1. **Signal** — the news corpus is general political news, 96.3% `other_or_uncertain`, headline-only, day-precision, and ends before the market series.
2. **Evaluation power** — 182 test sessions on one instrument cannot detect a small effect, even if it is real.
3. **Target definition** — next-day up/down on an index is close to the hardest possible prediction target and the least likely place for news to show a measurable edge.

The model is **not** the binding constraint. Replacing logistic regression with a larger model before fixing these three would add capacity to noise.

This proposal keeps the existing system frozen as a **baseline** and changes one thing at a time, starting with the target and the evaluation.

---

## 2. The reframed question

**Current:** *Does adding news features improve next-session SPY direction prediction?*

**Proposed:** *Conditional on a geopolitical/economic event, what is the abnormal market reaction, and does ex-ante event structure predict its size and direction?*

Why this is better:

- The **unit of analysis becomes the event**, not the trading session. Thousands of events instead of 182 sessions.
- It directly measures **influence** (abnormal return around the event), which is what the project is actually about.
- It separates **ex-ante** information (what was knowable when the news broke) from the **ex-post** outcome (what the market did). That separation is what prevents leakage.
- It supports conditional questions: category, severity, surprise, entity, horizon, sector.

**Honest boundary:** this is an **association** design, not a causal proof. Controls and event windows reduce confounding; they do not establish that a headline *caused* a move.

---

## 3. Phase A — Fix the target (do this first)

### A1. Event dataset contract

A row is an **(article, affected asset)** pair, not an article and not a session.

Required columns:

| Column | Meaning |
|---|---|
| `event_id` | Stable deterministic id (article id + ticker + window) |
| `article_id` | Traceability back to the original text |
| `published_at_utc` | Publication time, timezone-aware, UTC |
| `available_from_utc` | Earliest time the information could be acted on (day-precision sources get the next-day rule) |
| `ticker` / `asset_id` | The asset the event is mapped to |
| `event_category` | Existing six-category taxonomy |
| `entity` / `actor` | Named country, company, or institution |
| `source` | Publisher and feed |
| `raw_text_hash` | Reproducibility of the input text |

Notes:

- **Entity mapping is a hard dependency.** The current news table has no ticker link. Mapping headlines to assets (or at least sectors/ETFs) must be designed before event outcomes can be computed.
- Keep the existing `available_from_utc` cutoff rule. A day-precision article is usable only from the following day.
- One article may map to several assets; each pair is a separate event row and must not be double-counted as independent evidence without clustering.

### A2. Outcome definitions

Use a **normal-return model** so "impact" means "move beyond what the market explains."

For asset `i` on day `t`:

```
R_i,t      = close_i,t / close_i,t-1 - 1
normal_t   = alpha_i + beta_i * R_market,t          (market model)
AR_i,t     = R_i,t - normal_t                        (abnormal return)
CAR_i[a,b] = sum(AR_i,t for t in [a,b])              (cumulative abnormal return)
```

Outcomes to model, in priority order:

1. **Direction of CAR** over a short window (e.g. `[0,+1]`, `[+1,+5]`).
2. **Magnitude** `|CAR|` — news should move *how much* more reliably than *which way*.
3. **Volatility change** — realized volatility after the event vs. a pre-event baseline.
4. **Relative/sector impact** — asset return minus its sector or peer group.

Report all horizons consistently; do not cherry-pick the best one.

### A3. Estimation and event windows

- **Estimation window:** strictly before the event, e.g. `[-120, -21]` trading days. Never include the event window.
- **Event windows:** `[-1,+1]`, `[+1,+5]`, and optionally `[+1,+20]`.
- **Minimum history:** drop events that lack enough pre-event bars rather than imputing.
- **Overlapping events:** cluster by asset and by calendar day when computing uncertainty.

### A4. Controls

At minimum: market return, sector return, prior 20-day momentum, realized volatility, and a market-regime indicator (e.g. VIX level). Add controls only when they are available before the event.

### A5. Anti-leakage and anti-circularity rules (non-negotiable)

These extend the project's existing invariants:

1. Every **feature** is ex-ante: knowable at `available_from_utc`.
2. **Never select events by their outcome.** Filtering "news that moved the market" and then predicting the move is circular.
3. The **estimation window** must not overlap the event window.
4. **No ex-post field** (realized return, CAR, volatility change) may appear as a model input.
5. **No imputed sentiment** for events with no score; use an explicit missing/no-signal indicator.
6. Each guard gets a **real assertion**, not a comment: mutating post-event prices must leave the event row's features unchanged.

---

## 4. Phase A — Fix the evaluation (same phase, same priority)

### B1. Splits

- **Chronological only.** No shuffling.
- Prefer **walk-forward**: train on a rolling past window, test on the next block, roll forward. One static 70/15/15 split is not enough for an event study.
- Report every fold, not just the average.

### B2. Breadth

- **Multiple instruments** (at least a sector ETF set, ideally a broader panel). One instrument cannot support a general claim.
- **Multiple event windows and multiple periods.** Results that exist in one window only are not a result.

### B3. Metrics

Because the target is now continuous and directional, accuracy alone is insufficient:

| Metric | Purpose |
|---|---|
| Out-of-sample R² / MAE | magnitude fit |
| Spearman IC (rank correlation) | ranking usefulness |
| Sign hit rate with confidence interval | directional skill |
| Calibration | whether predicted probabilities mean anything |
| Coverage of the CI | honest uncertainty |

Use **block bootstrap by time** (and cluster by asset) for confidence intervals. Apply a **multiple-testing correction** when comparing many categories/windows.

### B4. Baselines (must be beaten)

- Zero-impact baseline (predict no abnormal return).
- Category historical mean.
- Market-only model.
- Ridge / regularized linear model on ex-ante features.

A new model earns its place only by beating these out of sample.

### B5. Pre-registered success criteria

Write these **before** running, so the result cannot be selected after the fact. Example:

- 95% CI for out-of-sample IC excludes zero, and
- sign hit rate CI excludes 50%, and
- the effect holds in at least two instruments and two event windows.

If those fail, the honest result is "no measurable impact," and it gets documented like the current negative results.

### B6. Artifacts

Every run writes, under `reports/experiment_results/`:

- the event dataset contract and row counts,
- the estimation/event windows and exclusion counts,
- per-fold and pooled metrics with confidence intervals,
- the model card (features, cutoffs, seed, version),
- a machine-readable pass/fail block for the leakage guards.

---

## 5. Later phases (gated on Phase A)

These are intentionally brief. Do not start them until Phase A's contract and evaluation harness exist and are tested.

### Phase C — Data

- **Archive-first:** start storing every raw article with publish/available timestamps now, so a clean backtest corpus exists later.
- **Two sources:** a long-history, free/event-coded feed (e.g. GDELT) for the backtest plus a financial feed for recent/live coverage. Licence and access terms must be checked and recorded in `docs/dataset_notes.md` **before** adoption.
- **Requirement:** market-relevant coverage, minute-level timestamps where possible, full period coverage, explicit provenance.

### Phase D — Features

- Replace the six-way label as the only signal with **ex-ante impact fields**: relevance, severity/scale, novelty/surprise, entities, expected direction, confidence.
- Store model version, prompt version, raw response, and confidence for every LLM-labelled row.
- Keep a **human-audited sample** to measure the LLM extractor; humans audit, they do not label the full corpus.

### Phase E — Model ladder

1. Regularized linear (ridge/logistic) — interpretable baseline.
2. **Gradient boosting (XGBoost / LightGBM)** — the workhorse for tabular event data.
3. Deep learning **only** when the data justifies it (see §6).

---

## 6. When deep learning becomes justified

Do not adopt sequence/deep models until most of these hold:

- A panel of many assets (hundreds+), not one index.
- Years of history, ideally intraday.
- Tens of thousands of usable events.
- A stable evaluation harness that already shows a measurable classical baseline.
- Compute and reproducibility budget for pinned training runs.

Until then, deep learning is capacity without data, and it weakens the project's interpretability and reproducibility.

---

## 7. Risks and limitations

- **Entity mapping is hard.** Wrong asset mapping produces a clean-looking but meaningless study.
- **Event timing.** Day-precision sources limit how precisely impact can be attributed.
- **Confounding.** Macro shocks, earnings, and other news arrive simultaneously; controls reduce but do not remove this.
- **Multiple testing.** Many categories × windows × assets invites false positives; pre-registration and correction are required.
- **Survivorship and revision.** Feeds revise history; store the snapshot you actually used.
- **Association, not causation.** The report must say so every time.

---

## 8. Non-goals and guardrails

- No live or real-money trading, no broker connection.
- No edits to `PROJECT_DESCRIPTION.md` without an explicit team decision.
- No claim of profitability or reliable prediction.
- No event selection by outcome.
- No model upgrade before the target and evaluation are fixed.

---

## 9. Sequencing and decision gates

| Step | Deliverable | Gate to proceed |
|---|---|---|
| A1 | Event dataset contract + entity-mapping design | Schema reviewed; leakage guards specified |
| A2–A3 | Outcome + window definitions | Hand-checked example on synthetic data |
| B1–B4 | Evaluation harness + baselines | Works offline; tests pass; guards are assertions |
| B5 | Pre-registered criteria | Written before any real run |
| C | Data upgrade | Licence checked; coverage verified |
| D | LLM ex-ante features | Human-audited sample scores recorded |
| E | Model comparison | Beats baselines out of sample with CIs |

The first three rows can be built and tested on synthetic fixtures **before** the data upgrade, so progress does not block on a new feed.

---

## 10. Open questions for the team

1. Which assets/sectors are in scope for the first event study (index only, or a sector ETF panel)?
2. How will headlines be mapped to assets — LLM entity extraction, keyword rules, or a curated country/sector map?
3. What is the minimum acceptable event count per category before a result is reportable?
4. Does the team want a multi-day horizon as the primary target, or volatility/absolute move?
5. Is a paid financial feed acceptable, or must the first iteration stay free/open-licence?
