# Traditional A-Score Model: Build Specification

Repository: `traditional_a_score_model`, created from the `ds-project-template` repo.

Build a WoE logistic regression application scorecard (A-score) on the Home Credit Default Risk data, in five notebooks run in order.

Data source: https://www.kaggle.com/competitions/home-credit-default-risk/data

## 1. How to work

1. Read this file, the repo layout and `src/data_io.py` first. Do not write code until I say go.
2. Use the single method described here. Do not add alternative methods, sensitivity runs or comparison models.
3. If the data contradicts this file, or you find an issue this file does not cover, **stop, report it and wait for my decision**. Never work around it silently.
4. Build one notebook at a time. Run it end to end from a fresh kernel and save it with all outputs. Do not make an HTML preview; I open the notebook in the editor myself. Tell me it is ready and **wait for my approval** before the next step.
5. Review stops. Wait for my approval at each one:

| Notebook | Stop after |
|---|---|
| 01 | Round 1: metadata, structure checks, profile, anomaly log |
| 01 | Round 2: child-table cleaning, aggregation, join |
| 01 | Round 3: EDA, missing analysis, leakage, drift, split, export |
| 02 | IV table: I confirm the IV cutoff |
| 02 | Binning tables of the selected factors: I review and may adjust bins before WoE |
| 03 | Candidate model after backward elimination: I review the factors and may add or remove factors manually before the model is final |
| 02, 03, 04, 05 | Full notebook, saved with outputs |

6. Express important conditions as `assert` statements so a notebook fails loudly instead of passing quietly.
7. Before every commit, run `git status`. Never commit data files, credentials or `.env` files.
8. **Progress log.** Keep `PROGRESS.md` in the repo root. After each step and each review stop, record: what is done, every decision I made (IV cutoff, bin changes, manual factor overrides, anything resolved at a stop), open issues, and the next step. At the start of every new session, read `PROGRESS.md` and this file before doing anything else.
9. **Develop on a sample first.** Write and debug each notebook's functions on a stratified sample of about 10,000 `raw/application_train` rows (`random_state = 42`). Switch to the full data only when the notebook runs cleanly. Never export processed files or models from the sample run.
10. **Test the metric functions.** Put small tests in `tests/` (run with `pytest`) on toy data with known answers, at least:
    - PSI and CSI of two identical distributions = 0
    - Band-level Gini = 100% when goods and bads fall in separate bands
    - Band-level Gini = 0% when every band has the same bad rate
    - Scorecard points summed per row equal the score from the scaling formula
    - IV of a factor whose bins all have the same bad rate = 0

    All tests must pass before nb04 and nb05 are run on the full data.
11. **Stops are hard stops.** Each stop is repeated in its notebook section, marked **STOP**. At a STOP, report and end your turn; do not continue to the next step in the same turn.

## 2. Data and paths

Raw and processed files live on Cloudflare R2, bucket `ds-data`. Read and write them through `load_data` / `save_data` in `src/data_io.py`. Credentials come from Codespaces secrets.

Each dataset is one folder holding one file named after the folder, e.g. `processed/application_factors/application_factors.parquet`. Check the actual raw file names on first load.

### Inputs

| Path | Content |
|---|---|
| `raw/application_train/` | Kaggle `application_train`, with `TARGET` |
| `raw/application_test/` | Kaggle `application_test`, no `TARGET` |
| `raw/application_bureau/` | Kaggle `bureau` |
| `raw/application_previous/` | Kaggle `previous_application` |

No other Kaggle table is used (`bureau_balance`, `POS_CASH_balance`, `credit_card_balance` and `installments_payments` are all out of scope).

### Outputs (`ds-data/processed/`)

| Path | Notebook | Content |
|---|---|---|
| `application_factors` | 01 | All prepared factors, one row per `SK_ID_CURR`, both raw files, with a `sample` column |
| `application_train` | 01 | Development sample (70% of `raw/application_train`) |
| `application_test` | 01 | Validation sample (30% of `raw/application_train`) |
| `application_score_oot` | 01 | Prepared factors of `raw/application_test` (no `TARGET`) |
| `application_train_woe` | 02 | WoE-transformed development sample |
| `application_test_woe` | 02 | WoE-transformed validation sample |
| `application_score` | 04 | `SK_ID_CURR`, `sample`, `TARGET`, `pd`, `score`, `score_band` for development and validation |
| `application_score_oot_result` | 05 | `SK_ID_CURR`, `pd`, `score`, `score_band` for the OOT sample |

Notebook outputs are never overwritten by a later notebook.

### Samples

| `sample` value | Source | Used for |
|---|---|---|
| `"dev"` | 70% of `raw/application_train`, stratified on `TARGET` | Fit binning, clustering, regression, score bands |
| `"validation"` | 30% of `raw/application_train` | Measure performance on unseen data |
| `"oot"` | All of `raw/application_test` | Apply the model; measure stability and implied performance |

The OOT sample has no `TARGET`. Its performance figures are **implied** (Section 9.3); always label them that way.

### Data facts and limitations

- Expected grain of the application tables: one row per loan application, key `SK_ID_CURR`. Prove it in nb01.
- `TARGET`: 1 = client with payment difficulties, 0 = all other cases. Expected default rate is about 8.07%. Confirm the wording against the Kaggle data dictionary (`HomeCredit_columns_description.csv`); ask me for the file if it is not available.
- No calendar dates exist. All time columns count days or months back from the application date. The exact default definition (days past due, window) is not disclosed.
- All application factors are kept as candidates, including `CODE_GENDER`, `NAME_FAMILY_STATUS` and `EXT_SOURCE_1` to `EXT_SOURCE_3`.
- Out of scope: reject inference, oversampling or class weights, machine learning models.

## 3. Repo layout

```
notebooks/
    01_data_preparation.ipynb
    02_features_selection.ipynb
    03_logistic_regression.ipynb
    04_score_development.ipynb
    05_score_evaluation.ipynb
src/
    __init__.py
    data_io.py              existing load_data / save_data, reuse as is
    config.py               all constants in Section 4
    data_preparation.py     checks, cleaning, aggregation, join, split
    features_selection.py   binning, IV, WoE, variable clustering
    logistic_regression.py  backward elimination, model table
    score_development.py    scaling, scorecard, score bands
    score_evaluation.py     metrics, stability indices, traffic lights
    plot_function.py        theme and all charts
data/processed/             small CSV result tables (committed)
images/                     PNG charts used in README.md
model/                      .pkl objects
tests/                      pytest tests of the metric functions
PROGRESS.md                 progress log (Section 1)
README.md
requirements.txt
```

Packages: `optbinning`, `varclushi-opt`, `statsmodels`, `scikit-learn`, `pandas`, `pyarrow`, `matplotlib`, `pytest`. Pin the installed versions in `requirements.txt`.

## 4. Constants (`src/config.py`)

| Constant | Value |
|---|---|
| `ID_COL`, `TARGET_COL`, `SAMPLE_COL` | `"SK_ID_CURR"`, `"TARGET"`, `"sample"` |
| `TEST_SIZE`, `RANDOM_STATE` | 0.30, 42 |
| `DAYS_SPECIAL` | 365243 |
| `RECENT_DAYS` | 365 |
| `MAX_MISSING_SHARE` | 0.95 |
| `MIN_BIN_SIZE`, `MAX_N_BINS` | 0.05, 6 |
| `CAT_CUTOFF` | 0.01 |
| `MIN_SPECIAL_SHARE` | 0.01 |
| `IV_START`, `IV_SUSPICIOUS` | 0.02, 0.50 |
| `MAX_EIGVAL2` | 1.0 |
| `P_VALUE_MAX`, `VIF_MAX` | 0.05, 5.0 |
| `BASE_SCORE`, `BASE_ODDS`, `PDO` | 600, 50 (good:bad), 20 |
| `BAND_WIDTH`, `MIN_BAND_SHARE` | 20, 0.05 |
| `MIN_N_STABILITY` | 30 |

## 5. Notebook 01: Data Preparation

This notebook is the foundation of the project and must be the most thorough. It is built and reviewed in **three rounds** (Section 1).

### Round 1: Understand and check the raw data

**Step 1. Column metadata.** For every column in all four raw tables: source table, meaning (from the data dictionary), dtype, unit (e.g. days before application), expected range, role (`id`, `target`, `factor`, `drop`).

**Step 2. Structure checks.** Assert each:
- Keys are unique: `SK_ID_CURR` in both application files, `SK_ID_BUREAU` in bureau, `SK_ID_PREV` in previous application.
- No full-row duplicates (report and drop any).
- No `SK_ID_CURR` appears in both raw application files.
- Referential integrity: share of application IDs that have bureau / previous records; count of child records whose `SK_ID_CURR` is in neither application file.

**Step 3. Profile.** One table per raw table, one row per column: dtype, missing %, unique count, share of the most frequent value, min, p1, p25, median, p75, p99, max, count of zeros, count of negatives.

**Step 4. Anomaly check.** Check each rule below, plus anything else found. Record every finding in an **anomaly log**: table, column, issue, affected rows, affected %, default rate of affected rows (application table only), treatment.

| Rule | Example | Treatment |
|---|---|---|
| Sentinel value 365243 | `DAYS_EMPLOYED` (about 55,374 rows); previous `DAYS_FIRST_DRAWING`, `DAYS_FIRST_DUE`, `DAYS_LAST_DUE_1ST_VERSION`, `DAYS_LAST_DUE`, `DAYS_TERMINATION` | Application: keep, treat as an optbinning special code. Previous: set to missing before aggregation |
| Placeholder categories | `XNA`, `XAP`, `Unknown` | Keep as their own category |
| Impossible values | Negative amounts, past-time `DAYS_*` > 0, implausible age, annuity above credit amount | Report; ask me before changing anything |
| Duplicate previous applications | `FLAG_LAST_APPL_PER_CONTRACT = "N"` | Keep only `"Y"` rows |
| Extreme values | `AMT_INCOME_TOTAL`, `OBS_30_CNT_SOCIAL_CIRCLE` | Keep; binning absorbs outliers |
| Constant columns | Single value in all rows | Drop |

Treatments are fixed rules, not fitted from data, so they apply identically to every sample.

> **STOP (Round 1).** Report the column metadata, structure checks, profile and anomaly log. Wait for my approval before Round 2.

### Round 2: Build the factors

**Step 5. Clean child tables.** Apply the anomaly treatments. Keep only records before the application date (`DAYS_CREDIT < 0` in bureau, `DAYS_DECISION < 0` in previous application). Report rows removed at each step.

**Step 6. Aggregate to one row per `SK_ID_CURR`.** "Recent" means within `RECENT_DAYS` of the application.

Bureau (prefix `BUR_`):

| Factor | Logic |
|---|---|
| `BUR_CNT_CREDIT` | Count of credits |
| `BUR_CNT_ACTIVE` | Count with `CREDIT_ACTIVE = "Active"` |
| `BUR_CNT_CREDIT_RECENT` | Count with `DAYS_CREDIT >= -365` |
| `BUR_DAYS_LAST_CREDIT` | Max `DAYS_CREDIT` (most recent opening) |
| `BUR_AMT_DEBT_ACTIVE` | Sum `AMT_CREDIT_SUM_DEBT` over active credits |
| `BUR_AMT_OVERDUE` | Sum `AMT_CREDIT_SUM_OVERDUE` |
| `BUR_MAX_DAY_OVERDUE` | Max `CREDIT_DAY_OVERDUE` |
| `BUR_MAX_AMT_OVERDUE` | Max `AMT_CREDIT_MAX_OVERDUE` |
| `BUR_CC_UTIL_ACTIVE` | Sum `AMT_CREDIT_SUM_DEBT` / sum `AMT_CREDIT_SUM` over active credit cards |

Previous application (prefix `PREV_`):

| Factor | Logic |
|---|---|
| `PREV_CNT_APP` | Count of applications |
| `PREV_CNT_APPROVED` | Count with `NAME_CONTRACT_STATUS = "Approved"` |
| `PREV_CNT_REFUSED` | Count with `NAME_CONTRACT_STATUS = "Refused"` |
| `PREV_REFUSAL_RATE` | `PREV_CNT_REFUSED` / `PREV_CNT_APP` |
| `PREV_CNT_APP_RECENT` | Count with `DAYS_DECISION >= -365` |
| `PREV_CNT_REFUSED_RECENT` | Refused count with `DAYS_DECISION >= -365` |
| `PREV_DAYS_LAST_APP` | Max `DAYS_DECISION` |
| `PREV_CREDIT_TO_APP` | Mean `AMT_CREDIT` / `AMT_APPLICATION` over approved applications with `AMT_APPLICATION > 0` |

Verify each column's meaning against the data dictionary; if a definition differs from the logic above, stop and ask me. Produce a **feature dictionary**: factor, source table, logic, time window.

**Step 7. Verify the aggregation.**
- Reconcile: the sum of each count factor equals the row count of the cleaned child table (with the same filter).
- Spot-check: pick 5 `SK_ID_CURR` with history, recompute their factors by hand from the child rows, and assert equality.

**Step 8. Join.** Left join both aggregates to the combined application data on `SK_ID_CURR`. Assert that the row count and the uniqueness of `SK_ID_CURR` are unchanged, and that the missing share of each new factor equals the share of applications without history in that table.

> **STOP (Round 2).** Report the feature dictionary, reconciliation, spot-checks and join checks. Wait for my approval before Round 3.

### Round 3: Analyse, split, export

**Step 9. Missing analysis.** Do not impute.
- For each factor: missing %, whether the missingness is **structural** (nothing to record, e.g. no car, no bureau history) or **data quality** (value not collected), and the default rate of missing vs non-missing rows.
- Drop factors with missing share above `MAX_MISSING_SHARE` (0.95); fewer than 5% non-missing values cannot form a bin of `MIN_BIN_SIZE`.
- Building attributes come in `_AVG`, `_MODE` and `_MEDI` versions of the same measure. Keep only `_AVG`.
- Compare missing % between the development part of `raw/application_train` and the OOT sample; flag factors whose missing share differs by more than 5 percentage points.

**Step 10. EDA.** On `raw/application_train` rows only:
- Default rate by category or by quantile for key factors.
- Leakage check: list any factor whose relationship with `TARGET` is implausibly strong, and confirm it uses only pre-application information.
- Drift check: PSI of each factor (deciles of the train distribution) between `raw/application_train` and the OOT sample.

**Step 11. Split.** Split `raw/application_train` rows 70:30, stratified on `TARGET`, `random_state = 42`. Assign `sample` = `"dev"` / `"validation"`, and `"oot"` to all `raw/application_test` rows. Assert:
- Default rates of dev and validation match to within 0.01 percentage points.
- No `SK_ID_CURR` overlap across the three samples.

**Step 12. Summary tables.**
- Row waterfall: raw rows → after cleaning → final, per sample.
- Column waterfall: raw columns → dropped (constant, missing, building duplicates) → aggregated factors added → final.

**Step 13. Export** `application_factors`, `application_train`, `application_test`, `application_score_oot`. Save the column metadata, anomaly log, feature dictionary and missing analysis as CSV in `data/processed/`.

### Plots

1. Target distribution with default rate
2. Missing % of the top 30 factors
3. `DAYS_EMPLOYED` with and without the special code
4. Distributions by target: age in years, income (log scale), credit amount, annuity, `EXT_SOURCE_1` to `EXT_SOURCE_3`
5. Default rate by category for key categorical factors, with volume, and the portfolio average as a reference line
6. Default rate of missing vs non-missing for factors with notable missingness
7. Distributions of key `BUR_` and `PREV_` factors by target
8. Correlation heatmap of key numeric factors
9. Default rate of dev vs validation

> **STOP (Round 3).** Report the full notebook, saved with outputs. Wait for my approval before nb02.

## 6. Notebook 02: Features Selection

Fit everything on the **dev** sample only.

1. **Candidates:** all factors except `ID_COL`, `TARGET_COL`, `SAMPLE_COL`.
2. **Binning** with `optbinning.OptimalBinning`, `min_bin_size = MIN_BIN_SIZE`, `max_n_bins = MAX_N_BINS`:
   - Numerical: `dtype = "numerical"`, `monotonic_trend = "auto_asc_desc"`
   - Categorical (text columns): `dtype = "categorical"`, `cat_cutoff = CAT_CUTOFF`
   - `DAYS_EMPLOYED`: `special_codes = [DAYS_SPECIAL]`
   - Record the solver status; list any factor that is not `OPTIMAL`.
3. **IV table:** factor, dtype, bins, missing %, IV, IV class, status. IV classes:

| IV | Class |
|---|---|
| < 0.02 | Not useful |
| 0.02 to 0.1 | Weak |
| 0.1 to 0.3 | Medium |
| 0.3 to 0.5 | Strong |
| > 0.5 | Suspicious |

4. **STOP: IV cutoff.** Start at `IV_START` (0.02). Report how many factors pass in each class and **wait for me to confirm the cutoff**; if many pass, I may raise it. Never drop suspicious factors automatically; list them for me to check for leakage.
5. **STOP: bin review.** Show the binning table (bins, count, event rate, WoE) and chart of every selected factor. **Wait for my review**; apply any bin changes I ask for by refitting those factors with fixed user-defined splits:

```python
from optbinning import OptimalBinning

# Numerical factor: split points as I give them
binner = OptimalBinning(
    name = "AMT_INCOME_TOTAL",
    dtype = "numerical",
    user_splits = [100000, 150000, 250000],
    user_splits_fixed = [True, True, True]
)

# Categorical factor: one list of categories per bin
binner = OptimalBinning(
    name = "NAME_EDUCATION_TYPE",
    dtype = "categorical",
    user_splits = [["Higher education", "Academic degree"], ["Secondary / secondary special"], ["Incomplete higher", "Lower secondary"]],
    user_splits_fixed = [True, True, True]
)
```

   Without `user_splits_fixed`, the optimiser may merge the bins again. Confirm after refitting that `binner.splits` matches what I asked for. Record every change in `PROGRESS.md`.
6. **WoE transform** of dev and validation. **The binners are fitted once, on dev only.** Validation (and later OOT) is transformed with the same fitted binners: call `transform` only, never `fit` or `fit_transform` on validation or OOT. Assert, per factor:
   - The set of WoE values in `application_test_woe` is a subset of the WoE values in `application_train_woe` (no new values, so no refit happened).
   - The bin splits used for validation are identical to the dev splits saved in `model/binning.pkl`.

   Further rules:
   - Use `metric_missing = "empirical"` and `metric_special = "empirical"` (the default assigns 0 to missing and special values).
   - Exception: if a missing or special bin holds less than `MIN_SPECIAL_SHARE` of dev, or has no goods or no bads, use WoE 0 for it. Decide from dev; reuse for every sample.
   - optbinning defines WoE as ln(% non-event / % event), so **higher WoE means lower risk**.
   - Assert no missing or infinite values in the WoE tables.
7. **Variable clustering** on the dev WoE of the selected factors, with LengYi's own package `varclushi-opt` (import name `varclushi_opt`, class `VarClusHi_Opt`). Do not substitute the older `varclushi` package or any other implementation:

```python
from varclushi_opt import VarClusHi_Opt

vc = VarClusHi_Opt(dev_woe[selected_factors], maxeigval2 = MAX_EIGVAL2)
vc.varclus()
vc.info     #Cluster summary
vc.rsquare  #RS_Own, RS_NC, RS_Ratio per factor
```

8. **Select one factor per cluster:** the highest IV; break ties with the lowest `RS_Ratio`. Show the full cluster table with the selection marked.

**Plots:** IV ranking coloured by IV class with the cutoff line; WoE and event rate per bin for selected factors; correlation heatmap of WoE factors ordered by cluster.

**Output:** `application_train_woe`, `application_test_woe`; `model/binning.pkl` (fitted binners and missing/special settings); IV table, binning tables, cluster table and selected factors as CSV.

> **STOP (nb02).** Report the full notebook, saved with outputs. Wait for my approval before nb03.

## 7. Notebook 03: Logistic Regression

Fit `statsmodels` `Logit` with an intercept on dev WoE, starting with the factors selected in nb02. Remove **one factor per iteration**, refit, and repeat:

1. If any p-value >= 0.05, drop the factor with the highest p-value.
2. Otherwise, if any VIF > 5, drop the least significant factor (lowest |z|) among those with VIF > 5.
3. Otherwise, if any coefficient is >= 0, drop the least significant factor (lowest |z|) among those with the wrong sign.
4. Otherwise, stop: this is the **candidate model**.

**STOP: factor review.** Show me the candidate model table, the elimination log, and every factor that entered nb03 but was dropped (with its IV, drop reason and iteration). **Wait for my decision.** I may:
- Force in a factor (from the dropped list or any factor that passed the IV cutoff in nb02)
- Force out a factor

Then refit with my list, without further automatic elimination, and report p-value, VIF and coefficient sign for every factor. If a forced factor breaks a rule (p-value >= 0.05, VIF > 5 or coefficient >= 0), flag it and wait for my confirmation. Record each manual change in a **manual override log** (factor, action, reason given by me, p-value, VIF, coefficient). The model I confirm is the **final model**.

- The model predicts `TARGET = 1`, so **every WoE coefficient must be negative**.
- Rank by |z| rather than p-value when p-values underflow to zero.
- Compute VIF with a constant in the design matrix; do not report the constant's VIF.
- Validation data must not influence selection.

**Plots:** coefficient of each final factor with 95% confidence interval; VIF of each final factor with a reference line at 5.

**Output:** `model/logistic_model.pkl` (final model); manual override log CSV; elimination log CSV (iteration, dropped factor, reason, coefficient, p-value, VIF, factors remaining); final model table CSV (factor, coefficient, standard error, z, p-value, VIF, IV).

> **STOP (nb03).** Report the full notebook, saved with outputs. Wait for my approval before nb04.

## 8. Notebook 04: Score Development

### 8.1 Scaling

With intercept `a`, coefficients `b_j` and `n` factors:

```
factor = PDO / ln(2)
offset = BASE_SCORE - factor * ln(BASE_ODDS)
points(j, bin) = offset / n - factor * (a / n + b_j * woe(j, bin))
score = sum of points          higher score = lower risk
```

With 600 / 50 / 20: factor = 28.85, offset = 487.12.

- Scorecard table: factor, bin, WoE, points. Include rows for missing and special bins, using the same WoE as the transform. Round points to integers.
- Assert that unrounded scores reproduce the model log-odds exactly.

### 8.2 Score bands

1. Set band edges every `BAND_WIDTH` points (one PDO, so odds double per band), on the dev scores.
2. Merge tail bands holding less than `MIN_BAND_SHARE` of dev into their neighbour.
3. Check that the default rate falls with each higher band in dev and validation; merge any band that reverses with its neighbour.
4. Fix the edges from dev. The band PD is the dev default rate of the band.

Band table for dev and validation: band, score range, N, % population, goods, bads, default rate, odds, cumulative % bad, cumulative % good.

**Plots:** score distribution of goods vs bads on dev; default rate per score band, dev vs validation.

**Output:** `application_score` (dev and validation); scorecard CSV; band table CSV.

> **STOP (nb04).** Report the full notebook, saved with outputs. Wait for my approval before nb05.

## 9. Notebook 05: Score Evaluation

All metrics follow LengYi's article "Credit Scoring Evaluation Metrics" (https://naenumtou.github.io/posts/credit-scoring-evaluation-metrics/). AUC, Gini and KS are computed at **score band level**.

### 9.1 Formulas

```
AUC         = sum over bands i of 0.5 * (%CumGood_i - %CumGood_{i-1}) * (%CumBad_i + %CumBad_{i-1})
Gini        = 2 * AUC - 1
KS          = max over bands of |%CumGood_i - %CumBad_i|
WoE_i       = ln(%Good_i / %Bad_i)
IV          = sum over bins of (%Good_i - %Bad_i) * WoE_i
IV change   = IV_validation / IV_dev - 1    (IV_validation uses the dev bins and dev WoE grouping; no refit)
PSI         = sum over bands of (%N_val_i - %N_dev_i) * ln(%N_val_i / %N_dev_i)
CSI         = same as PSI, per factor over its bins
```

Cumulate bands from the riskiest band (lowest score) upward.

### 9.2 Traffic lights

| Result | AUC | Gini | KS | PSI / CSI | IV decrease |
|---|---|---|---|---|---|
| Pass | > 70% | > 40% | > 43% | <= 10% | <= 25% |
| Monitor | 60% to 70% | 20% to 40% | 34% to 43% | 10% to 25% | 25% to 50% |
| Fail | <= 60% | <= 20% | <= 34% | > 25% | > 50% |
| Inconclusive | | | | N < 30 | |

### 9.3 What to compute

| Area | Dev | Validation | OOT |
|---|---|---|---|
| AUC, Gini, KS | Actual | Actual | **Implied** |
| IV change per final factor | Base | vs dev | Not applicable |
| PSI (score bands) | Base | vs dev | vs dev |
| CSI per final factor | Base | vs dev | vs dev |

- **OOT scoring:** load `application_score_oot`, transform with `model/binning.pkl` in memory, then score with the model and score bands. Export `application_score_oot_result`.
- **Implied metrics:** implied bads per band = N × dev band PD; implied goods = N − implied bads. Compute AUC, Gini and KS from these. Label them "Implied (expected, assumes development band default rates hold)". They reflect the OOT population mix only, not actual performance.
- **Summary table:** every metric, sample, value, and traffic light.

**Plots** (per sample): account distribution per band with % bad; cumulative odds per band; bad rate and good rate per band (monotonic check); ROC and KS curves (dev and validation); score distribution of dev, validation and OOT.

### 9.4 Conclusion

Short Markdown summary: final factors, traffic-light results, dependence on `EXT_SOURCE_*`, and limitations: undisclosed default definition, no dates (the OOT sample cannot be proven to be later in time), implied OOT metrics, no reject inference.

> **STOP (nb05).** Report the full notebook, saved with outputs. Wait for my approval before writing the README.

## 10. README.md

Write a README for the public repo: objective, data (the four raw tables and how they link), samples, method flow (one line per notebook), final model table, scorecard summary, traffic-light results, key charts from `images/`, limitations, and how to run. Use only numbers produced by the notebooks.

## 11. Chart theme (Credit Risk Diary)

Put the theme in `src/plot_function.py` and apply it to every chart.

```python
PRIMARY, SECONDARY, MUTED, NEUTRAL = "#7f56d9", "#2e90fa", "#8a94a6", "#d0d5dd"
plt.rcParams.update({
    "font.family": "Inter", "font.size": 11,
    "text.color": MUTED, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED
})
fig, ax = plt.subplots(figsize = (7, 4), layout = "constrained")
fig.patch.set_alpha(0)
ax.set_facecolor("none")
ax.spines[["top", "right"]].set_visible(False) #No grid
ax.set_title("<Title>", loc = "left", fontsize = 15, color = MUTED, pad = 10)
ax.legend(frameon = False)
```

- Main series: `PRIMARY`, thick line (lw 2 to 2.5) with small markers. Second series: `SECONDARY`. Reference lines (random model, thresholds, portfolio average): `MUTED`, dashed, lw 1.2. Background parts: `NEUTRAL`.
- Bars behind an emphasised line: alpha about 0.3.
- One axis per chart. No dual axes; use stacked panels instead. Small multiples use a left-aligned `fig.suptitle(..., x = 0.01, ha = "left")`.
- Show key numbers (AUC, Gini, KS, PSI, CSI) on the chart, matching the tables exactly.
- Install the Inter font if it is missing; do not fall back silently.
- Charts used in the README: save as PNG, dpi 200, transparent, in `images/`.

## 12. Code style

- Project notebooks: all functions live in `src/` modules; notebook cells only set parameters, call functions and display results.
- First cells: `%load_ext autoreload`, `%autoreload 2`, then imports with `sys.path.insert(0, "..")` and `from src.<module> import (...)`.
- Cell order: Autoreload, Imports, Load Data, step sections, Export. Each cell starts with a short `#` comment saying what it does.
- Functions, not classes. Implement the full version from the start.
- Double quotes only. One space on each side of `=` everywhere, including keyword arguments and defaults. No tabs, no aligned `=`.
- Signatures: one parameter per line, type hints, closing `)` and return annotation on their own line.
- Docstrings: one-line summary, `Description`, `Args` (colons aligned), `Returns`.
- Comments: `# Header comment` on its own line; inline as `code #Comment`. Start with a capital letter.
- Multiple outputs are returned as a `dict`, not a tuple. Scalars are cast with `float()`. No `print` inside functions. No `if __name__ == "__main__":`.
- `snake_case` for functions, variables and new columns; `UPPER_SNAKE` for constants. Keep original Kaggle column names so they match the data dictionary.
- Code, comments, docstrings, Markdown and README in English. Chat with me in Thai.

## 13. Definition of done

- [ ] All five notebooks run top to bottom from a fresh kernel, in order
- [ ] One row per `SK_ID_CURR` proven; aggregation reconciled and spot-checked; no sample overlap
- [ ] Anomaly log, feature dictionary, missing analysis and waterfalls exported
- [ ] Binning, IV, clustering, regression and score bands fitted on dev only; validation and OOT transformed with the dev binners
- [ ] IV cutoff and bins approved by me
- [ ] Final model factors approved by me; all p-values < 0.05, all VIF <= 5, all coefficients negative, or each exception confirmed by me and logged
- [ ] Unrounded scores reconcile to model log-odds; band default rates monotonic
- [ ] Traffic-light summary for dev, validation and OOT, with OOT metrics labelled as implied
- [ ] README written; charts follow the Credit Risk Diary theme
- [ ] All tests in `tests/` pass; `PROGRESS.md` is up to date
- [ ] I reviewed and approved each notebook in the editor
