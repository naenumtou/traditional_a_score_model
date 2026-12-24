# Progress Log

## Status

| Notebook | Step | State |
|---|---|---|
| 01 | Round 1: metadata, structure checks, profile, anomaly log | Approved 2026-12-23 |
| 01 | Round 2: cleaning, aggregation, join | Approved 2026-12-23 |
| 01 | Round 3: missing analysis, EDA, split, export | Approved 2026-12-23 |
| 02 | Steps 1 to 4: binning and IV table | Done 2026-12-23 |
| 02 | Step 5: bin review of 46 factors | Reviewed 2026-12-23, six factors changed |
| 02 | Steps 6 to 8: WoE, clustering, selection | Approved 2026-12-23 |
| 03 | Backward elimination, candidate model | Done 2026-12-24 |
| 03 | Factor review, final model | Done 2026-12-24, no manual overrides |
| 03 | Full notebook | Approved 2026-12-24 |
| 04 | Scorecard, score bands, full notebook | Approved 2026-12-24 |
| 05 | Score evaluation, full notebook | Approved 2026-12-24, OOT result not exported (owner's decision) |

## Decisions

| Date | Decision |
|---|---|
| 2026-12-23 | Data dictionary: use a public mirror copy (Kaggle file was not in the repo). Saved as `data/HomeCredit_columns_description.csv`. Copies from several public repos have identical text apart from line endings or encoding. Its columns match the raw tables, except that it writes `SK_ID_BUREAU` as `SK_BUREAU_ID` (renamed on load) and lists `NFLAG_MICRO_CASH`, which is not in the data |
| 2026-12-23 | Negative `AMT_CREDIT_SUM_DEBT` (8,418 bureau rows, all credit cards): set to 0 |
| 2026-12-23 | Step 8 missing-share assert: keep as written for 13 new factors. `BUR_AMT_DEBT_ACTIVE`, `BUR_MAX_AMT_OVERDUE`, `BUR_CC_UTIL_ACTIVE` and `PREV_CREDIT_TO_APP` stay missing when they cannot be computed; assert that the extra missing share matches the known causes. History without active credit gives `BUR_AMT_DEBT_ACTIVE` = 0 |
| 2026-12-23 | `NFLAG_LAST_APPL_IN_DAY = 0`: keep the rows |
| 2026-12-23 | `REGION_RATING_CLIENT_W_CITY = -1` (1 row of `raw/application_test`): set to missing |
| 2026-12-23 | Bureau rows not in currency 1 (1,408): keep and sum as they are; known limitation |
| 2026-12-23 | `BUR_CC_UTIL_ACTIVE`: use only active cards with a debt value, in both numerator and denominator |
| 2026-12-23 | `EMERGENCYSTATE_MODE`: convert boolean to `Yes` / `No`, keep missing |
| 2026-12-23 | The OOT dataset is named `processed/application_oot`, not `application_score_oot` as in the spec |
| 2026-12-23 | nb02 IV cutoff: 0.02 (47 factors pass). Factors that cannot be split into two regular bins are removed: `EMERGENCYSTATE_MODE`. 46 factors go to the bin review |
| 2026-12-23 | nb02 bin changes, fixed splits: `NAME_EDUCATION_TYPE` Academic degree with Higher education; `NAME_INCOME_TYPE` Unemployed, Businessman, Student, Maternity leave with Working; `CODE_GENDER` XNA with F; `NAME_FAMILY_STATUS` Unknown with Married; `APARTMENTS_AVG` splits 0.03865, 0.0723, 0.18885; `BUR_AMT_DEBT_ACTIVE` splits 455.625, 222183.8125 (the owner asked to merge similar bins; Claude chose these split points) |
| 2026-12-23 | nb02 selection rule changed by the owner: highest IV per cluster among factors with at most 30% missing on dev (`MAX_SELECTED_MISSING`). Clusters without such a factor get no representative |
| 2026-12-24 | nb03 factor review: no factor forced in or out. The candidate model with 10 factors is the final model |
| 2026-12-24 | nb04 approved with 5 score bands. **KS on validation fails the traffic light** (33.76% at band level, limit 34%; dev 34.06% is Monitor). The owner accepts this: keep the model, do not add factors or change bands to lift the KS, and report the Fail as it is in nb05 and the README |
| 2026-12-24 | nb05 approved. The OOT result is **not** exported to R2; nb05 stays at `EXPORT = False` |

## Open issues

1. PSI of raw `application_train` vs OOT is above 25% for `AMT_REQ_CREDIT_BUREAU_MON` (44.6%) and `AMT_REQ_CREDIT_BUREAU_QRT` (31.0%), and between 10% and 25% for `NAME_CONTRACT_TYPE` (21.1%) and `FLAG_EMAIL` (12.4%). All four stay as candidates; their screening IV is below 0.02.
2. `EXT_SOURCE_1` is missing in 56.4% of dev and 42.1% of OOT, the only factor with a gap above 5 points.
3. Closed 2026-12-24: the nb05 output `application_score_oot_result` is not exported.
4. nb02 clusters are loose for some factors: `EXT_SOURCE_2` (RS_Own 0.22), `DAYS_LAST_PHONE_CHANGE` (0.17) and `EXT_SOURCE_3` (0.35) represent clusters they are only weakly related to. Dropped factors such as `BUR_CNT_CREDIT_RECENT` (IV 0.091), `DAYS_BIRTH` (0.088), `REGION_RATING_CLIENT_W_CITY` (0.052), `NAME_EDUCATION_TYPE` (0.048) and `CODE_GENDER` (0.039) can be forced in at the nb03 factor review.
5. Band-level KS is close to the nb05 Fail limit (34%): dev 34.06% (Monitor), validation 33.76% (Fail). The row-level KS on validation is 33.86%, so finer bands would not solve it. Accepted by the owner on 2026-12-24; must be noted in the nb05 conclusion and the README. Band-level Gini is 43.4% on dev and 43.0% on validation (Pass).

## Notes

- The split is assigned at the start of Round 3, because the missing analysis (Step 9) needs the development sample.
- Exported to R2 on 2026-12-23: `application_factors`, `application_train`, `application_test`, `application_oot`. Each was read back and verified. `EXPORT` is now `False` by default; writing again needs `EXPORT = True` and `OVERWRITE = True`.
- Notebook tables show at most 10 rows (owner request); full tables are in `data/processed/`. The saved nb01 was rerun with `EXPORT = False` after the export, so its export cells have no output.
- The charts need the Inter font (`sudo apt-get install fonts-inter`); it is not in the devcontainer setup yet, so a new Codespace needs it installed again.
- All 17 aggregated factors were also recomputed in SQL from the raw files and match for all 356,255 applications (one-off check, not in the notebook).
- Factors selected in nb02 (10): `EXT_SOURCE_3`, `EXT_SOURCE_2`, `DAYS_EMPLOYED`, `PREV_REFUSAL_RATE`, `ORGANIZATION_TYPE`, `AMT_GOODS_PRICE`, `PREV_CREDIT_TO_APP`, `DAYS_LAST_PHONE_CHANGE`, `REG_CITY_NOT_WORK_CITY`, `FLAG_DOCUMENT_3`. Clusters without a representative: 0 (building attributes) and 9 (`BUR_CC_UTIL_ACTIVE`, `BUR_MAX_AMT_OVERDUE`).
- `application_train_woe` and `application_test_woe` were exported to R2 on 2026-12-23 with the WoE of all 46 factors, so factors can be forced in at nb03. The selection rule does not change these files. nb02 is saved with `EXPORT = False`.
- nb03 candidate model (2026-12-24): backward elimination dropped none of the 10 factors. Highest p-value 3.2e-07 (`REG_CITY_NOT_WORK_CITY`), highest VIF 1.43 (`DAYS_EMPLOYED`), all coefficients negative. `elimination_log.csv` therefore holds only its header. Coefficients and VIF were cross-checked with scikit-learn (one-off check, not in the notebook).
- `model/logistic_model.pkl` holds the factors, intercept and coefficients only, not the statsmodels result, which would carry the development sample.
- nb04 (2026-12-24): bands `< 540`, `540 to 559`, `560 to 579`, `580 to 599`, `>= 600`. Only small tails were merged; no default rate reversal in dev or validation. The score is the sum of the integer points, at most about 3 points away from the unrounded score. Band 1 is the riskiest.
- `model/scorecard.pkl` holds the scorecard, band edges and band PD for nb05.
- `application_score` was exported to R2 on 2026-12-24 and verified. nb04 is saved with `EXPORT = False`.
- nb05 (2026-12-24): all metrics Pass except the KS: dev 34.06% Monitor, validation 33.76% **Fail**, OOT 32.93% **Fail** (implied). The KS Fail is explained in the nb05 conclusion. PSI: validation 0.01%, OOT 0.73%. Highest CSI 7.92% (`AMT_GOODS_PRICE`, OOT). Largest IV decrease 9.3% (`AMT_GOODS_PRICE`).

## Next step

README and its charts in `images/` are published (2026-12-24). All five notebooks are approved. Optional: add an overview image as `images/overview.png` to the Overview section of the README.
