# Traditional A-Score Model: WoE Logistic Regression Scorecard

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-4051B5?style=for-the-badge)
![optbinning](https://img.shields.io/badge/optbinning-7F56D9?style=for-the-badge)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

This repository builds an application scorecard (A-score) on the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) data. It follows the traditional approach: optimal binning, weight of evidence (WoE), variable clustering, logistic regression and integer points. The score ranks loan applications by the risk of payment difficulties.

## Overview

<p align="center"><img width="896" height="504" alt="Overview of the A-score development in five steps: data preparation, factor selection, logistic regression, score development and score evaluation" src="images/overview.jpg" /></p>

The implementation emphasises:

- One documented method from raw data to score evaluation, in five notebooks
- Binning, clustering, regression and score bands fitted on the development sample only
- A small, explainable model: 10 factors, all with significant coefficients of the expected sign
- Traffic lights for discrimination, factor strength and population stability, with failed results reported as they are

## Project Structure

```
notebooks/
    01_data_preparation.ipynb     #Checks, cleaning, aggregation, split
    02_features_selection.ipynb   #Binning, IV, WoE, variable clustering
    03_logistic_regression.ipynb  #Backward elimination, final model
    04_score_development.ipynb    #Scorecard and score bands
    05_score_evaluation.ipynb     #AUC, Gini, KS, PSI, CSI, traffic lights
src/                              #All functions used by the notebooks
tests/                            #Tests of the metric and model functions
model/                            #Fitted binning, model and scorecard (.pkl)
data/processed/                   #Small result tables (.csv)
images/                           #Charts of this README
PROGRESS.md                       #Decisions and open issues
```

## Project Details

### 1. Data

#### 1.1 Input Data

**Source tables:** Four raw tables are used.

<div align="center">

| Table | Kaggle name | Content | Key |
|:---:|:---:|:---:|:---:|
| `application_train` | `application_train` | Applications with `TARGET` | `SK_ID_CURR` |
| `application_test` | `application_test` | Applications without `TARGET` | `SK_ID_CURR` |
| `application_bureau` | `bureau` | Credits reported by other lenders | `SK_ID_CURR` |
| `application_previous` | `previous_application` | Earlier applications at Home Credit | `SK_ID_CURR` |

</div>

The bureau and previous application tables hold several rows per client. They are aggregated into 17 factors with one row per `SK_ID_CURR` and joined to the applications.

**Target:** `TARGET` = 1 is a client with payment difficulties, 0 is every other case.

#### 1.2 Samples

<div align="center">

| Sample | Source | Applications | Default rate |
|:---:|:---:|:---:|:---:|
| Development (dev) | 70% of `application_train`, stratified | 215,257 | 8.07% |
| Validation | 30% of `application_train` | 92,254 | 8.07% |
| OOT | All of `application_test` | 48,744 | Not available |

</div>

> Note: The OOT sample has no `TARGET`, and the data has no calendar dates, so it cannot be proven to be later in time.

### 2. Factor Selection

**Binning:** 109 candidate factors are binned with `optbinning`, with a rising or falling default rate for numeric factors. Missing values have their own bin.

**WoE:** A higher WoE means lower risk.

```math
\text{WoE}_i = \ln \left( \frac{\text{share of goods}_i}{\text{share of bads}_i} \right)
```

**Selection:** 46 factors have an information value (IV) of at least 0.02 and at least two regular bins. Variable clustering groups them into 12 clusters. Each cluster gives the factor with the highest IV among those with at most 30% missing, which leaves 10 factors.

### 3. Logistic Regression

**Backward elimination:** One factor is removed at a time while a p-value is at least 0.05, a VIF is above 5 or a coefficient is not negative. No factor broke a rule, so all 10 stay. No factor was forced in or out.

<div align="center">

| Factor | Coefficient | Std. error | p-value | VIF | IV |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Intercept | -2.4326 | 0.0086 | < 0.0001 | - | - |
| `EXT_SOURCE_2` | -0.8327 | 0.0149 | < 0.0001 | 1.0683 | 0.3143 |
| `EXT_SOURCE_3` | -0.8039 | 0.0146 | < 0.0001 | 1.0645 | 0.3293 |
| `PREV_CREDIT_TO_APP` | -0.6393 | 0.0347 | < 0.0001 | 1.0300 | 0.0535 |
| `PREV_REFUSAL_RATE` | -0.5365 | 0.0296 | < 0.0001 | 1.0480 | 0.0713 |
| `DAYS_EMPLOYED` | -0.4352 | 0.0291 | < 0.0001 | 1.4256 | 0.1151 |
| `FLAG_DOCUMENT_3` | -0.7124 | 0.0507 | < 0.0001 | 1.0476 | 0.0290 |
| `AMT_GOODS_PRICE` | -0.4434 | 0.0379 | < 0.0001 | 1.0508 | 0.0542 |
| `ORGANIZATION_TYPE` | -0.4272 | 0.0410 | < 0.0001 | 1.3939 | 0.0570 |
| `DAYS_LAST_PHONE_CHANGE` | -0.2953 | 0.0411 | < 0.0001 | 1.0673 | 0.0459 |
| `REG_CITY_NOT_WORK_CITY` | -0.2314 | 0.0453 | < 0.0001 | 1.0830 | 0.0326 |

</div>

<p align="center"><img width="850" height="550" alt="Coefficients of the final model" src="images/coefficients.png" /></p>

### 4. Score Development

#### 4.1 Scorecard

**Scaling:** A score of 600 means good:bad odds of 50:1, and every 20 points double the odds. With intercept $a$, coefficients $b_j$ and $n$ factors:

```math
\text{points}_{j,i} = \frac{\text{offset}}{n} - \text{factor} \left( \frac{a}{n} + b_j \, \text{WoE}_{j,i} \right), \quad \text{factor} = \frac{20}{\ln 2}, \quad \text{offset} = 600 - \text{factor} \, \ln 50
```

Points are rounded to integers, and their sum is the score. The points of every bin are in [`data/processed/scorecard.csv`](data/processed/scorecard.csv).

<div align="center">

| Factor | Lowest points | Highest points | Range |
|:---:|:---:|:---:|:---:|
| `EXT_SOURCE_2` | 29 | 80 | 51 |
| `EXT_SOURCE_3` | 29 | 76 | 47 |
| `PREV_REFUSAL_RATE` | 46 | 61 | 15 |
| `PREV_CREDIT_TO_APP` | 47 | 61 | 14 |
| `DAYS_EMPLOYED` | 51 | 64 | 13 |
| `AMT_GOODS_PRICE` | 53 | 64 | 11 |
| `ORGANIZATION_TYPE` | 52 | 61 | 9 |
| `FLAG_DOCUMENT_3` | 54 | 62 | 8 |
| `DAYS_LAST_PHONE_CHANGE` | 54 | 60 | 6 |
| `REG_CITY_NOT_WORK_CITY` | 54 | 56 | 2 |

</div>

#### 4.2 Score Bands

**Bands:** One band every 20 points, with tails below 5% of dev merged inward. The default rate falls with each higher band in dev and validation.

<div align="center">

| Band | Score | % of dev | Default rate, dev | Default rate, validation | Odds (good:bad), dev |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | \< 540 | 15.20% | 21.46% | 21.14% | 3.7 |
| 2 | 540 to 559 | 23.91% | 10.14% | 10.27% | 8.9 |
| 3 | 560 to 579 | 29.87% | 5.34% | 5.41% | 17.7 |
| 4 | 580 to 599 | 22.24% | 2.89% | 2.89% | 33.5 |
| 5 | ≥ 600 | 8.78% | 1.70% | 1.59% | 57.9 |

</div>

<p align="center"><img width="850" height="450" alt="Default rate per score band, dev and validation" src="images/band_default_rate.png" /></p>

### 5. Score Evaluation

**Traffic lights:** AUC, Gini and KS are computed at score band level. The method and limits follow [Credit scoring / Rating model evaluation metrics](https://naenumtou.github.io/posts/credit-scoring-evaluation-metrics/).

<div align="center">

| Metric | Dev | Validation | OOT |
|:---:|:---:|:---:|:---:|
| AUC | 71.70% Pass | 71.51% Pass | 71.12% Pass (implied) |
| Gini | 43.40% Pass | 43.01% Pass | 42.24% Pass (implied) |
| KS | 34.06% Monitor | **33.76% Fail** | **32.93% Fail (implied)** |
| PSI | Base | 0.01% Pass | 0.73% Pass |
| CSI, highest factor | Base | 0.02% Pass | 7.92% Pass |
| IV change, largest decrease | Base | -9.29% Pass | Not applicable |

</div>

> Note: AUC, Gini and KS of OOT are implied (expected, assumes development band default rates hold). They reflect the mix of the OOT population over the bands, not its actual performance.

**KS fails:** The KS on validation is 33.76%, below the limit of 34%. Dev is only just above it at 34.06%, so the result points to the limited separation power of the model rather than to overfitting. The model was kept, and its factors and bands were not changed to lift the KS, because validation must not influence the selection.

<p align="center"><img width="1000" height="800" alt="ROC and KS curves of dev and validation" src="images/roc_ks.png" /></p>

**Stability:** The score distribution of OOT is close to dev, and no factor shifts beyond the 10% limit.

<p align="center"><img width="850" height="450" alt="Score distribution of dev, validation and OOT" src="images/score_distribution.png" /></p>

### 6. Limitations

- The KS is below the limit on validation, and implied below it on OOT.
- `EXT_SOURCE_2` and `EXT_SOURCE_3` give 55.68% of the total points range, and their content is not disclosed.
- The exact default definition (days past due, window) is not disclosed.
- The performance on OOT is implied, not observed.
- There is no reject inference: the model only knows applications with an observed outcome.

### 7. How to Run

1. Use Python 3.12 and install the packages: `pip install -r requirements.txt`
2. Install the Inter font for the charts: `sudo apt-get install fonts-inter`
3. Download the four tables from Kaggle and store them as Parquet in a Cloudflare R2 bucket, under `raw/<table>/`. The bucket name is set in `src/data_io.py`.
4. Set the environment variables `R2_ACCOUNT_ID`, `R2_KEY_ID` and `R2_SECRET`.
5. Run the tests: `pytest`
6. Run the notebooks in order. In notebooks 01, 02 and 04, set `EXPORT = True` on the first run, because the next notebook reads their output from R2.

## License

MIT · Built for learning purposes
