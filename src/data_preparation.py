import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DAYS_SPECIAL,
    ID_COL,
    MAX_MISSING_SHARE,
    RANDOM_STATE,
    RECENT_DAYS,
    SAMPLE_COL,
    TARGET_COL,
    TEST_SIZE
)
from src.data_io import BUCKET, load_data, save_data
from src.score_evaluation import calculate_iv, calculate_psi

# Raw tables and their name in the Kaggle data dictionary
RAW_TABLES = {
    "application_train": "application_{train|test}.csv",
    "application_test": "application_{train|test}.csv",
    "application_bureau": "bureau.csv",
    "application_previous": "previous_application.csv"
}

# Primary key of each raw table
TABLE_KEYS = {
    "application_train": "SK_ID_CURR",
    "application_test": "SK_ID_CURR",
    "application_bureau": "SK_ID_BUREAU",
    "application_previous": "SK_ID_PREV"
}

# Child table columns needed by the cleaning and aggregation rules
CHILD_COLUMNS = {
    "application_bureau": [
        "CREDIT_ACTIVE", "CREDIT_TYPE", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE", "AMT_CREDIT_MAX_OVERDUE",
        "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE"
    ],
    "application_previous": [
        "NAME_CONTRACT_STATUS", "DAYS_DECISION", "AMT_APPLICATION", "AMT_CREDIT", "FLAG_LAST_APPL_PER_CONTRACT"
    ]
}

# Placeholder categories
PLACEHOLDERS = ["XNA", "XAP", "Unknown"]

# Day columns that may legitimately lie after the application date
FUTURE_DAYS = ["DAYS_CREDIT_ENDDATE", "DAYS_LAST_DUE_1ST_VERSION"]

# Project owner's decisions on the Round 1 findings, keyed by table, column and issue
OWNER_DECISIONS = {
    ("application_test", "REGION_RATING_CLIENT_W_CITY", "Below expected minimum 1"): "Set to missing",
    ("application_bureau", "AMT_CREDIT_SUM_DEBT", "Below expected minimum 0"): "Set to 0",
    ("application_bureau", "CREDIT_CURRENCY", "Not in currency 1; sums mix currencies"): "Keep; known limitation",
    ("application_bureau", "CREDIT_ACTIVE, AMT_CREDIT_SUM_DEBT", "Active credit with missing debt"): "Keep as missing",
    ("application_previous", "NFLAG_LAST_APPL_IN_DAY", "Not the last application of the day (0)"): "Keep"
}

# Previous application columns holding the sentinel value
PREVIOUS_SPECIAL_COLUMNS = [
    "DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE", "DAYS_TERMINATION"
]

# Application columns with a known structural reason for missing values: type, reason
MISSING_REASONS = {
    "OWN_CAR_AGE": ("Structural", "Client owns no car"),
    "AMT_GOODS_PRICE": ("Structural", "Revolving loan without goods"),
    "OCCUPATION_TYPE": ("Both", "Not employed, or occupation not collected"),
    "EXT_SOURCE_3": ("Both", "Mostly clients without bureau history")
}

# Aggregated factors: source table, logic, time window, cause of missing values besides no history
FACTOR_DEFINITIONS = {
    "BUR_CNT_CREDIT": ("application_bureau", "Count of credits", "All history", None),
    "BUR_CNT_ACTIVE": ("application_bureau", "Count with CREDIT_ACTIVE = Active", "All history", None),
    "BUR_CNT_CREDIT_RECENT": ("application_bureau", "Count with DAYS_CREDIT >= -365", "Last 365 days", None),
    "BUR_DAYS_LAST_CREDIT": ("application_bureau", "Max DAYS_CREDIT", "All history", None),
    "BUR_AMT_DEBT_ACTIVE": (
        "application_bureau", "Sum AMT_CREDIT_SUM_DEBT over active credits; 0 without active credit",
        "At application", "Debt missing on all active credits"
    ),
    "BUR_AMT_OVERDUE": ("application_bureau", "Sum AMT_CREDIT_SUM_OVERDUE", "At application", None),
    "BUR_MAX_DAY_OVERDUE": ("application_bureau", "Max CREDIT_DAY_OVERDUE", "At application", None),
    "BUR_MAX_AMT_OVERDUE": (
        "application_bureau", "Max AMT_CREDIT_MAX_OVERDUE", "All history", "Value missing on all credits"
    ),
    "BUR_CC_UTIL_ACTIVE": (
        "application_bureau", "Sum AMT_CREDIT_SUM_DEBT / sum AMT_CREDIT_SUM over active credit cards with a debt value",
        "At application", "No active card, debt missing on all active cards, or credit amount 0"
    ),
    "PREV_CNT_APP": ("application_previous", "Count of applications", "All history", None),
    "PREV_CNT_APPROVED": (
        "application_previous", "Count with NAME_CONTRACT_STATUS = Approved", "All history", None
    ),
    "PREV_CNT_REFUSED": (
        "application_previous", "Count with NAME_CONTRACT_STATUS = Refused", "All history", None
    ),
    "PREV_REFUSAL_RATE": ("application_previous", "PREV_CNT_REFUSED / PREV_CNT_APP", "All history", None),
    "PREV_CNT_APP_RECENT": ("application_previous", "Count with DAYS_DECISION >= -365", "Last 365 days", None),
    "PREV_CNT_REFUSED_RECENT": (
        "application_previous", "Refused count with DAYS_DECISION >= -365", "Last 365 days", None
    ),
    "PREV_DAYS_LAST_APP": ("application_previous", "Max DAYS_DECISION", "All history", None),
    "PREV_CREDIT_TO_APP": (
        "application_previous", "Mean AMT_CREDIT / AMT_APPLICATION over approved applications with AMT_APPLICATION > 0",
        "All history", "No approved application with AMT_APPLICATION > 0"
    )
}

# Days in 100 years and in 18 years
DAYS_100_YEARS = 36525
DAYS_18_YEARS = 6574


def load_raw_tables(
    con: duckdb.DuckDBPyConnection,
    sample_rows: int | None = None
) -> dict:

    """
    Load the four raw tables from R2.

    Description:
        With sample_rows, keeps a sample of application_train stratified
        on TARGET, a random sample of application_test of the same size,
        and only the child records of the sampled applications. The
        sample is for development only.

    Args:
        con (duckdb.DuckDBPyConnection)     : Connection from get_connection().
        sample_rows (int | None)            : Rows to sample per application table (Default: None).

    Returns:
        dict: Raw tables (pd.DataFrame), keyed by table name.
    """

    tables = {name: load_data(con, f"raw/{name}") for name in RAW_TABLES}

    if sample_rows:
        train = tables["application_train"]
        tables["application_train"], _ = train_test_split(
            train,
            train_size = sample_rows,
            stratify = train[TARGET_COL],
            random_state = RANDOM_STATE
        )
        tables["application_test"] = tables["application_test"].sample(n = sample_rows, random_state = RANDOM_STATE)

        # Keep the child records of the sampled applications
        ids = pd.concat([tables["application_train"][ID_COL], tables["application_test"][ID_COL]])
        for name in CHILD_COLUMNS:
            tables[name] = tables[name][tables[name][ID_COL].isin(ids)]

    return tables


def load_data_dictionary(
    path: str
) -> pd.DataFrame:

    """
    Load the Kaggle data dictionary.

    Description:
        Reads HomeCredit_columns_description.csv and renames the entry
        SK_BUREAU_ID to SK_ID_BUREAU, the name used in the bureau table.

    Args:
        path (str)                          : Path of the CSV file.

    Returns:
        pd.DataFrame: Columns dictionary_table, column, meaning, special.
    """

    dictionary = pd.read_csv(path, encoding = "cp1252", index_col = 0)
    dictionary.columns = ["dictionary_table", "column", "meaning", "special"]
    dictionary["column"] = dictionary["column"].str.strip().replace("SK_BUREAU_ID", "SK_ID_BUREAU")

    return dictionary


def is_number(
    values: pd.Series
) -> bool:

    """
    Tell whether a column is numeric.

    Description:
        Boolean columns are treated as categories, not as numbers.

    Args:
        values (pd.Series)                  : Column to check.

    Returns:
        bool: True for numeric, False for text and boolean columns.
    """

    is_boolean = pd.api.types.is_bool_dtype(values)

    return pd.api.types.is_numeric_dtype(values) and not is_boolean


def describe_column(
    column: str,
    is_numeric: bool
) -> dict:

    """
    Give the unit and expected range of a raw column.

    Description:
        Rules follow the Kaggle naming convention. The special value
        365243 of the DAYS columns is outside the expected range by design.

    Args:
        column (str)                        : Column name.
        is_numeric (bool)                   : True when the column is numeric.

    Returns:
        dict: Keys unit, expected_min, expected_max (None = no bound).
    """

    # Exact names first, then prefixes
    exact = {
        "TARGET": ("flag 0/1", 0, 1),
        "DAYS_BIRTH": ("days before application", -DAYS_100_YEARS, -DAYS_18_YEARS),
        "OWN_CAR_AGE": ("years", 0, 100),
        "HOUR_APPR_PROCESS_START": ("hour of day", 0, 23),
        "REGION_POPULATION_RELATIVE": ("normalised", 0, 1),
        "REGION_RATING_CLIENT": ("rating", 1, 3),
        "REGION_RATING_CLIENT_W_CITY": ("rating", 1, 3),
        "CREDIT_DAY_OVERDUE": ("days past due", 0, None),
        "CNT_PAYMENT": ("credit term", 0, None),
        "SELLERPLACE_AREA": ("selling area", 0, None),
        "RATE_DOWN_PAYMENT": ("normalised", 0, None),
        "RATE_INTEREST_PRIMARY": ("normalised", 0, None),
        "RATE_INTEREST_PRIVILEGED": ("normalised", 0, None)
    }
    prefixes = [
        ("SK_ID", ("identifier", 1, None)),
        ("AMT_REQ_CREDIT_BUREAU", ("count", 0, None)),
        ("AMT_", ("currency amount", 0, None)),
        ("CNT_", ("count", 0, None)),
        ("OBS_", ("count", 0, None)),
        ("DEF_", ("count", 0, None)),
        ("EXT_SOURCE", ("normalised", 0, 1)),
        ("FLAG_", ("flag 0/1", 0, 1)),
        ("NFLAG_", ("flag 0/1", 0, 1)),
        ("REG_", ("flag 0/1", 0, 1)),
        ("LIVE_", ("flag 0/1", 0, 1))
    ]

    if not is_numeric:
        unit, low, high = "category", None, None
    elif column in exact:
        unit, low, high = exact[column]
    elif column in FUTURE_DAYS:
        unit, low, high = "days relative to application", -DAYS_100_YEARS, DAYS_100_YEARS
    elif column.startswith("DAYS_"):
        unit, low, high = "days before application", -DAYS_100_YEARS, 0
    else:
        # Remaining numeric columns are the normalised building attributes
        unit, low, high = next((rule for prefix, rule in prefixes if column.startswith(prefix)), ("normalised", 0, 1))

    return {"unit": unit, "expected_min": low, "expected_max": high}


def build_column_metadata(
    tables: dict,
    dictionary: pd.DataFrame
) -> pd.DataFrame:

    """
    Describe every column of the raw tables.

    Description:
        Roles are id, target, factor and drop. In the child tables a
        column is a factor when the aggregation uses it. Building
        attributes in _MODE and _MEDI version are dropped when the _AVG
        version exists. Constant columns are found by the anomaly check.

    Args:
        tables (dict)                       : Raw tables from load_raw_tables().
        dictionary (pd.DataFrame)           : Data dictionary from load_data_dictionary().

    Returns:
        pd.DataFrame: One row per table and column.
    """

    rows = []
    for name, df in tables.items():
        for column in df.columns:

            # Role and the reason for it
            stem, _, suffix = column.rpartition("_")
            if column.startswith("SK_ID"):
                role, reason = "id", "Key"
            elif column == TARGET_COL:
                role, reason = "target", "Default flag"
            elif name in CHILD_COLUMNS and column not in CHILD_COLUMNS[name]:
                role, reason = "drop", "Not used in the aggregation"
            elif name in CHILD_COLUMNS:
                role, reason = "factor", "Input of the aggregation"
            elif suffix in ["MODE", "MEDI"] and f"{stem}_AVG" in df.columns:
                role, reason = "drop", "Same measure as the _AVG version"
            else:
                role, reason = "factor", "Candidate factor"

            is_numeric = is_number(df[column])
            rows.append({
                "table": name,
                "column": column,
                "dictionary_table": RAW_TABLES[name],
                "dtype": str(df[column].dtype),
                **describe_column(column, is_numeric),
                "role": role,
                "role_reason": reason
            })

    metadata = pd.DataFrame(rows).merge(
        dictionary[["dictionary_table", "column", "meaning", "special"]],
        on = ["dictionary_table", "column"],
        how = "left",
        validate = "many_to_one"
    )

    return metadata[[
        "table", "column", "meaning", "special", "dtype", "unit",
        "expected_min", "expected_max", "role", "role_reason"
    ]]


def check_structure(
    tables: dict
) -> dict:

    """
    Check keys, duplicates and links between the raw tables.

    Description:
        Counts duplicates and orphans without changing the data. The
        notebook asserts the results.

    Args:
        tables (dict)                       : Raw tables from load_raw_tables().

    Returns:
        dict: keys (pd.DataFrame), links (pd.DataFrame), application_overlap (int).
    """

    train_ids = tables["application_train"][ID_COL]
    test_ids = tables["application_test"][ID_COL]

    # Keys and full-row duplicates
    keys = pd.DataFrame([
        {
            "table": name,
            "rows": len(df),
            "columns": df.shape[1],
            "key": TABLE_KEYS[name],
            "missing_keys": int(df[TABLE_KEYS[name]].isna().sum()),
            "duplicate_keys": int(df[TABLE_KEYS[name]].duplicated().sum()),
            "duplicate_rows": int(df.duplicated().sum())
        }
        for name, df in tables.items()
    ])

    # Links from the child tables to the applications
    all_ids = pd.concat([train_ids, test_ids])
    links = pd.DataFrame([
        {
            "child_table": name,
            "train_with_records_%": float(train_ids.isin(tables[name][ID_COL]).mean() * 100),
            "test_with_records_%": float(test_ids.isin(tables[name][ID_COL]).mean() * 100),
            "orphan_records": int((~tables[name][ID_COL].isin(all_ids)).sum())
        }
        for name in CHILD_COLUMNS
    ])

    return {
        "keys": keys,
        "links": links,
        "application_overlap": int(train_ids.isin(test_ids).sum())
    }


def profile_table(
    df: pd.DataFrame
) -> pd.DataFrame:

    """
    Profile every column of a table.

    Description:
        Distribution statistics are given for numeric columns only. The
        share of the most frequent value is measured over all rows.

    Args:
        df (pd.DataFrame)                   : Table to profile.

    Returns:
        pd.DataFrame: One row per column.
    """

    rows = []
    for column in df.columns:
        values = df[column]
        counts = values.value_counts()
        row = {
            "column": column,
            "dtype": str(values.dtype),
            "missing_%": float(values.isna().mean() * 100),
            "unique": len(counts),
            "top_value": str(counts.index[0]) if len(counts) else None,
            "top_share_%": float(counts.iloc[0] / len(df) * 100) if len(counts) else np.nan
        }

        # Distribution of numeric columns
        if is_number(values):
            quantiles = values.quantile([0, 0.01, 0.25, 0.5, 0.75, 0.99, 1])
            row.update(dict(zip(["min", "p1", "p25", "median", "p75", "p99", "max"], quantiles)))
            row["zeros"] = int((values == 0).sum())
            row["negatives"] = int((values < 0).sum())
        rows.append(row)

    return pd.DataFrame(rows)


def check_anomalies(
    tables: dict,
    metadata: pd.DataFrame,
    extreme_multiple: float = 10.0
) -> pd.DataFrame:

    """
    Build the anomaly log of the raw tables.

    Description:
        Checks sentinel values, placeholder categories, values outside
        the expected range, contradictions between columns, duplicate
        previous applications, extreme values and constant columns.
        Status "Rule" means the treatment is fixed in the specification,
        "Decide" means the project owner must choose, "Decided" means the
        owner has chosen (OWNER_DECISIONS), and "Info" means no treatment
        is needed. Nothing is changed in the data.

    Args:
        tables (dict)                       : Raw tables from load_raw_tables().
        metadata (pd.DataFrame)             : Output of build_column_metadata().
        extreme_multiple (float)            : A value is extreme above this multiple of p99 (Default: 10.0).

    Returns:
        pd.DataFrame: One row per finding with at least one affected row.
    """

    findings = []

    def add_finding(
        name: str,
        column: str,
        issue: str,
        mask: pd.Series,
        treatment: str,
        status: str
    ) -> None:

        """
        Append one finding to the log when any row is affected.

        Description:
            The default rate is filled for application_train only.

        Args:
            name (str)                      : Table name.
            column (str)                    : Affected column or columns.
            issue (str)                     : What is wrong.
            mask (pd.Series)                : True for affected rows.
            treatment (str)                 : Applied or proposed treatment.
            status (str)                    : "Rule", "Decide" or "Info".

        Returns:
            None: The finding is appended to findings.
        """

        affected = int(mask.sum())
        if affected:
            df = tables[name]
            findings.append({
                "table": name,
                "column": column,
                "issue": issue,
                "affected_rows": affected,
                "affected_%": float(affected / len(df) * 100),
                "default_rate_%": float(df.loc[mask, TARGET_COL].mean() * 100) if TARGET_COL in df else np.nan,
                "treatment": treatment,
                "status": status
            })

    # Column by column checks
    for item in metadata.itertuples():
        name, column = item.table, item.column
        values = tables[name][column]
        is_application = name not in CHILD_COLUMNS

        if item.unit == "category":
            for placeholder in PLACEHOLDERS:
                add_finding(
                    name, column, f"Placeholder category {placeholder}", values == placeholder,
                    "Keep as its own category", "Rule"
                )
            continue
        if item.role in ["id", "target"]:
            continue

        # Sentinel value
        is_special = pd.Series(False, index = values.index)
        if column.startswith("DAYS_"):
            is_special = values == DAYS_SPECIAL
            add_finding(
                name, column, f"Sentinel value {DAYS_SPECIAL}", is_special,
                "Keep; optbinning special code" if is_application else "Set to missing before aggregation", "Rule"
            )

        # Values outside the expected range
        used = item.role == "factor"
        treatment, status = ("Owner to decide", "Decide") if used else ("None; column not used", "Info")
        if pd.notna(item.expected_min):
            add_finding(
                name, column, f"Below expected minimum {item.expected_min:g}",
                values < item.expected_min, treatment, status
            )
        if pd.notna(item.expected_max):
            add_finding(
                name, column, f"Above expected maximum {item.expected_max:g}",
                (values > item.expected_max) & ~is_special, treatment, status
            )

        # Extreme values of amounts and counts
        if item.unit in ["currency amount", "count", "days past due"]:
            limit = float(values.quantile(0.99)) * extreme_multiple
            if limit > 0:
                add_finding(
                    name, column, f"Extreme value above {extreme_multiple:g} x p99 (max {values.max():,.0f})",
                    values > limit, "Keep; binning absorbs outliers", "Rule" if used else "Info"
                )

    # Contradictions between application columns
    for name in ["application_train", "application_test"]:
        df = tables[name]
        no_treatment = "Owner to decide"
        add_finding(
            name, "AMT_ANNUITY, AMT_CREDIT", "Annuity above credit amount",
            df["AMT_ANNUITY"] > df["AMT_CREDIT"], no_treatment, "Decide"
        )
        add_finding(
            name, "DAYS_EMPLOYED, DAYS_BIRTH", "Employment starts before birth",
            df["DAYS_EMPLOYED"] < df["DAYS_BIRTH"], no_treatment, "Decide"
        )
        add_finding(
            name, "FLAG_OWN_CAR, OWN_CAR_AGE", "Owns a car but car age is missing",
            (df["FLAG_OWN_CAR"] == "Y") & df["OWN_CAR_AGE"].isna(), "Keep as missing", "Info"
        )
        add_finding(
            name, "FLAG_OWN_CAR, OWN_CAR_AGE", "No car but car age is filled",
            (df["FLAG_OWN_CAR"] == "N") & df["OWN_CAR_AGE"].notna(), no_treatment, "Decide"
        )
        add_finding(
            name, "CNT_FAM_MEMBERS, CNT_CHILDREN", "Family members not above number of children",
            df["CNT_FAM_MEMBERS"] <= df["CNT_CHILDREN"], no_treatment, "Decide"
        )
        for days in [30, 60]:
            add_finding(
                name, f"DEF_{days}_CNT_SOCIAL_CIRCLE", "More defaults than observations in social circle",
                df[f"DEF_{days}_CNT_SOCIAL_CIRCLE"] > df[f"OBS_{days}_CNT_SOCIAL_CIRCLE"], no_treatment, "Decide"
            )

    # Bureau records
    bureau = tables["application_bureau"]
    active = bureau["CREDIT_ACTIVE"] == "Active"
    add_finding(
        "application_bureau", "DAYS_CREDIT", "Opened on the application date (0)",
        bureau["DAYS_CREDIT"] == 0, "Remove; only records before the application", "Rule"
    )
    add_finding(
        "application_bureau", "CREDIT_CURRENCY", "Not in currency 1; sums mix currencies",
        bureau["CREDIT_CURRENCY"] != "currency 1", "Owner to decide", "Decide"
    )
    add_finding(
        "application_bureau", "CREDIT_ACTIVE, DAYS_ENDDATE_FACT", "Active credit with an actual end date",
        active & bureau["DAYS_ENDDATE_FACT"].notna(), "None; status is used as reported", "Info"
    )
    add_finding(
        "application_bureau", "CREDIT_ACTIVE, AMT_CREDIT_SUM_DEBT", "Closed credit with debt above 0",
        (bureau["CREDIT_ACTIVE"] == "Closed") & (bureau["AMT_CREDIT_SUM_DEBT"] > 0),
        "None; debt is summed over active credits only", "Info"
    )
    add_finding(
        "application_bureau", "CREDIT_ACTIVE, AMT_CREDIT_SUM_DEBT", "Active credit with missing debt",
        active & bureau["AMT_CREDIT_SUM_DEBT"].isna(), "Owner to decide", "Decide"
    )

    # Previous applications
    previous = tables["application_previous"]
    add_finding(
        "application_previous", "FLAG_LAST_APPL_PER_CONTRACT", "Duplicate application of one contract (N)",
        previous["FLAG_LAST_APPL_PER_CONTRACT"] == "N", "Keep only Y rows", "Rule"
    )
    add_finding(
        "application_previous", "NFLAG_LAST_APPL_IN_DAY", "Not the last application of the day (0)",
        previous["NFLAG_LAST_APPL_IN_DAY"] == 0, "Owner to decide", "Decide"
    )
    add_finding(
        "application_previous", "AMT_APPLICATION", "Approved with application amount 0",
        (previous["NAME_CONTRACT_STATUS"] == "Approved") & (previous["AMT_APPLICATION"] == 0),
        "Excluded from PREV_CREDIT_TO_APP by its definition", "Rule"
    )

    # Constant columns, application files checked together and apart
    applications = pd.concat([tables["application_train"], tables["application_test"]])
    for item in metadata.itertuples():
        values = tables[item.table][item.column]
        if values.nunique(dropna = False) == 1:
            is_child = item.table in CHILD_COLUMNS
            constant = is_child or applications[item.column].nunique(dropna = False) == 1
            add_finding(
                item.table, item.column,
                "Constant column" if constant else "Constant in this file only",
                pd.Series(True, index = values.index),
                "Drop" if constant else "Keep; varies in the other application file",
                "Rule" if constant else "Info"
            )

    # Fill in the decisions already made by the project owner
    for finding in findings:
        decision = OWNER_DECISIONS.get((finding["table"], finding["column"], finding["issue"]))
        if finding["status"] == "Decide" and decision:
            finding["treatment"], finding["status"] = decision, "Decided"

    return pd.DataFrame(findings)


def clean_tables(
    tables: dict
) -> dict:

    """
    Apply the anomaly treatments and combine the application files.

    Description:
        Fixed rules only, nothing is fitted from the data. The child
        tables keep only the columns used by the treatments and the
        aggregation. The raw tables are not changed.

    Args:
        tables (dict)                       : Raw tables from load_raw_tables().

    Returns:
        dict: application, bureau, previous (pd.DataFrame) and log (pd.DataFrame).
    """

    log = []

    def add_step(
        table: str,
        step: str,
        rows_before: int,
        rows_after: int,
        values_changed: int = 0
    ) -> None:

        """
        Append one cleaning step to the log.

        Description:
            Records removed rows and changed values.

        Args:
            table (str)                     : Table name.
            step (str)                      : Treatment applied.
            rows_before (int)               : Rows before the step.
            rows_after (int)                : Rows after the step.
            values_changed (int)            : Values changed by the step (Default: 0).

        Returns:
            None: The step is appended to log.
        """

        log.append({
            "table": table,
            "step": step,
            "rows_before": rows_before,
            "rows_removed": rows_before - rows_after,
            "rows_after": rows_after,
            "values_changed": values_changed
        })

    # Applications: both files together, invalid city rating to missing
    application = pd.concat([tables["application_train"], tables["application_test"]], ignore_index = True)
    invalid = application["REGION_RATING_CLIENT_W_CITY"] < 1
    application["REGION_RATING_CLIENT_W_CITY"] = application["REGION_RATING_CLIENT_W_CITY"].mask(invalid)
    add_step(
        "application", "REGION_RATING_CLIENT_W_CITY below 1 set to missing",
        len(application), len(application), int(invalid.sum())
    )

    # Boolean column to text, as binning needs text categories
    emergency = application["EMERGENCYSTATE_MODE"]
    application["EMERGENCYSTATE_MODE"] = emergency.astype(object).map({True: "Yes", False: "No"})
    add_step(
        "application", "EMERGENCYSTATE_MODE from boolean to Yes / No",
        len(application), len(application), int(emergency.notna().sum())
    )

    # Bureau: only credits opened before the application, negative debt to 0
    raw = tables["application_bureau"]
    bureau = raw.loc[raw["DAYS_CREDIT"] < 0, [ID_COL] + CHILD_COLUMNS["application_bureau"]].reset_index(drop = True)
    add_step("application_bureau", "Keep DAYS_CREDIT < 0", len(raw), len(bureau))
    negative = bureau["AMT_CREDIT_SUM_DEBT"] < 0
    bureau["AMT_CREDIT_SUM_DEBT"] = bureau["AMT_CREDIT_SUM_DEBT"].mask(negative, 0)
    add_step(
        "application_bureau", "Negative AMT_CREDIT_SUM_DEBT set to 0",
        len(bureau), len(bureau), int(negative.sum())
    )

    # Previous applications: last application per contract, decided before the application
    raw = tables["application_previous"]
    columns = [ID_COL] + CHILD_COLUMNS["application_previous"] + PREVIOUS_SPECIAL_COLUMNS
    last = raw.loc[raw["FLAG_LAST_APPL_PER_CONTRACT"] == "Y", columns]
    add_step("application_previous", "Keep FLAG_LAST_APPL_PER_CONTRACT = Y", len(raw), len(last))
    previous = last[last["DAYS_DECISION"] < 0].reset_index(drop = True)
    add_step("application_previous", "Keep DAYS_DECISION < 0", len(last), len(previous))
    special = previous[PREVIOUS_SPECIAL_COLUMNS] == DAYS_SPECIAL
    previous[PREVIOUS_SPECIAL_COLUMNS] = previous[PREVIOUS_SPECIAL_COLUMNS].mask(special)
    add_step(
        "application_previous", f"{DAYS_SPECIAL} set to missing in five DAYS columns",
        len(previous), len(previous), int(special.sum().sum())
    )

    return {"application": application, "bureau": bureau, "previous": previous, "log": pd.DataFrame(log)}


def aggregate_bureau(
    bureau: pd.DataFrame
) -> pd.DataFrame:

    """
    Aggregate cleaned bureau records to one row per application.

    Description:
        Logic of the BUR_ factors in FACTOR_DEFINITIONS. Sums ignore
        missing values and are missing when every value is missing.

    Args:
        bureau (pd.DataFrame)               : Cleaned bureau table from clean_tables().

    Returns:
        pd.DataFrame: SK_ID_CURR and the BUR_ factors.
    """

    ids = bureau[ID_COL]
    is_active = bureau["CREDIT_ACTIVE"] == "Active"
    has_debt = bureau["AMT_CREDIT_SUM_DEBT"].notna()
    is_card = is_active & (bureau["CREDIT_TYPE"] == "Credit card") & has_debt

    # Factors over all credits
    factors = bureau.groupby(ID_COL).agg(
        BUR_CNT_CREDIT = ("DAYS_CREDIT", "size"),
        BUR_DAYS_LAST_CREDIT = ("DAYS_CREDIT", "max"),
        BUR_AMT_OVERDUE = ("AMT_CREDIT_SUM_OVERDUE", "sum"),
        BUR_MAX_DAY_OVERDUE = ("CREDIT_DAY_OVERDUE", "max"),
        BUR_MAX_AMT_OVERDUE = ("AMT_CREDIT_MAX_OVERDUE", "max")
    )
    factors["BUR_CNT_ACTIVE"] = is_active.groupby(ids).sum()
    factors["BUR_CNT_CREDIT_RECENT"] = (bureau["DAYS_CREDIT"] >= -RECENT_DAYS).groupby(ids).sum()

    # Debt over active credits, 0 when there is no active credit
    debt = bureau[is_active].groupby(ID_COL)["AMT_CREDIT_SUM_DEBT"].sum(min_count = 1)
    factors["BUR_AMT_DEBT_ACTIVE"] = debt.reindex(factors.index).mask(factors["BUR_CNT_ACTIVE"] == 0, 0)

    # Utilisation of active credit cards with a debt value
    cards = bureau[is_card].groupby(ID_COL)
    credit = cards["AMT_CREDIT_SUM"].sum()
    factors["BUR_CC_UTIL_ACTIVE"] = cards["AMT_CREDIT_SUM_DEBT"].sum() / credit.where(credit > 0)

    # Column order of the feature dictionary
    names = [name for name in FACTOR_DEFINITIONS if name.startswith("BUR_")]

    return factors[names].reset_index()


def aggregate_previous(
    previous: pd.DataFrame
) -> pd.DataFrame:

    """
    Aggregate cleaned previous applications to one row per application.

    Description:
        Logic of the PREV_ factors in FACTOR_DEFINITIONS.
        PREV_CREDIT_TO_APP is the mean of the ratios per application.

    Args:
        previous (pd.DataFrame)             : Cleaned previous applications from clean_tables().

    Returns:
        pd.DataFrame: SK_ID_CURR and the PREV_ factors.
    """

    ids = previous[ID_COL]
    is_approved = previous["NAME_CONTRACT_STATUS"] == "Approved"
    is_refused = previous["NAME_CONTRACT_STATUS"] == "Refused"
    is_recent = previous["DAYS_DECISION"] >= -RECENT_DAYS

    # Counts and recency
    factors = previous.groupby(ID_COL).agg(
        PREV_CNT_APP = ("DAYS_DECISION", "size"),
        PREV_DAYS_LAST_APP = ("DAYS_DECISION", "max")
    )
    factors["PREV_CNT_APPROVED"] = is_approved.groupby(ids).sum()
    factors["PREV_CNT_REFUSED"] = is_refused.groupby(ids).sum()
    factors["PREV_CNT_APP_RECENT"] = is_recent.groupby(ids).sum()
    factors["PREV_CNT_REFUSED_RECENT"] = (is_refused & is_recent).groupby(ids).sum()
    factors["PREV_REFUSAL_RATE"] = factors["PREV_CNT_REFUSED"] / factors["PREV_CNT_APP"]

    # Granted to requested amount of approved applications
    valid = previous[is_approved & (previous["AMT_APPLICATION"] > 0)]
    factors["PREV_CREDIT_TO_APP"] = (valid["AMT_CREDIT"] / valid["AMT_APPLICATION"]).groupby(valid[ID_COL]).mean()

    # Column order of the feature dictionary
    names = [name for name in FACTOR_DEFINITIONS if name.startswith("PREV_")]

    return factors[names].reset_index()


def build_feature_dictionary() -> pd.DataFrame:

    """
    List the aggregated factors with their definition.

    Description:
        Turns FACTOR_DEFINITIONS into a table.

    Args:
        None.

    Returns:
        pd.DataFrame: One row per aggregated factor.
    """

    return pd.DataFrame([
        {
            "factor": name,
            "source_table": source,
            "logic": logic,
            "time_window": window,
            "missing_when": "No history" if cause is None else f"No history. {cause}"
        }
        for name, (source, logic, window, cause) in FACTOR_DEFINITIONS.items()
    ])


def reconcile_counts(
    factors: pd.DataFrame,
    bureau: pd.DataFrame,
    previous: pd.DataFrame
) -> pd.DataFrame:

    """
    Compare the sum of each count factor with the child row count.

    Description:
        The child row count uses the filter of the factor on the cleaned
        table. The notebook asserts that every difference is 0.

    Args:
        factors (pd.DataFrame)              : Joined data from join_factors().
        bureau (pd.DataFrame)               : Cleaned bureau table.
        previous (pd.DataFrame)             : Cleaned previous applications.

    Returns:
        pd.DataFrame: One row per count factor.
    """

    refused = previous["NAME_CONTRACT_STATUS"] == "Refused"
    recent = previous["DAYS_DECISION"] >= -RECENT_DAYS
    child_rows = {
        "BUR_CNT_CREDIT": len(bureau),
        "BUR_CNT_ACTIVE": (bureau["CREDIT_ACTIVE"] == "Active").sum(),
        "BUR_CNT_CREDIT_RECENT": (bureau["DAYS_CREDIT"] >= -RECENT_DAYS).sum(),
        "PREV_CNT_APP": len(previous),
        "PREV_CNT_APPROVED": (previous["NAME_CONTRACT_STATUS"] == "Approved").sum(),
        "PREV_CNT_REFUSED": refused.sum(),
        "PREV_CNT_APP_RECENT": recent.sum(),
        "PREV_CNT_REFUSED_RECENT": (refused & recent).sum()
    }
    result = pd.DataFrame([
        {"factor": name, "factor_sum": int(factors[name].sum()), "child_rows": int(rows)}
        for name, rows in child_rows.items()
    ])
    result["difference"] = result["factor_sum"] - result["child_rows"]

    return result


def recompute_factors(
    tables: dict,
    application_id: int
) -> dict:

    """
    Recompute the aggregated factors of one application row by row.

    Description:
        Independent check of the aggregation: plain Python loops over the
        raw child rows, with the cleaning rules applied again.

    Args:
        tables (dict)                       : Raw tables from load_raw_tables().
        application_id (int)                : SK_ID_CURR to recompute.

    Returns:
        dict: Factor values keyed by factor name.
    """

    # Child rows of the application, cleaning rules applied
    bureau, previous = [
        tables[name].loc[tables[name][ID_COL] == application_id].to_dict("records")
        for name in ["application_bureau", "application_previous"]
    ]
    bureau = [row for row in bureau if row["DAYS_CREDIT"] < 0]
    previous = [row for row in previous if row["FLAG_LAST_APPL_PER_CONTRACT"] == "Y" and row["DAYS_DECISION"] < 0]

    # Row subsets
    active = [row for row in bureau if row["CREDIT_ACTIVE"] == "Active"]
    cards = [row for row in active if row["CREDIT_TYPE"] == "Credit card"]
    refused = [row for row in previous if row["NAME_CONTRACT_STATUS"] == "Refused"]
    approved = [row for row in previous if row["NAME_CONTRACT_STATUS"] == "Approved"]

    # Non-missing amounts
    debts = [max(row["AMT_CREDIT_SUM_DEBT"], 0) for row in active if pd.notna(row["AMT_CREDIT_SUM_DEBT"])]
    cards = [row for row in cards if pd.notna(row["AMT_CREDIT_SUM_DEBT"])]
    card_debts = [max(row["AMT_CREDIT_SUM_DEBT"], 0) for row in cards]
    card_credit = sum(row["AMT_CREDIT_SUM"] for row in cards if pd.notna(row["AMT_CREDIT_SUM"]))
    max_overdue = [row["AMT_CREDIT_MAX_OVERDUE"] for row in bureau if pd.notna(row["AMT_CREDIT_MAX_OVERDUE"])]
    ratios = [row["AMT_CREDIT"] / row["AMT_APPLICATION"] for row in approved if row["AMT_APPLICATION"] > 0]

    return {
        "BUR_CNT_CREDIT": len(bureau),
        "BUR_CNT_ACTIVE": len(active),
        "BUR_CNT_CREDIT_RECENT": len([row for row in bureau if row["DAYS_CREDIT"] >= -RECENT_DAYS]),
        "BUR_DAYS_LAST_CREDIT": max(row["DAYS_CREDIT"] for row in bureau),
        "BUR_AMT_DEBT_ACTIVE": sum(debts) if debts or not active else np.nan,
        "BUR_AMT_OVERDUE": sum(row["AMT_CREDIT_SUM_OVERDUE"] for row in bureau),
        "BUR_MAX_DAY_OVERDUE": max(row["CREDIT_DAY_OVERDUE"] for row in bureau),
        "BUR_MAX_AMT_OVERDUE": max(max_overdue) if max_overdue else np.nan,
        "BUR_CC_UTIL_ACTIVE": sum(card_debts) / card_credit if card_debts and card_credit > 0 else np.nan,
        "PREV_CNT_APP": len(previous),
        "PREV_CNT_APPROVED": len(approved),
        "PREV_CNT_REFUSED": len(refused),
        "PREV_REFUSAL_RATE": len(refused) / len(previous),
        "PREV_CNT_APP_RECENT": len([row for row in previous if row["DAYS_DECISION"] >= -RECENT_DAYS]),
        "PREV_CNT_REFUSED_RECENT": len([row for row in refused if row["DAYS_DECISION"] >= -RECENT_DAYS]),
        "PREV_DAYS_LAST_APP": max(row["DAYS_DECISION"] for row in previous),
        "PREV_CREDIT_TO_APP": sum(ratios) / len(ratios) if ratios else np.nan
    }


def spot_check_factors(
    factors: pd.DataFrame,
    tables: dict,
    n_ids: int = 5
) -> pd.DataFrame:

    """
    Compare the factors of a few applications with a manual recomputation.

    Description:
        Picks random applications with both bureau and previous history
        and compares each factor with recompute_factors().

    Args:
        factors (pd.DataFrame)              : Joined data from join_factors().
        tables (dict)                       : Raw tables from load_raw_tables().
        n_ids (int)                         : Applications to check (Default: 5).

    Returns:
        pd.DataFrame: One row per application and factor, with a match flag.
    """

    # Applications with history in both child tables
    has_history = factors["BUR_CNT_CREDIT"].notna() & factors["PREV_CNT_APP"].notna()
    picked = factors[has_history].sample(n = n_ids, random_state = RANDOM_STATE)

    rows = []
    for _, application in picked.iterrows():
        expected = recompute_factors(tables, application[ID_COL])
        for name in FACTOR_DEFINITIONS:
            rows.append({
                ID_COL: application[ID_COL],
                "factor": name,
                "aggregated": float(application[name]),
                "recomputed": float(expected[name])
            })
    result = pd.DataFrame(rows)
    result["match"] = np.isclose(result["aggregated"], result["recomputed"], rtol = 1e-9, equal_nan = True)

    return result


def join_factors(
    application: pd.DataFrame,
    bureau_factors: pd.DataFrame,
    previous_factors: pd.DataFrame
) -> pd.DataFrame:

    """
    Left join the aggregated factors to the applications.

    Description:
        Applications without history keep missing values. The join fails
        when a key is not unique on either side.

    Args:
        application (pd.DataFrame)          : Combined applications from clean_tables().
        bureau_factors (pd.DataFrame)       : Output of aggregate_bureau().
        previous_factors (pd.DataFrame)     : Output of aggregate_previous().

    Returns:
        pd.DataFrame: One row per SK_ID_CURR.
    """

    joined = application.merge(bureau_factors, on = ID_COL, how = "left", validate = "one_to_one")

    return joined.merge(previous_factors, on = ID_COL, how = "left", validate = "one_to_one")


def check_factor_missing(
    joined: pd.DataFrame,
    bureau: pd.DataFrame,
    previous: pd.DataFrame
) -> pd.DataFrame:

    """
    Explain the missing values of every aggregated factor.

    Description:
        Missing rows must equal the applications without history plus the
        applications whose factor cannot be computed. Causes are counted
        from the cleaned child tables, each application once. The notebook
        asserts that no missing row is unexplained.

    Args:
        joined (pd.DataFrame)               : Output of join_factors().
        bureau (pd.DataFrame)               : Cleaned bureau table.
        previous (pd.DataFrame)             : Cleaned previous applications.

    Returns:
        pd.DataFrame: One row per aggregated factor.
    """

    active = bureau[bureau["CREDIT_ACTIVE"] == "Active"]
    cards = active[active["CREDIT_TYPE"] == "Credit card"]
    approved = previous[(previous["NAME_CONTRACT_STATUS"] == "Approved") & (previous["AMT_APPLICATION"] > 0)]
    bureau_ids, previous_ids = set(bureau[ID_COL]), set(previous[ID_COL])
    active_ids, card_ids = set(active[ID_COL]), set(cards[ID_COL])

    # Applications whose cards have a debt value and a positive credit amount
    has_debt = cards["AMT_CREDIT_SUM_DEBT"].notna()
    with_debt = set(cards.loc[has_debt, ID_COL])
    with_credit = set(cards.loc[has_debt & (cards["AMT_CREDIT_SUM"] > 0), ID_COL])

    # Applications with history but nothing to compute
    causes = {
        "BUR_AMT_DEBT_ACTIVE": {
            "debt missing": active_ids - set(active.loc[active["AMT_CREDIT_SUM_DEBT"].notna(), ID_COL])
        },
        "BUR_MAX_AMT_OVERDUE": {
            "value missing": bureau_ids - set(bureau.loc[bureau["AMT_CREDIT_MAX_OVERDUE"].notna(), ID_COL])
        },
        "BUR_CC_UTIL_ACTIVE": {
            "no active card": bureau_ids - card_ids,
            "debt missing": card_ids - with_debt,
            "credit amount 0": (card_ids & with_debt) - with_credit
        },
        "PREV_CREDIT_TO_APP": {"no approved amount": previous_ids - set(approved[ID_COL])}
    }

    rows = []
    for name, (source, _, _, _) in FACTOR_DEFINITIONS.items():
        history = bureau_ids if source == "application_bureau" else previous_ids
        missing = int(joined[name].isna().sum())
        no_history = int((~joined[ID_COL].isin(history)).sum())
        counts = {cause: len(ids) for cause, ids in causes.get(name, {}).items()}
        rows.append({
            "factor": name,
            "missing_rows": missing,
            "missing_%": float(missing / len(joined) * 100),
            "no_history_rows": no_history,
            "not_computable_rows": sum(counts.values()),
            "cause": "; ".join(f"{cause}: {count:,}" for cause, count in counts.items()),
            "unexplained_rows": missing - no_history - sum(counts.values())
        })

    return pd.DataFrame(rows)


def assign_samples(
    joined: pd.DataFrame
) -> pd.DataFrame:

    """
    Assign every application to dev, validation or oot.

    Description:
        Labelled applications are sorted by SK_ID_CURR, so the split does
        not depend on file order, then split 70:30 stratified on TARGET.
        Applications without TARGET (raw application_test) are oot.

    Args:
        joined (pd.DataFrame)               : Output of join_factors().

    Returns:
        pd.DataFrame: Data sorted by SK_ID_CURR with the sample column added.
    """

    data = joined.sort_values(ID_COL, ignore_index = True)
    data[TARGET_COL] = data[TARGET_COL].astype("Int64")
    labelled = data[data[TARGET_COL].notna()]
    _, validation = train_test_split(
        labelled.index,
        test_size = TEST_SIZE,
        stratify = labelled[TARGET_COL].astype(int),
        random_state = RANDOM_STATE
    )

    # Position of the sample column: after the key and the target
    sample = pd.Series("dev", index = data.index)
    sample[validation] = "validation"
    sample[data[TARGET_COL].isna()] = "oot"
    data.insert(2, SAMPLE_COL, sample)

    return data


def summarise_samples(
    data: pd.DataFrame
) -> pd.DataFrame:

    """
    Count applications and defaults per sample.

    Description:
        The OOT sample has no TARGET, so its defaults are missing.

    Args:
        data (pd.DataFrame)                 : Output of assign_samples().

    Returns:
        pd.DataFrame: One row per sample.
    """

    summary = data.groupby(SAMPLE_COL).agg(
        applications = (ID_COL, "size"),
        unique_ids = (ID_COL, "nunique"),
        bads = (TARGET_COL, lambda values: values.sum() if values.notna().any() else np.nan),
        default_rate = (TARGET_COL, lambda values: values.astype(float).mean() * 100)
    )

    return summary.rename(columns = {"default_rate": "default_rate_%"}).loc[["dev", "validation", "oot"]]


def list_factors(
    data: pd.DataFrame
) -> list:

    """
    List the factor columns of the data.

    Description:
        All columns except the key, the target and the sample column.

    Args:
        data (pd.DataFrame)                 : Data with a sample column.

    Returns:
        list: Factor names in column order.
    """

    return [column for column in data.columns if column not in [ID_COL, TARGET_COL, SAMPLE_COL]]


def analyse_missing(
    data: pd.DataFrame,
    max_difference: float = 5.0
) -> pd.DataFrame:

    """
    Analyse the missing values of every factor and decide what to drop.

    Description:
        Shares and default rates are measured on dev, and the dev share
        is compared with oot. A factor is dropped when it is constant,
        when its missing share is above MAX_MISSING_SHARE, or when it is
        the _MODE or _MEDI version of a building attribute with an _AVG
        version. Nothing is imputed.

    Args:
        data (pd.DataFrame)                 : Output of assign_samples().
        max_difference (float)              : Flag above this dev to oot gap in percentage points (Default: 5.0).

    Returns:
        pd.DataFrame: One row per factor, highest missing share first.
    """

    dev, oot = data[data[SAMPLE_COL] == "dev"], data[data[SAMPLE_COL] == "oot"]
    target = dev[TARGET_COL].astype(float)

    rows = []
    for column in list_factors(data):
        is_missing = dev[column].isna()
        share, oot_share = float(is_missing.mean() * 100), float(oot[column].isna().mean() * 100)

        # Reason of the missing values
        if share == 0 and oot_share == 0:
            kind, reason = "None", ""
        elif column in MISSING_REASONS:
            kind, reason = MISSING_REASONS[column]
        elif column in FACTOR_DEFINITIONS:
            cause = FACTOR_DEFINITIONS[column][3]
            table = "bureau" if column.startswith("BUR_") else "previous application"
            both = column in ["BUR_AMT_DEBT_ACTIVE", "BUR_MAX_AMT_OVERDUE", "BUR_CC_UTIL_ACTIVE"]
            kind = "Both" if both else "Structural"
            reason = f"No {table} history" if cause is None else f"No {table} history. {cause}"
        elif column.startswith("AMT_REQ_CREDIT_BUREAU"):
            kind, reason = "Structural", "No bureau history"
        else:
            kind, reason = "Data quality", "Value not collected"

        # Drop decision
        stem, _, suffix = column.rpartition("_")
        if data[column].nunique(dropna = False) == 1:
            drop = "Constant"
        elif suffix in ["MODE", "MEDI"] and f"{stem}_AVG" in data.columns:
            drop = "Building duplicate"
        elif share > MAX_MISSING_SHARE * 100:
            drop = "Missing share too high"
        else:
            drop = ""

        rows.append({
            "factor": column,
            "missing_dev_%": share,
            "missing_oot_%": oot_share,
            "oot_minus_dev_pp": oot_share - share,
            "missing_shift": abs(oot_share - share) > max_difference,
            "missing_type": kind,
            "missing_reason": reason,
            "default_rate_missing_%": float(target[is_missing].mean() * 100),
            "default_rate_non_missing_%": float(target[~is_missing].mean() * 100),
            "drop_reason": drop
        })

    return pd.DataFrame(rows).sort_values("missing_dev_%", ascending = False, kind = "stable", ignore_index = True)


def bin_values(
    values: pd.Series,
    base: pd.Series,
    n_bins: int = 10
) -> pd.Series:

    """
    Put values into quantile bins or categories.

    Description:
        For analysis only; model binning is done in notebook 02. Numeric
        columns with more than n_bins distinct values use the quantiles
        of base as edges. Missing values and the special value of
        DAYS_EMPLOYED get their own bin.

    Args:
        values (pd.Series)                  : Values to bin.
        base (pd.Series)                    : Values that define the quantiles.
        n_bins (int)                        : Number of quantile bins (Default: 10).

    Returns:
        pd.Series: Ordered categorical bin labels.
    """

    is_special = pd.Series(False, index = values.index)
    if values.name == "DAYS_EMPLOYED":
        is_special = values == DAYS_SPECIAL
        base = base[base != DAYS_SPECIAL]

    # Quantile bins for continuous columns, own value otherwise
    if is_number(base) and base.nunique() > n_bins:
        edges = np.unique(base.quantile(np.arange(1, n_bins) / n_bins))
        bins = pd.cut(values.mask(is_special), [-np.inf, *edges, np.inf], precision = 4)
    else:
        bins = values.mask(is_special).astype("category")

    # Text labels, then separate bins for special and missing values
    bins = bins.cat.rename_categories([str(category) for category in bins.cat.categories])
    bins = bins.cat.add_categories(["Special", "Missing"]).cat.as_ordered()

    return bins.mask(is_special, "Special").fillna("Missing")


def summarise_default_rate(
    data: pd.DataFrame,
    column: str,
    n_bins: int = 10
) -> pd.DataFrame:

    """
    Default rate of a factor by category or quantile.

    Description:
        Uses all labelled applications (raw application_train).

    Args:
        data (pd.DataFrame)                 : Output of assign_samples().
        column (str)                        : Factor to analyse.
        n_bins (int)                        : Number of quantile bins (Default: 10).

    Returns:
        pd.DataFrame: One row per bin with at least one application.
    """

    train = data[data[SAMPLE_COL] != "oot"]
    bins = bin_values(train[column], train[column], n_bins = n_bins)
    result = train[TARGET_COL].astype(int).groupby(bins, observed = True).agg(["size", "sum", "mean"])
    result.columns = ["applications", "bads", "default_rate_%"]
    result["default_rate_%"] = result["default_rate_%"] * 100
    result.insert(0, "factor", column)

    return result.rename_axis("bin").reset_index()[["factor", "bin", "applications", "bads", "default_rate_%"]]


def screen_factors(
    data: pd.DataFrame,
    factors: list
) -> pd.DataFrame:

    """
    Screen factors for leakage and drift.

    Description:
        The screening IV uses all labelled applications in deciles and is
        only a leakage signal; the IV for factor selection is computed in
        notebook 02 on dev. The PSI compares oot with raw application_train
        on the deciles of raw application_train.

    Args:
        data (pd.DataFrame)                 : Output of assign_samples().
        factors (list)                      : Factors to screen.

    Returns:
        pd.DataFrame: Factor, screening_iv and psi, highest IV first.
    """

    is_train = data[SAMPLE_COL] != "oot"
    is_bad = data[TARGET_COL].fillna(0).astype(int) == 1

    rows = []
    for column in factors:
        bins = bin_values(data[column], data.loc[is_train, column])
        train_bins = bins[is_train]
        rows.append({
            "factor": column,
            "screening_iv": calculate_iv(
                train_bins[~is_bad[is_train]].value_counts(),
                train_bins[is_bad[is_train]].value_counts()
            ),
            "psi": calculate_psi(train_bins.value_counts(), bins[~is_train].value_counts())
        })

    return pd.DataFrame(rows).sort_values("screening_iv", ascending = False, ignore_index = True)


def build_row_waterfall(
    tables: dict,
    cleaned: dict,
    final: pd.DataFrame
) -> pd.DataFrame:

    """
    Count rows per sample from the raw tables to the final data.

    Description:
        Child records are assigned to the sample of their application.

    Args:
        tables (dict)                       : Raw tables from load_raw_tables().
        cleaned (dict)                      : Output of clean_tables().
        final (pd.DataFrame)                : Final data with a sample column.

    Returns:
        pd.DataFrame: One row per table and stage.
    """

    samples = final.set_index(ID_COL)[SAMPLE_COL]
    raw_application = pd.concat([tables["application_train"][ID_COL], tables["application_test"][ID_COL]])
    stages = [
        ("Applications", "Raw", raw_application),
        ("Applications", "After cleaning", cleaned["application"][ID_COL]),
        ("Applications", "Final", final[ID_COL]),
        ("Bureau records", "Raw", tables["application_bureau"][ID_COL]),
        ("Bureau records", "After cleaning", cleaned["bureau"][ID_COL]),
        ("Previous applications", "Raw", tables["application_previous"][ID_COL]),
        ("Previous applications", "After cleaning", cleaned["previous"][ID_COL])
    ]

    rows = []
    for table, stage, ids in stages:
        counts = ids.map(samples).value_counts()
        rows.append({
            "table": table,
            "stage": stage,
            **{name: int(counts.get(name, 0)) for name in ["dev", "validation", "oot"]},
            "total": len(ids)
        })

    return pd.DataFrame(rows)


def build_column_waterfall(
    raw_columns: int,
    missing: pd.DataFrame,
    final: pd.DataFrame
) -> pd.DataFrame:

    """
    Count columns from the raw application file to the final data.

    Description:
        Each dropped factor is counted once, under its drop reason. The
        notebook asserts that the steps add up to the final column count.

    Args:
        raw_columns (int)                   : Columns of raw application_train.
        missing (pd.DataFrame)              : Output of analyse_missing().
        final (pd.DataFrame)                : Final data.

    Returns:
        pd.DataFrame: Step, change and columns after the step.
    """

    dropped = missing["drop_reason"].value_counts()
    steps = [
        ("Raw application columns", raw_columns),
        ("Aggregated factors added", len(FACTOR_DEFINITIONS)),
        ("Sample column added", 1),
        ("Dropped: constant", -int(dropped.get("Constant", 0))),
        ("Dropped: missing share too high", -int(dropped.get("Missing share too high", 0))),
        ("Dropped: building duplicate", -int(dropped.get("Building duplicate", 0)))
    ]
    waterfall = pd.DataFrame(steps, columns = ["step", "change"])
    waterfall["columns_after"] = waterfall["change"].cumsum()
    waterfall.loc[len(waterfall)] = ["Final", 0, final.shape[1]]

    return waterfall


def export_dataset(
    con: duckdb.DuckDBPyConnection,
    df: pd.DataFrame,
    path: str,
    overwrite: bool = False
) -> dict:

    """
    Save a dataset to R2 and read it back.

    Description:
        Stops when the target folder already holds files, because R2
        cannot recover overwritten data. After saving, the keys and the
        shape are read back and compared.

    Args:
        con (duckdb.DuckDBPyConnection)     : Connection from get_connection().
        df (pd.DataFrame)                   : Data to save.
        path (str)                          : Dataset folder, e.g. "processed/application_factors".
        overwrite (bool)                    : Allow replacing an existing dataset (Default: False).

    Returns:
        dict: path, rows, columns and verified (bool).
    """

    existing = con.execute(f"SELECT count(*) FROM glob('r2://{BUCKET}/{path}/**')").fetchall()[0][0]
    if existing and not overwrite:
        raise FileExistsError(f"{path} already exists on R2; ask before overwriting")

    save_data(con, df, path)

    # Read back and compare
    saved = load_data(con, path)
    verified = saved.shape == df.shape and list(saved.columns) == list(df.columns)
    verified = verified and bool((saved[ID_COL].to_numpy() == df[ID_COL].to_numpy()).all())
    verified = verified and bool((saved.isna().sum().to_numpy() == df.isna().sum().to_numpy()).all())

    return {"path": path, "rows": len(saved), "columns": saved.shape[1], "verified": verified}
