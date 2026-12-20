
import json
import re
from io import BytesIO

import pandas as pd
import numpy as np


# ============================================================
# 1. LOAD USER-UPLOADED DATASETS
# ============================================================

def load_uploaded_dataset(uploaded_file):
    """
    Load CSV, XLSX or XLS files uploaded through Streamlit.
    Returns a cleaned Pandas DataFrame.
    """

    file_name = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    try:

        if file_name.endswith(".csv"):

            df = None

            for encoding in ["utf-8", "utf-8-sig", "cp1252", "latin1"]:
                try:
                    df = pd.read_csv(
                        BytesIO(file_bytes),
                        encoding=encoding
                    )
                    break
                except UnicodeDecodeError:
                    continue

            if df is None:
                raise ValueError("Unable to decode the CSV file.")

        elif file_name.endswith((".xlsx", ".xls")):

            df = pd.read_excel(BytesIO(file_bytes))

        else:

            raise ValueError(
                "Unsupported file format. Upload CSV, XLSX or XLS."
            )

        if df.empty:
            raise ValueError("The uploaded dataset is empty.")

        # Remove completely empty rows and columns
        df = df.dropna(how="all").dropna(axis=1, how="all")

        # Clean column names
        df.columns = [
            str(column).strip()
            for column in df.columns
        ]

        # Prevent duplicate column names
        if df.columns.duplicated().any():
            raise ValueError(
                "The dataset contains duplicate column names. "
                "Please rename duplicate columns."
            )

        if len(df.columns) == 0:
            raise ValueError("No usable columns were found.")

        if df.empty:
            raise ValueError("No usable records were found.")

        return df

    except Exception as e:
        raise ValueError(f"Dataset loading failed: {e}")


# ============================================================
# 2. AUTOMATIC DATASET PROFILING
# ============================================================

def analyze_uploaded_dataset(df):
    """
    Generate a general-purpose profile for any DataFrame.
    """

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("A valid DataFrame is required.")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    date_columns = df.select_dtypes(
        include=["datetime"]
    ).columns.tolist()

    profile = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),

        "column_names": [
            str(column) for column in df.columns
        ],

        "data_types": {
            str(k): str(v)
            for k, v in df.dtypes.items()
        },

        "missing_values": {
            str(k): int(v)
            for k, v in df.isnull().sum().items()
        },

        "duplicate_rows": int(df.duplicated().sum()),

        "numeric_columns": [
            str(column) for column in numeric_columns
        ],

        "categorical_columns": [
            str(column) for column in categorical_columns
        ],

        "date_columns": [
            str(column) for column in date_columns
        ],

        "numeric_summary": (
            df[numeric_columns].describe().round(2).to_dict()
            if numeric_columns else {}
        )
    }

    return profile


# ============================================================
# 3. GEMINI QUESTION UNDERSTANDING
# ============================================================

def _get_gemini_plan(query, df, llm=None):
    """
    Gemini converts the user's natural-language question
    into a structured JSON analytics plan.

    Gemini does not generate or execute Python code.
    Pandas performs the actual calculations.
    """

    if llm is None:

        from src.llm_engine import initialize_gemini

        llm = initialize_gemini()

    columns_information = []

    for column in df.columns:

        columns_information.append({
            "name": str(column),
            "dtype": str(df[column].dtype),

            "examples": [
                str(value)
                for value in df[column].dropna().head(3).tolist()
            ]
        })

    prompt = f"""
You are the question-understanding engine of DataMind AI.

Understand the user's question about the uploaded dataset.

USER QUESTION:
{query}

DATASET:
Rows: {len(df)}
Columns: {json.dumps(columns_information, default=str)}

Return ONLY one valid JSON object.

Choose exactly one action from:

1. count
2. columns
3. preview
4. summary
5. missing_values
6. duplicates
7. aggregate
8. group_aggregate
9. top_n
10. value_counts
11. correlation
12. filter_count
13. unsupported

JSON STRUCTURE:

{{
    "action": "aggregate",
    "column": "Salary",
    "aggregation": "mean",
    "group_by": null,
    "n": 5,
    "sort": "desc",
    "filters": [],
    "explanation": "Calculate the average salary."
}}

GENERAL RULES:

- Use exact column names from the dataset.
- Never invent column names.
- Use null when a field is not required.
- count means count dataset rows.
- aggregate supports: sum, mean, median, min, max,
  count, nunique, std.
- group_aggregate groups by group_by and calculates
  aggregation on column.
- top_n returns the top N results.
- value_counts counts unique values in a column.
- correlation calculates numeric column correlations.
- filter_count counts rows matching filters.
- summary provides statistical information.
- missing_values identifies missing values.
- duplicates counts duplicate rows.
- preview shows the first records.
- If the question cannot be answered from this dataset,
  use action "unsupported".
- Never return Python code.
- Never invent calculations or results.

TOP_N RULES - VERY IMPORTANT:

There are TWO different types of top_n questions.

TYPE 1: TOP INDIVIDUAL RECORDS

Examples:
- Show the top three salaries.
- Display the five highest sales records.
- Show the lowest ten prices.
- List the top five employees by salary.

For these questions:
- action must be "top_n".
- column must be the column used for ranking.
- group_by MUST be null.
- aggregation should be "max" for highest/descending
  or "min" for lowest/ascending.
- n must be the requested number.
- sort must be "desc" for highest or "asc" for lowest.

TYPE 2: TOP GROUPS

Examples:
- Which department has the highest average salary?
- Show the top three countries by total sales.
- Which category has the highest revenue?

For these questions:
- action must be "top_n".
- column must be the numeric measurement column.
- group_by must be the grouping column.
- aggregation must be the requested aggregation.
- n must be the requested number.
- sort must be "desc" for highest or "asc" for lowest.

Do not use group_by for individual record ranking.

AGGREGATION RULES:

- Average questions: mean.
- Total questions: sum where appropriate.
- Highest single value: max.
- Lowest single value: min.
- Number of unique values: nunique.
- Number of non-empty values: count.

FILTER FORMAT:

[
  {{
    "column": "Age",
    "operator": "gt",
    "value": 30
  }}
]

Allowed filter operators:
eq, ne, gt, gte, lt, lte, contains.

Return only JSON. Do not include markdown or code fences.
"""

    response = llm.invoke(prompt)

    content = response.content

    if isinstance(content, list):
        content = "".join(
            item.get("text", "")
            if isinstance(item, dict)
            else str(item)
            for item in content
        )

    content = str(content).strip()

    # Remove accidental Markdown fences
    content = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content,
        flags=re.IGNORECASE
    )

    # Extract JSON object
    start = content.find("{")
    end = content.rfind("}")

    if start == -1 or end == -1:
        raise ValueError(
            "Gemini did not return a valid analytics plan."
        )

    plan = json.loads(content[start:end + 1])

    return plan


# ============================================================
# 4. VALIDATE THE ANALYTICS PLAN
# ============================================================

ALLOWED_ACTIONS = {
    "count",
    "columns",
    "preview",
    "summary",
    "missing_values",
    "duplicates",
    "aggregate",
    "group_aggregate",
    "top_n",
    "value_counts",
    "correlation",
    "filter_count",
    "unsupported"
}


ALLOWED_AGGREGATIONS = {
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "count",
    "nunique",
    "std"
}


ALLOWED_OPERATORS = {
    "eq",
    "ne",
    "gt",
    "gte",
    "lt",
    "lte",
    "contains"
}


def _validate_plan(plan, df):
    """
    Validate every requested operation, column and filter.
    """

    if not isinstance(plan, dict):
        raise ValueError("Invalid analytics plan.")

    action = plan.get("action")

    if action not in ALLOWED_ACTIONS:
        raise ValueError("Unsupported analytics operation.")

    if action == "unsupported":
        return plan

    column = plan.get("column")
    group_by = plan.get("group_by")

    if column is not None and column not in df.columns:
        raise ValueError(
            f"Column '{column}' does not exist in the uploaded dataset."
        )

    if group_by is not None and group_by not in df.columns:
        raise ValueError(
            f"Grouping column '{group_by}' does not exist."
        )

    aggregation = plan.get("aggregation")

    if aggregation is not None:
        if aggregation not in ALLOWED_AGGREGATIONS:
            raise ValueError("Invalid aggregation operation.")

    if action in {"aggregate", "group_aggregate", "top_n"}:

        if column is None:
            raise ValueError("The requested column is missing.")

        if aggregation not in ALLOWED_AGGREGATIONS:
            raise ValueError("The requested aggregation is invalid.")

    # Group aggregation requires a grouping column
    if action == "group_aggregate":

        if group_by is None:
            raise ValueError("A grouping column is required.")

    # Top N can rank individual records OR groups
    if action == "top_n":

        # If Gemini incorrectly uses the ranked column
        # as its own grouping column, treat it as record ranking.
        if group_by == column:
            plan["group_by"] = None

        # Validate sort direction
        sort = plan.get("sort", "desc")

        if sort not in {"asc", "desc"}:
            plan["sort"] = "desc"

    if action == "value_counts" and column is None:
        raise ValueError("A column is required for value counts.")

    if action == "correlation":

        if not df.select_dtypes(include="number").shape[1]:
            raise ValueError(
                "No numeric columns are available for correlation."
            )

    # Validate filters
    filters = plan.get("filters", [])

    if not isinstance(filters, list):
        raise ValueError("Invalid filters.")

    for condition in filters:

        if not isinstance(condition, dict):
            raise ValueError("Invalid filter condition.")

        if condition.get("column") not in df.columns:
            raise ValueError("Filter column does not exist.")

        if condition.get("operator") not in ALLOWED_OPERATORS:
            raise ValueError("Unsupported filter operator.")

    # Validate N
    try:
        n = int(plan.get("n") or 5)
    except (TypeError, ValueError):
        n = 5

    plan["n"] = max(1, min(n, 50))

    return plan


# ============================================================
# 5. SAFE DATASET FILTERING
# ============================================================

def _apply_filters(df, filters):
    """
    Apply validated filters without executing arbitrary code.
    """

    result = df.copy()

    for condition in filters:

        column = condition["column"]
        operator = condition["operator"]
        value = condition.get("value")

        series = result[column]

        if operator in {"gt", "gte", "lt", "lte"}:

            numeric_series = pd.to_numeric(
                series,
                errors="coerce"
            )

            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"Filter value for {column} must be numeric."
                )

            if operator == "gt":
                mask = numeric_series > numeric_value

            elif operator == "gte":
                mask = numeric_series >= numeric_value

            elif operator == "lt":
                mask = numeric_series < numeric_value

            else:
                mask = numeric_series <= numeric_value

        elif operator == "eq":

            mask = series.astype(str) == str(value)

        elif operator == "ne":

            mask = series.astype(str) != str(value)

        elif operator == "contains":

            mask = series.astype(str).str.contains(
                str(value),
                case=False,
                na=False,
                regex=False
            )

        else:

            raise ValueError("Unsupported filter operation.")

        result = result.loc[mask]

    return result


# ============================================================
# 6. EXECUTE THE VALIDATED ANALYTICS PLAN
# ============================================================

def _execute_plan(plan, df):
    """
    Execute the validated analytics plan using Pandas only.
    """

    action = plan["action"]

    filters = plan.get("filters", [])

    working_df = _apply_filters(df, filters)

    # --------------------------------------------------------
    # UNSUPPORTED QUESTION
    # --------------------------------------------------------

    if action == "unsupported":

        return (
            "I could not identify a reliable analysis for this question "
            "using the uploaded dataset. Please clarify the question."
        )

    # --------------------------------------------------------
    # COUNT RECORDS
    # --------------------------------------------------------

    if action == "count":

        return f"Total records: {len(working_df):,}"

    # --------------------------------------------------------
    # SHOW COLUMNS
    # --------------------------------------------------------

    if action == "columns":

        return (
            "Columns in the dataset:\n\n"
            + "\n".join(
                f"- {column} ({working_df[column].dtype})"
                for column in working_df.columns
            )
        )

    # --------------------------------------------------------
    # PREVIEW DATASET
    # --------------------------------------------------------

    if action == "preview":

        return (
            "Dataset preview:\n\n"
            + working_df.head(plan["n"]).to_string(index=False)
        )

    # --------------------------------------------------------
    # STATISTICAL SUMMARY
    # --------------------------------------------------------

    if action == "summary":

        numeric = working_df.select_dtypes(include="number")

        if numeric.empty:
            return (
                "No numeric columns are available "
                "for statistical summary."
            )

        return (
            "Statistical summary:\n\n"
            + numeric.describe().round(2).to_string()
        )

    # --------------------------------------------------------
    # MISSING VALUES
    # --------------------------------------------------------

    if action == "missing_values":

        missing = working_df.isnull().sum()

        missing = missing[missing > 0]

        if missing.empty:
            return "There are no missing values in the dataset."

        return (
            "Missing values by column:\n\n"
            + missing.to_string()
            + f"\n\nTotal missing cells: {int(missing.sum()):,}"
        )

    # --------------------------------------------------------
    # DUPLICATE ROWS
    # --------------------------------------------------------

    if action == "duplicates":

        duplicates = int(working_df.duplicated().sum())

        return f"Number of duplicate rows: {duplicates:,}"

    # --------------------------------------------------------
    # SINGLE COLUMN AGGREGATION
    # --------------------------------------------------------

    if action == "aggregate":

        column = plan["column"]
        aggregation = plan["aggregation"]

        series = working_df[column]

        if aggregation in {"sum", "mean", "median", "std"}:

            series = pd.to_numeric(
                series,
                errors="coerce"
            )

        if aggregation == "sum":
            result = series.sum()

        elif aggregation == "mean":
            result = series.mean()

        elif aggregation == "median":
            result = series.median()

        elif aggregation == "min":
            result = series.min()

        elif aggregation == "max":
            result = series.max()

        elif aggregation == "count":
            result = series.count()

        elif aggregation == "nunique":
            result = series.nunique()

        elif aggregation == "std":
            result = series.std()

        else:
            raise ValueError("Unsupported aggregation.")

        if pd.isna(result):
            return f"No valid values found in column '{column}'."

        if isinstance(result, (int, float, np.number)):

            return (
                f"{aggregation.title()} of '{column}': "
                f"{result:,.2f}"
            )

        return f"{aggregation.title()} of '{column}': {result}"

    # --------------------------------------------------------
    # TOP N INDIVIDUAL RECORDS
    # OR TOP N GROUPS
    # --------------------------------------------------------

    if action == "top_n":

        column = plan["column"]
        group_by = plan.get("group_by")
        aggregation = plan["aggregation"]

        ascending = plan.get("sort", "desc") == "asc"

        n = plan["n"]

        # CASE 1: TOP N INDIVIDUAL RECORDS
        if group_by is None:

            result = working_df.copy()

            # Convert numeric-looking values to numbers
            if aggregation in {"sum", "mean", "median", "std", "max", "min"}:

                numeric_values = pd.to_numeric(
                    result[column],
                    errors="coerce"
                )

                if numeric_values.notna().any():
                    result[column] = numeric_values

            result = result.sort_values(
                by=column,
                ascending=ascending,
                na_position="last"
            ).head(n)

            return (
                f"Top {n} records by '{column}':\n\n"
                + result.to_string(index=False)
            )

        # CASE 2: TOP N GROUPS
        else:

            result = working_df.copy()

            if aggregation in {"sum", "mean", "median", "std"}:

                result[column] = pd.to_numeric(
                    result[column],
                    errors="coerce"
                )

            grouped = (
                result
                .groupby(group_by, dropna=False)[column]
                .agg(aggregation)
                .reset_index()
            )

            grouped.columns = [group_by, "result"]

            grouped = grouped.sort_values(
                "result",
                ascending=ascending,
                na_position="last"
            ).head(n)

            return (
                f"Top {n} groups by {aggregation} of "
                f"'{column}':\n\n"
                + grouped.to_string(index=False)
            )

    # --------------------------------------------------------
    # GROUP AGGREGATION
    # --------------------------------------------------------

    if action == "group_aggregate":

        column = plan["column"]
        group_by = plan["group_by"]
        aggregation = plan["aggregation"]

        result = working_df.copy()

        if aggregation in {"sum", "mean", "median", "std"}:

            result[column] = pd.to_numeric(
                result[column],
                errors="coerce"
            )

        grouped = (
            result
            .groupby(group_by, dropna=False)[column]
            .agg(aggregation)
            .reset_index()
        )

        grouped.columns = [group_by, "result"]

        return (
            f"{aggregation.title()} of '{column}' grouped by "
            f"'{group_by}':\n\n"
            + grouped.to_string(index=False)
        )

    # --------------------------------------------------------
    # VALUE COUNTS
    # --------------------------------------------------------

    if action == "value_counts":

        column = plan["column"]

        counts = (
            working_df[column]
            .value_counts(dropna=False)
            .head(plan["n"])
        )

        return (
            f"Value counts for '{column}':\n\n"
            + counts.to_string()
        )

    # --------------------------------------------------------
    # CORRELATION
    # --------------------------------------------------------

    if action == "correlation":

        numeric = working_df.select_dtypes(include="number")

        if numeric.shape[1] < 2:
            return (
                "At least two numeric columns are required "
                "to calculate correlation."
            )

        return (
            "Correlation matrix:\n\n"
            + numeric.corr().round(3).to_string()
        )

    # --------------------------------------------------------
    # FILTER COUNT
    # --------------------------------------------------------

    if action == "filter_count":

        return (
            f"Records matching the requested conditions: "
            f"{len(working_df):,}"
        )

    return "This analysis is not supported yet."


# ============================================================
# 7. MAIN UNIVERSAL DATASET QUESTION ANSWERING FUNCTION
# ============================================================

def answer_uploaded_dataset_query(
    query,
    df,
    dataset_name="Uploaded Dataset",
    llm=None
):
    """
    Answer natural-language questions using any uploaded dataset.

    Gemini understands the question.
    Pandas calculates the actual answer.
    """

    print("\n===== DATAMIND AI - UNIVERSAL DATASET ENGINE =====")

    if df is None or not isinstance(df, pd.DataFrame):

        return "Please upload a valid dataset first."

    if df.empty:

        return "The uploaded dataset is empty."

    if not query or not query.strip():

        return "Please enter a question."

    print("Dataset:", dataset_name)
    print("Dataset shape:", df.shape)
    print("User question:", query)

    try:

        plan = _get_gemini_plan(
            query=query,
            df=df,
            llm=llm
        )

        print("Gemini Analytics Plan:", plan)

        plan = _validate_plan(plan, df)

        print("Validated Analytics Plan:", plan)

        answer = _execute_plan(plan, df)

        print("Generated Answer:", answer)

        return (
            f"**Dataset:** {dataset_name}\n\n"
            f"{answer}"
        )

    except Exception as e:

        print("Dataset analytics error:", str(e))

        return (
            "I couldn't reliably complete this dataset analysis. "
            "Please check the question and dataset columns, or try "
            "rephrasing your question.\n\n"
            f"Technical detail: {str(e)}"
        )


# ============================================================
# 8. BACKWARD-COMPATIBLE DATASET FUNCTION
# ============================================================

def answer_dataset_query(
    query,
    df=None,
    dataset_name="Uploaded Dataset"
):
    """
    Compatibility wrapper.

    New application code should pass the currently uploaded
    DataFrame explicitly.
    """

    if df is None:

        return (
            "No dataset was provided. Please upload a CSV or Excel "
            "file before asking dataset questions."
        )

    return answer_uploaded_dataset_query(
        query=query,
        df=df,
        dataset_name=dataset_name
    )
