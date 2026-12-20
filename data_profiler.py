
import pandas as pd
import numpy as np


def get_dataset_overview(df):

    print("===== DATAMIND AI DATASET OVERVIEW =====")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nTotal Rows:", df.shape[0])

    print("Total Columns:", df.shape[1])

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nDataset Information:")
    df.info()


## missing record detection fucntion
def get_missing_value_report(df):

    print("\n===== MISSING VALUE ANALYSIS =====")

    # Count missing values in each column
    missing_count = df.isnull().sum()

    # Calculate missing percentage
    missing_percentage = (
        missing_count / len(df)
    ) * 100

    # Create a report
    missing_report = pd.DataFrame({
        "Missing Values": missing_count,
        "Missing Percentage": missing_percentage
    })

    # Sort columns by missing percentage
    missing_report = missing_report.sort_values(
        by="Missing Percentage",
        ascending=False
    )

    return missing_report

## duplicate record detection function

def get_duplicate_report(df):

    print("\n===== DUPLICATE RECORD ANALYSIS =====")

    # Count duplicate records
    duplicate_count = df.duplicated().sum()

    # Calculate duplicate percentage
    duplicate_percentage = (
        duplicate_count / len(df)
    ) * 100

    # Create duplicate report
    duplicate_report = {
        "Total Records": len(df),
        "Duplicate Records": duplicate_count,
        "Duplicate Percentage": round(duplicate_percentage, 2)
    }

    return duplicate_report



def get_numerical_analysis(df):

    print("\n===== NUMERICAL DATA ANALYSIS =====")

    # Select numerical columns
    numerical_df = df.select_dtypes(include=np.number)

    # Check whether numerical columns exist
    if numerical_df.empty:
        print("No numerical columns found.")
        return pd.DataFrame()

    # Generate statistical summary
    numerical_report = numerical_df.describe().T

    # Count negative values in each numerical column
    numerical_report["Negative Values"] = (
        numerical_df < 0
    ).sum()

    # Count zero values in each numerical column
    numerical_report["Zero Values"] = (
        numerical_df == 0
    ).sum()

    return numerical_report



def get_categorical_analysis(df):

    print("\n===== CATEGORICAL DATA ANALYSIS =====")

    # Select text and categorical columns
    categorical_df = df.select_dtypes(
        include=["object", "category", "string"]
    )

    if categorical_df.empty:
        print("No categorical columns found.")
        return pd.DataFrame()

    report = []

    # Analyze each categorical column
    for column in categorical_df.columns:

        unique_count = categorical_df[column].nunique()

        value_counts = categorical_df[column].value_counts(
            dropna=True
        )

        most_frequent = (
            value_counts.index[0]
            if not value_counts.empty
            else None
        )

        frequency = (
            value_counts.iloc[0]
            if not value_counts.empty
            else 0
        )

        report.append({
            "Column": column,
            "Unique Values": unique_count,
            "Most Frequent Value": most_frequent,
            "Frequency": frequency
        })

    categorical_report = pd.DataFrame(report)

    return categorical_report


def get_data_type_report(df):
    
    print("\n===== DATA TYPE ANALYSIS =====")

    # Get potential identifier columns
    # Get potential identifier columns
    identifier_report = detect_identifier_columns(df)

    if not identifier_report.empty:
        identifier_columns = identifier_report["Column"].tolist()
    else:
        identifier_columns = []

    data_types = []

    for column in df.columns:

        if column in identifier_columns:
            detected_type = "Potential Identifier"

        elif pd.api.types.is_datetime64_any_dtype(df[column]):
            detected_type = "Date/Time"

        elif pd.api.types.is_bool_dtype(df[column]):
            detected_type = "Boolean"

        elif pd.api.types.is_numeric_dtype(df[column]):
            detected_type = "Numerical"

        else:
            detected_type = "Categorical"

        data_types.append({
            "Column": column,
            "Pandas Data Type": str(df[column].dtype),
            "Detected Type": detected_type
        })

    return pd.DataFrame(data_types)



def generate_data_quality_report(df):

    print("\n")
    print("=" * 55)
    print("       DATAMIND AI - DATA QUALITY PROFILER")
    print("=" * 55)

    # 1. Dataset Overview
    get_dataset_overview(df)

    # 2. Missing Value Analysis
    missing_report = get_missing_value_report(df)

    # 3. Duplicate Analysis
    duplicate_report = get_duplicate_report(df)

    # 4. Numerical Analysis
    numerical_report = get_numerical_analysis(df)

    # 5. Categorical Analysis
    categorical_report = get_categorical_analysis(df)

    # 6. Generate Data Quality Alerts
    alert_report = generate_data_quality_alerts(df)

    # 7. Detect Identifier Columns
    identifier_report = detect_identifier_columns(df)

    # 8. Data Type Analysis
    data_type_report = get_data_type_report(df)


    # Collect all reports
    final_report = {
    "missing_values": missing_report,
    "duplicates": duplicate_report,
    "numerical_analysis": numerical_report,
    "categorical_analysis": categorical_report,
    "data_quality_alerts": alert_report,
    "identifier_columns": identifier_report,
    "data_types": data_type_report
    }

    return final_report


def generate_data_quality_alerts(df):

    print("\n===== DATAMIND AI DATA QUALITY ALERTS =====")

    alerts = []

    # 1. Missing value alerts
    for column in df.columns:

        missing_count = df[column].isnull().sum()

        if missing_count > 0:

            alerts.append({
                "Column": column,
                "Alert": "Missing Values",
                "Details": f"{missing_count} missing values"
            })

    # 2. Duplicate record alert
    duplicate_count = df.duplicated().sum()

    if duplicate_count > 0:

        alerts.append({
            "Column": "Entire Dataset",
            "Alert": "Duplicate Records",
            "Details": f"{duplicate_count} duplicate records"
        })

    # 3. Negative value alerts
    numerical_df = df.select_dtypes(include=np.number)

    for column in numerical_df.columns:

        negative_count = (numerical_df[column] < 0).sum()

        if negative_count > 0:

            alerts.append({
                "Column": column,
                "Alert": "Negative Values",
                "Details": f"{negative_count} negative values"
            })

    
    # 4. Zero Value Alerts
    for column in numerical_df.columns:

        zero_count = (numerical_df[column] == 0).sum()

        if zero_count > 0:

            alerts.append({
                "Column": column,
                "Alert": "Zero Values",
                "Details": f"{zero_count} zero values"
            })


    # 4. Constant column alerts
    for column in df.columns:

        unique_count = df[column].nunique(dropna=False)

        if unique_count == 1:

            alerts.append({
                "Column": column,
                "Alert": "Constant Column",
                "Details": "Only one unique value found"
            })

    # Convert alerts into DataFrame
    alert_report = pd.DataFrame(alerts)

    if alert_report.empty:
        print("No data quality alerts found.")

    else:
        print(alert_report.to_string(index=False))

    return alert_report



def detect_identifier_columns(df):

    identifier_columns = []

    for column in df.columns:

        column_name = column.lower()

        # Skip date and datetime columns
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            continue

        if (
            "id" in column_name
            or "number" in column_name
            or "invoice" in column_name
        ):

            identifier_columns.append({
                "Column": column,
                "Alert": "Potential Identifier",
                "Details": "This column may represent an ID rather than a measurement."
            })

    return pd.DataFrame(identifier_columns)

