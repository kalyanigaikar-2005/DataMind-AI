
import pandas as pd
import numpy as np


from src.data_profiler import detect_identifier_columns


def handle_missing_values(df):

    cleaned_df = df.copy()

    print("\n===== MISSING VALUE HANDLING =====")

    # Identify potential identifier columns
    identifier_report = detect_identifier_columns(cleaned_df)

    if identifier_report.empty:
        identifier_columns = []
    else:
        identifier_columns = identifier_report["Column"].tolist()

    missing_columns = cleaned_df.columns[
        cleaned_df.isnull().any()
    ]

    if len(missing_columns) == 0:
        print("No missing values found.")
        return cleaned_df

    for column in missing_columns:

        missing_count = cleaned_df[column].isnull().sum()

        # 1. Skip identifier columns
        if column in identifier_columns:

            print(
                f"{column}: Preserved {missing_count} missing values "
                "because it is an identifier."
            )

        # 2. Preserve missing dates
        elif pd.api.types.is_datetime64_any_dtype(cleaned_df[column]):

            print(
                f"{column}: Preserved {missing_count} missing dates."
            )

        # 3. Fill numerical columns using median
        elif pd.api.types.is_numeric_dtype(cleaned_df[column]):

            median_value = cleaned_df[column].median()

            cleaned_df[column] = cleaned_df[column].fillna(
                median_value
            )

            print(
                f"{column}: Filled {missing_count} missing values "
                f"using median ({median_value})."
            )

        # 4. Fill categorical columns with Unknown
        else:

            cleaned_df[column] = cleaned_df[column].fillna("Unknown")

            print(
                f"{column}: Filled {missing_count} missing values "
                "with Unknown."
            )

    return cleaned_df



def handle_duplicates(df):

    # Create a copy of the original dataset
    cleaned_df = df.copy()

    print("\n===== DUPLICATE HANDLING =====")

    # Count duplicate records
    duplicate_count = cleaned_df.duplicated().sum()

    print("Duplicate records found:", duplicate_count)

    if duplicate_count == 0:

        print("No duplicate records found.")

        return cleaned_df

    # Remove duplicate records
    cleaned_df = cleaned_df.drop_duplicates()

    removed_count = duplicate_count

    print("Duplicate records removed:", removed_count)

    print("Original shape:", df.shape)

    print("Cleaned shape:", cleaned_df.shape)

    return cleaned_df



def detect_invalid_values(df):

    print("\n===== INVALID VALUE DETECTION =====")

    invalid_reports = []

    # Check numerical columns
    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns

    for column in numerical_columns:

        # Detect negative values
        negative_count = (df[column] < 0).sum()

        if negative_count > 0:

            invalid_reports.append({
                "Column": column,
                "Issue": "Negative Values",
                "Count": negative_count
            })

        # Detect zero values
        zero_count = (df[column] == 0).sum()

        if zero_count > 0:

            invalid_reports.append({
                "Column": column,
                "Issue": "Zero Values",
                "Count": zero_count
            })

    invalid_report = pd.DataFrame(invalid_reports)

    if invalid_report.empty:

        print("No negative or zero values detected.")

    else:

        print(invalid_report)

    return invalid_report



def inspect_negative_values(df):

    print("\n===== NEGATIVE VALUE INSPECTION =====")

    negative_records = {}

    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns

    for column in numerical_columns:

        negative_df = df[df[column] < 0]

        if not negative_df.empty:

            negative_records[column] = negative_df.copy()

            print(f"\nColumn: {column}")
            print("Negative records:", len(negative_df))

            print("\nSample records:")

            print(negative_df.head(5))

    return negative_records

def handle_negative_values(df):

    cleaned_df = df.copy()

    print("\n===== NEGATIVE VALUE HANDLING =====")

    # Check Quantity if available
    if "Quantity" in cleaned_df.columns:

        negative_quantity = (cleaned_df["Quantity"] < 0).sum()

        print("Negative Quantity records preserved:", negative_quantity)

    # Check UnitPrice if available
    if "UnitPrice" in cleaned_df.columns:

        cleaned_df["Negative_Price_Review"] = (
            cleaned_df["UnitPrice"] < 0
        )

        print(
            "Negative UnitPrice records flagged:",
            cleaned_df["Negative_Price_Review"].sum()
        )

    return cleaned_df


def inspect_zero_values(df):

    print("\n===== ZERO VALUE INSPECTION =====")

    zero_records = {}

    # Select numerical columns
    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns

    for column in numerical_columns:

        # Find records containing zero
        zero_df = df[df[column] == 0]

        if not zero_df.empty:

            zero_records[column] = zero_df.copy()

            print(f"\nColumn: {column}")
            print("Zero records:", len(zero_df))

            print("\nSample records:")

            print(zero_df.head(5))

    return zero_records


def handle_zero_values(df):

    cleaned_df = df.copy()

    print("\n===== ZERO VALUE HANDLING =====")

    # Check UnitPrice if available
    if "UnitPrice" in cleaned_df.columns:

        cleaned_df["Zero_Price_Review"] = (
            cleaned_df["UnitPrice"] == 0
        )

        print(
            "Zero UnitPrice records flagged:",
            cleaned_df["Zero_Price_Review"].sum()
        )

    return cleaned_df

def convert_data_types(df):

    converted_df = df.copy()

    print("\n===== DATA TYPE CONVERSION =====")

    for column in converted_df.columns:

        column_name = column.lower()

        # Convert only columns with date-related names
        if (
            "date" in column_name
            or column_name.endswith("timestamp")
        ):

            converted_df[column] = pd.to_datetime(
                converted_df[column],
                errors="coerce"
            )

            print("\nColumn:", column)
            print("Converted to:", converted_df[column].dtype)

            invalid_dates = converted_df[column].isnull().sum()

            print("Missing or invalid dates:", invalid_dates)

    print("\n===== FINAL DATA TYPES =====")
    print(converted_df.dtypes)

    return converted_df


def detect_outliers(df):

    print("\n===== OUTLIER DETECTION =====")

    outlier_reports = []

    # Identify columns that may contain IDs
    identifier_report = detect_identifier_columns(df)

    if identifier_report.empty:
        identifier_columns = []
    else:
        identifier_columns = identifier_report["Column"].tolist()

    # Select numerical columns excluding identifiers
    numerical_columns = [
        column
        for column in df.select_dtypes(include=np.number).columns
        if column not in identifier_columns
    ]

    for column in numerical_columns:

        # Calculate quartiles
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        # Calculate IQR
        IQR = Q3 - Q1

        # Calculate lower and upper limits
        lower_limit = Q1 - (1.5 * IQR)
        upper_limit = Q3 + (1.5 * IQR)

        # Identify outliers
        outliers = df[
            (df[column] < lower_limit) |
            (df[column] > upper_limit)
        ]

        outlier_count = len(outliers)

        if outlier_count > 0:

            outlier_reports.append({
                "Column": column,
                "Lower Limit": lower_limit,
                "Upper Limit": upper_limit,
                "Outlier Count": outlier_count
            })

    outlier_report = pd.DataFrame(outlier_reports)

    print(outlier_report)

    return outlier_report

def inspect_outliers(df):

    print("\n===== OUTLIER RECORD INSPECTION =====")

    # Identify columns that may contain IDs
    identifier_report = detect_identifier_columns(df)

    if identifier_report.empty:
        identifier_columns = []
    else:
        identifier_columns = identifier_report["Column"].tolist()

    # Select numerical columns excluding identifiers
    numerical_columns = [
        column
        for column in df.select_dtypes(include=np.number).columns
        if column not in identifier_columns
    ]

    for column in numerical_columns:

        # Calculate quartiles
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)

        # Calculate IQR
        IQR = Q3 - Q1

        # Calculate limits
        lower_limit = Q1 - (1.5 * IQR)
        upper_limit = Q3 + (1.5 * IQR)

        # Identify outliers
        outliers = df[
            (df[column] < lower_limit) |
            (df[column] > upper_limit)
        ]

        if not outliers.empty:

            print(f"\nColumn: {column}")
            print("Total outliers:", len(outliers))
            print("\nSample outlier records:")

            print(outliers.head(5))

    return

def preprocess_dataset(df):

    print("\n======================================")
    print("      DATAMIND AI - PREPROCESSING")
    print("======================================")

    # Step 1: Handle missing values
    cleaned_df = handle_missing_values(df)

    # Step 2: Remove duplicate records
    cleaned_df = handle_duplicates(cleaned_df)

    # Step 3: Convert data types
    cleaned_df = convert_data_types(cleaned_df)

    # Step 4: Handle negative values
    cleaned_df = handle_negative_values(cleaned_df)

    # Step 5: Handle zero values
    cleaned_df = handle_zero_values(cleaned_df)

    print("\n===== PREPROCESSING COMPLETED =====")

    print("Original Dataset Shape:", df.shape)
    print("Cleaned Dataset Shape:", cleaned_df.shape)

    return cleaned_df
