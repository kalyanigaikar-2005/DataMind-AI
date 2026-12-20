
import pandas as pd
import numpy as np
from src.data_profiler import detect_identifier_columns

# ==========================================
# DATAMIND AI - AUTOMATED EDA
# ==========================================

def get_statistical_summary(df):

    print("\n===== STATISTICAL SUMMARY =====")

    # Select numerical columns
    numerical_df = df.select_dtypes(include=np.number)

    if numerical_df.empty:

        print("No numerical columns found.")

        return pd.DataFrame()

    # Calculate statistical summary
    summary = numerical_df.describe().T

    # Add additional statistics
    summary["Missing Values"] = numerical_df.isnull().sum()

    summary["Unique Values"] = numerical_df.nunique()

    print(summary)

    return summary



def analyze_numerical_columns(df):

    print("\n===== NUMERICAL COLUMN ANALYSIS =====")

    # Step 1: Identify ID columns
    identifier_report = detect_identifier_columns(df)

    if identifier_report.empty:
        identifier_columns = []
    else:
        identifier_columns = identifier_report["Column"].tolist()

    # Step 2: Select numerical columns and exclude IDs
    numerical_df = df.select_dtypes(include=np.number).drop(
        columns=identifier_columns,
        errors="ignore"
    )

    # Step 3: Remove constant columns
    numerical_df = numerical_df.loc[
        :, numerical_df.nunique(dropna=True) > 1
    ]

    if numerical_df.empty:
        print("No suitable numerical columns available.")
        return pd.DataFrame()

    analysis_results = []

    for column in numerical_df.columns:

        data = numerical_df[column].dropna()

        # Calculate quartiles
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)

        IQR = Q3 - Q1

        # Calculate outlier limits
        lower_limit = Q1 - (1.5 * IQR)
        upper_limit = Q3 + (1.5 * IQR)

        # Count outliers
        outlier_count = (
            (data < lower_limit) |
            (data > upper_limit)
        ).sum()

        # Store analysis
        analysis_results.append({

            "Column": column,
            "Mean": data.mean(),
            "Median": data.median(),
            "Minimum": data.min(),
            "Maximum": data.max(),
            "Standard Deviation": data.std(),
            "Skewness": data.skew(),
            "Negative Values": (data < 0).sum(),
            "Zero Values": (data == 0).sum(),
            "Outlier Count": outlier_count

        })

    result_df = pd.DataFrame(analysis_results)

    print(result_df.to_string(index=False))

    return result_df


def analyze_categorical_columns(df):

    print("\n===== CATEGORICAL COLUMN ANALYSIS =====")

    # Select categorical columns
    categorical_df = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    if categorical_df.empty:
        print("No categorical columns available.")
        return pd.DataFrame()

    analysis_results = []

    for column in categorical_df.columns:

        data = categorical_df[column].dropna()

        if data.empty:
            continue

        # Count category frequencies
        value_counts = data.value_counts()

        most_common_category = value_counts.index[0]
        most_common_count = value_counts.iloc[0]

        # Calculate percentage
        most_common_percentage = (
            most_common_count / len(data)
        ) * 100

        analysis_results.append({

            "Column": column,

            "Unique Categories": data.nunique(),

            "Most Common Category": most_common_category,

            "Most Common Count": most_common_count,

            "Most Common Percentage": round(
                most_common_percentage, 2
            ),

            "Missing Values": df[column].isnull().sum()

        })

    result_df = pd.DataFrame(analysis_results)

    print(result_df.to_string(index=False))

    return result_df


def analyze_correlations(df):

    print("\n===== CORRELATION ANALYSIS =====")

    # Identify identifier columns
    identifier_report = detect_identifier_columns(df)

    if identifier_report.empty:
        identifier_columns = []
    else:
        identifier_columns = identifier_report["Column"].tolist()

    # Select numerical columns and exclude identifiers
    numerical_df = df.select_dtypes(include=np.number).drop(
        columns=identifier_columns,
        errors="ignore"
    )

    # Remove constant columns
    numerical_df = numerical_df.loc[
        :, numerical_df.nunique(dropna=True) > 1
    ]

    if numerical_df.shape[1] < 2:
        print("Not enough numerical columns for correlation analysis.")
        return pd.DataFrame()

    # Calculate correlation matrix
    correlation_matrix = numerical_df.corr(method="pearson")

    print("\nCorrelation Matrix:")
    print(correlation_matrix.round(2))

    # Extract unique column pairs
    correlation_results = []

    for i in range(len(correlation_matrix.columns)):

        for j in range(i + 1, len(correlation_matrix.columns)):

            column1 = correlation_matrix.columns[i]
            column2 = correlation_matrix.columns[j]

            correlation_value = correlation_matrix.loc[
                column1, column2
            ]

            correlation_results.append({

                "Column 1": column1,

                "Column 2": column2,

                "Correlation": round(correlation_value, 3)

            })

    result_df = pd.DataFrame(correlation_results)

    # Sort by strongest absolute correlation
    result_df["Absolute Correlation"] = (
        result_df["Correlation"].abs()
    )

    result_df = result_df.sort_values(
        by="Absolute Correlation",
        ascending=False
    )

    result_df = result_df.drop(
        columns=["Absolute Correlation"]
    )

    print("\nStrongest Correlations:")
    print(result_df.head(10).to_string(index=False))

    return correlation_matrix, result_df


def analyze_distributions(df):

    print("\n===== DISTRIBUTION AND PATTERN ANALYSIS =====")

    # Identify identifier columns
    identifier_report = detect_identifier_columns(df)

    if identifier_report.empty:
        identifier_columns = []
    else:
        identifier_columns = identifier_report["Column"].tolist()

    # Select numerical columns excluding identifiers
    numerical_df = df.select_dtypes(include=np.number).drop(
        columns=identifier_columns,
        errors="ignore"
    )

    # Remove constant columns
    numerical_df = numerical_df.loc[
        :, numerical_df.nunique(dropna=True) > 1
    ]

    numerical_results = []

    # Numerical distribution analysis
    for column in numerical_df.columns:

        data = numerical_df[column].dropna()

        skewness = data.skew()

        if skewness > 1:
            distribution = "Highly Right Skewed"
        elif skewness > 0.5:
            distribution = "Moderately Right Skewed"
        elif skewness < -1:
            distribution = "Highly Left Skewed"
        elif skewness < -0.5:
            distribution = "Moderately Left Skewed"
        else:
            distribution = "Approximately Symmetrical"

        numerical_results.append({

            "Column": column,
            "Skewness": round(skewness, 3),
            "Distribution": distribution,
            "Unique Values": data.nunique()

        })

    numerical_result_df = pd.DataFrame(numerical_results)

    print("\nNumerical Distribution:")
    if numerical_result_df.empty:
        print("No suitable numerical columns available.")
    else:
        print(numerical_result_df.to_string(index=False))

    # Categorical pattern analysis
    categorical_df = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    categorical_df = categorical_df.drop(
        columns=identifier_columns,
        errors="ignore"
    )

    categorical_results = []

    for column in categorical_df.columns:

        data = categorical_df[column].dropna()

        if data.empty:
            continue

        value_counts = data.value_counts()

        most_common_category = value_counts.index[0]

        most_common_percentage = (
            value_counts.iloc[0] / len(data)
        ) * 100

        # Identify highly dominant categories
        if most_common_percentage >= 80:
            pattern = "Highly Dominant Category"
        elif most_common_percentage >= 60:
            pattern = "Moderately Dominant Category"
        else:
            pattern = "No Highly Dominant Category"

        categorical_results.append({

            "Column": column,
            "Unique Categories": data.nunique(),
            "Most Common Category": most_common_category,
            "Most Common Percentage": round(
                most_common_percentage, 2
            ),
            "Pattern": pattern

        })

    categorical_result_df = pd.DataFrame(categorical_results)

    print("\nCategorical Patterns:")
    if categorical_result_df.empty:
        print("No categorical columns available.")
    else:
        print(categorical_result_df.to_string(index=False))

    return numerical_result_df, categorical_result_df


def generate_automated_insights(df):

    print("\n===== AUTOMATED INSIGHT GENERATION =====")

    insights = []

    # -----------------------------------
    # 1. Numerical Distribution Insights
    # -----------------------------------

    identifier_report = detect_identifier_columns(df)

    if identifier_report.empty:
        identifier_columns = []
    else:
        identifier_columns = identifier_report["Column"].tolist()

    numerical_df = df.select_dtypes(include=np.number).drop(
        columns=identifier_columns,
        errors="ignore"
    )

    numerical_df = numerical_df.loc[
        :, numerical_df.nunique(dropna=True) > 1
    ]

    for column in numerical_df.columns:

        skewness = numerical_df[column].dropna().skew()

        if pd.isna(skewness):
            continue

        if skewness > 1:
            insights.append(
                f"{column} has a highly right-skewed distribution."
            )

        elif skewness < -1:
            insights.append(
                f"{column} has a highly left-skewed distribution."
            )

    # -----------------------------------
    # 2. Categorical Insights
    # -----------------------------------

    categorical_df = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    categorical_df = categorical_df.drop(
        columns=identifier_columns,
        errors="ignore"
    )

    for column in categorical_df.columns:

        data = categorical_df[column].dropna()

        if data.empty:
            continue

        value_counts = data.value_counts()

        most_common_category = value_counts.index[0]

        percentage = (
            value_counts.iloc[0] / len(data)
        ) * 100

        if percentage >= 80:

            insights.append(
                f"{column}: {most_common_category} is highly dominant, "
                f"representing {percentage:.2f}% of records."
            )

    # -----------------------------------
    # 3. Correlation Insights
    # -----------------------------------

    if numerical_df.shape[1] >= 2:

        correlation_matrix = numerical_df.corr()

        for i in range(len(correlation_matrix.columns)):

            for j in range(i + 1, len(correlation_matrix.columns)):

                column1 = correlation_matrix.columns[i]
                column2 = correlation_matrix.columns[j]

                correlation = correlation_matrix.loc[
                    column1, column2
                ]

                if pd.isna(correlation):
                    continue

                if abs(correlation) >= 0.7:

                    relationship = (
                        "positive" if correlation > 0 else "negative"
                    )

                    insights.append(
                        f"{column1} and {column2} have a strong "
                        f"{relationship} correlation "
                        f"({correlation:.3f})."
                    )

    # -----------------------------------
    # 4. Missing Value Insights
    # -----------------------------------

    missing_values = df.isnull().sum()

    for column, missing_count in missing_values.items():

        if missing_count > 0:

            percentage = (
                missing_count / len(df)
            ) * 100

            insights.append(
                f"{column} contains {missing_count} missing values "
                f"({percentage:.2f}%)."
            )

    # -----------------------------------
    # 5. Display Final Insights
    # -----------------------------------

    if not insights:

        print("No significant patterns detected.")

    else:

        for index, insight in enumerate(insights, start=1):

            print(f"{index}. {insight}")

    return insights

def run_complete_eda(df):

    print("\n" + "=" * 60)
    print("       DATAMIND AI - COMPLETE EDA PIPELINE")
    print("=" * 60)

    # Step 1: Statistical Summary
    statistical_summary = get_statistical_summary(df)

    # Step 2: Numerical Analysis
    numerical_analysis = analyze_numerical_columns(df)

    # Step 3: Categorical Analysis
    categorical_analysis = analyze_categorical_columns(df)

    # Step 4: Correlation Analysis
    correlation_matrix, correlation_results = analyze_correlations(df)

    # Step 5: Distribution Analysis
    numerical_distribution, categorical_patterns = analyze_distributions(df)

    # Step 6: Automated Insights
    automated_insights = generate_automated_insights(df)

    print("\n" + "=" * 60)
    print("       COMPLETE EDA PIPELINE FINISHED")
    print("=" * 60)

    # Return all analysis results
    return {
        "statistical_summary": statistical_summary,
        "numerical_analysis": numerical_analysis,
        "categorical_analysis": categorical_analysis,
        "correlation_matrix": correlation_matrix,
        "correlation_results": correlation_results,
        "numerical_distribution": numerical_distribution,
        "categorical_patterns": categorical_patterns,
        "automated_insights": automated_insights
    }


