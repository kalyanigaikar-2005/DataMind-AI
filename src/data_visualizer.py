
import pandas as pd
import numpy as np
import plotly.express as px

from src.data_profiler import detect_identifier_columns


def generate_numerical_histograms(df, dataset_name):

    print("\n===== NUMERICAL HISTOGRAM GENERATION =====")

    # Step 1: Detect identifier columns
    identifier_report = detect_identifier_columns(df)

    if identifier_report.empty:
        identifier_columns = []
    else:
        identifier_columns = identifier_report["Column"].tolist()

    # Step 2: Select numerical columns
    numerical_df = df.select_dtypes(include=np.number).drop(
        columns=identifier_columns,
        errors="ignore"
    )

    # Step 3: Remove constant columns
    numerical_df = numerical_df.loc[
        :, numerical_df.nunique(dropna=True) > 1
    ]

    if numerical_df.empty:
        print("No suitable numerical columns found.")
        return []

    generated_charts = []

    # Step 4: Generate histogram for each column
    for column in numerical_df.columns:

        fig = px.histogram(
            df,
            x=column,
            title=f"{dataset_name} - Distribution of {column}",
            labels={column: column},
            template="plotly_white"
        )

        fig.update_layout(
            xaxis_title=column,
            yaxis_title="Frequency",
            bargap=0.1
        )

        # Step 5: Save chart
        safe_column_name = column.replace(" ", "_")

        file_name = (
            f"data/processed/"
            f"{dataset_name.replace(' ', '_')}_"
            f"{safe_column_name}_histogram.html"
        )

        fig.write_html(file_name)

        generated_charts.append(file_name)

        print(f"Histogram generated: {file_name}")

    return generated_charts


def generate_categorical_bar_charts(df, dataset_name):

    print("\n===== CATEGORICAL BAR CHART GENERATION =====")

    # Step 1: Detect identifier columns
    identifier_report = detect_identifier_columns(df)

    if identifier_report.empty:
        identifier_columns = []
    else:
        identifier_columns = identifier_report["Column"].tolist()

    # Step 2: Select categorical columns
    categorical_df = df.select_dtypes(
        include=["object", "category", "bool"]
    ).drop(
        columns=identifier_columns,
        errors="ignore"
    )

    # Step 3: Remove constant columns
    categorical_df = categorical_df.loc[
        :, categorical_df.nunique(dropna=True) > 1
    ]

    if categorical_df.empty:
        print("No suitable categorical columns found.")
        return []

    generated_charts = []

    # Step 4: Generate bar charts
    for column in categorical_df.columns:

        value_counts = (
            categorical_df[column]
            .value_counts()
            .head(15)
            .reset_index()
        )

        value_counts.columns = [column, "Count"]

        fig = px.bar(
            value_counts,
            x=column,
            y="Count",
            title=f"{dataset_name} - Distribution of {column}",
            template="plotly_white"
        )

        fig.update_layout(
            xaxis_title=column,
            yaxis_title="Count",
            xaxis_tickangle=-45
        )

        # Step 5: Save chart
        safe_column_name = column.replace(" ", "_")

        file_name = (
            f"data/processed/"
            f"{dataset_name.replace(' ', '_')}_"
            f"{safe_column_name}_bar_chart.html"
        )

        fig.write_html(file_name)

        generated_charts.append(file_name)

        print(f"Bar chart generated: {file_name}")

    return generated_charts


def generate_correlation_heatmap(df, dataset_name):

    print("\n===== CORRELATION HEATMAP GENERATION =====")

    # Step 1: Detect identifier columns
    identifier_report = detect_identifier_columns(df)

    if identifier_report.empty:
        identifier_columns = []
    else:
        identifier_columns = identifier_report["Column"].tolist()

    # Step 2: Select numerical columns and exclude identifiers
    numerical_df = df.select_dtypes(include=np.number).drop(
        columns=identifier_columns,
        errors="ignore"
    )

    # Step 3: Remove constant columns
    numerical_df = numerical_df.loc[
        :, numerical_df.nunique(dropna=True) > 1
    ]

    # Step 4: Check whether enough columns are available
    if numerical_df.shape[1] < 2:
        print("Not enough numerical columns for correlation.")
        return None

    # Step 5: Calculate correlation
    correlation_matrix = numerical_df.corr()

    # Step 6: Generate heatmap
    fig = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"{dataset_name} - Correlation Heatmap",
        aspect="auto",
        template="plotly_white"
    )

    fig.update_layout(
        width=1000,
        height=800
    )

    # Step 7: Save heatmap
    file_name = (
        f"data/processed/"
        f"{dataset_name.replace(' ', '_')}_correlation_heatmap.html"
    )

    fig.write_html(file_name)

    print(f"Correlation heatmap generated: {file_name}")

    return file_name


def generate_box_plots(df, dataset_name):

    print("\n===== BOX PLOT GENERATION =====")

    # Step 1: Detect identifier columns
    identifier_report = detect_identifier_columns(df)

    if identifier_report.empty:
        identifier_columns = []
    else:
        identifier_columns = identifier_report["Column"].tolist()

    # Step 2: Select numerical columns and exclude identifiers
    numerical_df = df.select_dtypes(include=np.number).drop(
        columns=identifier_columns,
        errors="ignore"
    )

    # Step 3: Remove constant columns
    numerical_df = numerical_df.loc[
        :, numerical_df.nunique(dropna=True) > 1
    ]

    if numerical_df.empty:
        print("No suitable numerical columns found.")
        return []

    generated_charts = []

    # Step 4: Generate box plots
    for column in numerical_df.columns:

        fig = px.box(
            df,
            y=column,
            points="outliers",
            title=f"{dataset_name} - Box Plot of {column}",
            template="plotly_white"
        )

        fig.update_layout(
            xaxis_title=column,
            yaxis_title="Value"
        )

        # Step 5: Save chart
        safe_column_name = column.replace(" ", "_")

        file_name = (
            f"data/processed/"
            f"{dataset_name.replace(' ', '_')}_"
            f"{safe_column_name}_box_plot.html"
        )

        fig.write_html(file_name)

        generated_charts.append(file_name)

        print(f"Box plot generated: {file_name}")

    return generated_charts
