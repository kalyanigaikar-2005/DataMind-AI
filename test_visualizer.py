
import pandas as pd

from src.data_visualizer import (
    generate_numerical_histograms,
    generate_categorical_bar_charts,
    generate_correlation_heatmap,
    generate_box_plots
)

datasets = {
    "Online Retail": pd.read_csv(
        "data/processed/online_retail_cleaned.csv"
    ),

    "HR Analytics": pd.read_csv(
        "data/processed/hr_cleaned.csv"
    )
}


for dataset_name, df in datasets.items():

    print("\n" + "=" * 55)
    print("DATASET:", dataset_name)
    print("=" * 55)

    # Step 1: Generate numerical histograms
    charts = generate_numerical_histograms(
        df,
        dataset_name
    )

    print("\nTotal histograms generated:", len(charts))

    # Step 2: Generate categorical bar charts
    bar_charts = generate_categorical_bar_charts(
        df,
        dataset_name
    )

    print("\nTotal bar charts generated:", len(bar_charts))

        # Step 3: Generate correlation heatmap
    heatmap = generate_correlation_heatmap(
        df,
        dataset_name
    )

    print("\nCorrelation heatmap:", heatmap)

        # Step 4: Generate box plots
    box_plots = generate_box_plots(
        df,
        dataset_name
    )

    print("\nTotal box plots generated:", len(box_plots))


print("\nBoth datasets visualization testing completed!")
