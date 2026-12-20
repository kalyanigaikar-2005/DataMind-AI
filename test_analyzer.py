
import pandas as pd

from src.data_analyzer import run_complete_eda

datasets = {
    "Online Retail": pd.read_csv(
        "data/processed/online_retail_cleaned.csv"
    ),
    "HR Analytics": pd.read_csv(
        "data/processed/hr_cleaned.csv"
    )
}

all_results = {}

for dataset_name, df in datasets.items():

    print("\n")
    print("#" * 65)
    print("DATASET:", dataset_name)
    print("#" * 65)

    results = run_complete_eda(df)

    all_results[dataset_name] = results

print("\nBoth datasets completed EDA successfully!")
