

import pandas as pd

from src.data_preprocessor import preprocess_dataset


# ==========================================
# DATAMIND AI - MULTI-DATASET PREPROCESSING
# ==========================================

# Load both datasets
datasets = {

    "Online Retail": pd.read_excel(
        "data/raw/Online Retail.xlsx",
        parse_dates=["InvoiceDate"]
    ),

    "HR Analytics": pd.read_csv(
        "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"
    )
}


# Store cleaned datasets
cleaned_datasets = {}


# Process both datasets
for dataset_name, df in datasets.items():

    print("\n" + "=" * 55)
    print("PROCESSING:", dataset_name)
    print("=" * 55)

    print("\nOriginal Shape:", df.shape)

    # Run common preprocessing pipeline
    cleaned_df = preprocess_dataset(df)

    # Store result
    cleaned_datasets[dataset_name] = cleaned_df

    print("\nFINAL CLEANED DATASET")
    print("Dataset:", dataset_name)
    print("Shape:", cleaned_df.shape)
    print("Missing Values:", cleaned_df.isnull().sum().sum())
    print("Duplicate Records:", cleaned_df.duplicated().sum())


# ==========================================
# SAVE BOTH CLEANED DATASETS
# ==========================================

print("\n===== SAVING CLEANED DATASETS =====")

cleaned_datasets["Online Retail"].to_csv(
    "data/processed/online_retail_cleaned.csv",
    index=False
)

cleaned_datasets["HR Analytics"].to_csv(
    "data/processed/hr_cleaned.csv",
    index=False
)

print("Both datasets saved successfully!")


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n===== DATAMIND AI - FINAL SUMMARY =====")

for name, df in cleaned_datasets.items():

    print("\nDataset:", name)
    print("Final Shape:", df.shape)
    print("Total Columns:", len(df.columns))
    print("Missing Values:", df.isnull().sum().sum())
    print("Duplicate Records:", df.duplicated().sum())
