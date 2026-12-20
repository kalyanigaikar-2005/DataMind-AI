
import pandas as pd

from src.data_profiler import generate_data_quality_report


# Load Online Retail Dataset
retail_df = pd.read_excel(
    "data/raw/Online Retail.xlsx",
    parse_dates=["InvoiceDate"]
)

print("Online Retail Dataset Loaded Successfully!")
print("Dataset Shape:", retail_df.shape)


# Generate Complete Data Quality Report
retail_report = generate_data_quality_report(retail_df)


# Display Data Type Report
print("\n===== FINAL DATA TYPE REPORT =====")
print(retail_report["data_types"].to_string(index=False))


# Display Identifier Report
print("\n===== IDENTIFIER COLUMN REPORT =====")
print(retail_report["identifier_columns"].to_string(index=False))
