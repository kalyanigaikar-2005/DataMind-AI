
import pandas as pd
from pathlib import Path

# Location of our datasets
data_path = Path("data/raw")

# Find Excel and CSV files
excel_files = list(data_path.glob("*.xlsx"))
csv_files = list(data_path.glob("*.csv"))

print("===== DATAMIND AI DATASET CHECK =====")

# Read Excel dataset
if excel_files:
    sales_df = pd.read_excel(excel_files[0])

    print("\n===== ONLINE RETAIL DATASET =====")
    print("File:", excel_files[0].name)
    print("Rows and Columns:", sales_df.shape)
    print("\nFirst 5 Records:")
    print(sales_df.head())
else:
    print("\nExcel dataset not found!")

# Read CSV dataset
if csv_files:
    hr_df = pd.read_csv(csv_files[0])

    print("\n===== HR ANALYTICS DATASET =====")
    print("File:", csv_files[0].name)
    print("Rows and Columns:", hr_df.shape)
    print("\nFirst 5 Records:")
    print(hr_df.head())
else:
    print("\nCSV dataset not found!")
