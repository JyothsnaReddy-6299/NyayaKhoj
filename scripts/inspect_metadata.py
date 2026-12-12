
import pandas as pd
from pathlib import Path

base = Path(
    r"D:\B - TECH CSE\Final_year_project\Dataset\metadata\parquet"
)

files = sorted(base.rglob("metadata.parquet"))

print("Total metadata files:", len(files))

if files:
    file = files[0]

    print("\nInspecting:", file)

    df = pd.read_parquet(file)

    print("\nNumber of records:", len(df))

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst two records:")
    print(df.head(2).to_string())

else:
    print("No metadata files found!")
