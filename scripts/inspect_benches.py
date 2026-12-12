
import pandas as pd
from pathlib import Path

path = Path(
    r"D:\B - TECH CSE\Final_year_project\Dataset\commercial_candidates.csv"
)

df = pd.read_csv(path)

# Extract the source folder from pdf_link
df["aws_bench"] = df["pdf_link"].str.extract(
    r"court/cnrorders/([^/]+)/"
)

print("Unique court and AWS bench combinations:\n")

print(
    df.groupby(["court", "year", "aws_bench"])
      .size()
      .to_string()
)

print("\nMissing bench identifiers:")
print(df["aws_bench"].isna().sum())

print("\nAll unique AWS benches:")
print(df["aws_bench"].dropna().unique().tolist())
