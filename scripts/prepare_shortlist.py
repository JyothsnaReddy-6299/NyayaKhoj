
import pandas as pd
from pathlib import Path

dataset = Path(r"D:\B - TECH CSE\Final_year_project\Dataset")
input_file = dataset / "commercial_candidates.csv"

df = pd.read_csv(input_file)

# Keep only 2024 and 2025
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df = df[df["year"].isin([2024, 2025])].copy()

# Extract the actual AWS bench code from pdf_link
df["aws_bench"] = df["pdf_link"].astype(str).str.extract(
    r"court/cnrorders/([^/]+)/"
)

# Extract the PDF filename
df["pdf_filename"] = df["pdf_link"].astype(str).str.split("/").str[-1]

# Remove records without usable PDF paths
df = df[
    df["aws_bench"].notna()
    & df["pdf_filename"].str.endswith(".pdf", na=False)
]

output_file = dataset / "shortlist_2024_2025.csv"
df.to_csv(output_file, index=False)

print("Shortlist created successfully.")
print("Total candidates:", len(df))
print("\nCandidates by year:")
print(df["year"].value_counts().sort_index())
print("\nCandidates by bench:")
print(df["aws_bench"].value_counts())
print("\nSaved to:", output_file)
