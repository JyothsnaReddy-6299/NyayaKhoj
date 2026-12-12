
import pandas as pd

path = r"D:\B - TECH CSE\Final_year_project\Dataset\commercial_candidates.csv"

df = pd.read_csv(path)

print("Columns:")
print(df.columns.tolist())

print("\nFirst 5 candidates:")
print(
    df[["title", "year", "bench", "pdf_link", "keyword_hits"]]
    .head()
    .to_string(index=False)
)

