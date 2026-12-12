
import pandas as pd

path = r"D:\B - TECH CSE\Final_year_project\Dataset\commercial_candidates.csv"

df = pd.read_csv(path)

columns = [
    "title",
    "court",
    "decision_date",
    "pdf_link",
    "pdf_exists",
    "keyword_hits"
]

print("Total candidates:", len(df))
print(df[columns].head(10).to_string(index=False))
