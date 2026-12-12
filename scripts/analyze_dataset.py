
import pandas as pd
from pathlib import Path
import re

BASE = Path(
    r"D:\B - TECH CSE\Final_year_project\Dataset\metadata\parquet"
)

OUTPUT = Path(
    r"D:\B - TECH CSE\Final_year_project\Dataset"
)

# Initial commercial-dispute search terms.
keywords = [
    "commercial dispute",
    "commercial court",
    "commercial suit",
    "arbitration",
    "arbitral award",
    "breach of contract",
    "contractual dispute",
    "specific performance",
    "sale of goods",
    "insolvency",
    "bankruptcy",
    "shareholder dispute",
    "partnership dispute",
    "joint venture",
    "letter of credit",
    "negotiable instruments",
    "recovery of dues",
    "debt recovery",
    "intellectual property",
]

pattern = re.compile(
    "|".join(re.escape(word) for word in keywords),
    re.IGNORECASE
)

files = sorted(BASE.rglob("metadata.parquet"))

print("Total files found:", len(files))

total_records = 0
pdf_true = 0
pdf_false = 0
pdf_null = 0

year_report = []
candidates = []

for file in files:

    print("\nProcessing:", file)

    df = pd.read_parquet(
        file,
        columns=[
            "title",
            "description",
            "judge",
            "pdf_link",
            "cnr",
            "decision_date",
            "disposal_nature",
            "court",
            "pdf_exists"
        ]
    )

    count = len(df)
    total_records += count

    pdf_true += int((df["pdf_exists"] == True).sum())
    pdf_false += int((df["pdf_exists"] == False).sum())
    pdf_null += int(df["pdf_exists"].isna().sum())

    year = file.parent.name
    court = file.parent.parent.name

    year_report.append({
        "year": year,
        "bench": court,
        "records": count
    })

    text = (
        df["title"].fillna("")
        + " "
        + df["description"].fillna("")
    )

    matches = text.str.contains(pattern, na=False)

    selected = df.loc[matches].copy()

    selected["year"] = year
    selected["bench"] = court

    selected["keyword_hits"] = text[matches].apply(
        lambda value: ", ".join(
            word for word in keywords
            if re.search(re.escape(word), value, re.IGNORECASE)
        )
    )

    selected["description"] = (
        selected["description"]
        .fillna("")
        .str.slice(0, 1500)
    )

    candidates.append(selected)

    print("Records:", count)
    print("Potential commercial matches:", len(selected))

print("\n========== DATASET SUMMARY ==========")

print("Total records:", total_records)
print("PDF marked available:", pdf_true)
print("PDF marked unavailable:", pdf_false)
print("PDF availability unknown:", pdf_null)

report = pd.DataFrame(year_report)

report.to_csv(
    OUTPUT / "dataset_year_report.csv",
    index=False
)

if candidates:
    result = pd.concat(candidates, ignore_index=True)

    result.to_csv(
        OUTPUT / "commercial_candidates.csv",
        index=False
    )

    print("\nPotential commercial candidates:", len(result))

print("\nReports saved successfully.")
