
import pandas as pd
import subprocess
from pathlib import Path
import re

BASE = Path(r"D:\B - TECH CSE\Final_year_project")
DATASET = BASE / "Dataset"

CSV_PATH = DATASET / "commercial_candidates.csv"
OUTPUT = DATASET / "judgments" / "staging"

BUCKET = "s3://indian-high-court-judgments"

COURT_CODES = {
    "dhcdb": "7_26",
    "hc_cis_mas": "33_10",
    "mdubench": "33_10"
}

df = pd.read_csv(CSV_PATH)

# Recover the actual AWS bench from the PDF reference.
df["aws_bench"] = df["pdf_link"].str.extract(
    r"court/cnrorders/([^/]+)/"
)

# Select 20 records for the initial download test.
df = df.head(20).copy()

results = []

for index, row in df.iterrows():

    bench = row["aws_bench"]
    year = str(row["year"])

    if bench not in COURT_CODES:
        print("Unknown bench:", bench)
        continue

    # Extract the PDF filename from pdf_link.
    filename = str(row["pdf_link"]).split("/")[-1]

    if not filename.lower().endswith(".pdf"):
        print("Invalid PDF filename:", filename)
        continue

    court_code = COURT_CODES[bench]

    source = (
        f"{BUCKET}/data/pdf/year={year}/"
        f"court={court_code}/bench={bench}/{filename}"
    )

    court_folder = {
        "dhcdb": "Delhi",
        "hc_cis_mas": "Madras",
        "mdubench": "Madurai"
    }[bench]

    destination_folder = OUTPUT / court_folder / year
    destination_folder.mkdir(parents=True, exist_ok=True)

    destination = destination_folder / filename

    print(f"\n[{index + 1}/20] Downloading: {filename}")

    if destination.exists():
        print("Already exists. Skipping.")
        status = "ALREADY_EXISTS"
    else:
        command = [
            "aws", "s3", "cp",
            source,
            str(destination),
            "--no-sign-request",
            "--only-show-errors"
        ]

        process = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if process.returncode == 0 and destination.exists():
            with open(destination, "rb") as f:
                valid_pdf = f.read(5) == b"%PDF-"

            if valid_pdf:
                print("SUCCESS")
                status = "SUCCESS"
            else:
                print("Downloaded file is not a valid PDF.")
                destination.unlink(missing_ok=True)
                status = "INVALID_PDF"
        else:
            print("DOWNLOAD FAILED")
            print(process.stderr.strip())
            status = "FAILED"

    results.append({
        "title": row["title"],
        "year": year,
        "court": row["court"],
        "aws_bench": bench,
        "filename": filename,
        "source": source,
        "local_path": str(destination),
        "status": status
    })

manifest = pd.DataFrame(results)

manifest.to_csv(
    DATASET / "download_test_manifest.csv",
    index=False
)

print("\n========== DOWNLOAD SUMMARY ==========")
print(manifest["status"].value_counts().to_string())
print("\nManifest saved to:", DATASET / "download_test_manifest.csv")
