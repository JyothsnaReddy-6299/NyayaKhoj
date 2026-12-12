import pandas as pd
import subprocess
from pathlib import Path
import csv

PROJECT = Path(r"D:\B - TECH CSE\Final_year_project")
DATASET = PROJECT / "Dataset"
INPUT_CSV = DATASET / "selected_30_commercial_candidates.csv"
OUTPUT_DIR = DATASET / "judgments" / "selected_2024_2025"
LOG_FILE = DATASET / "logs" / "download_log_30_cases.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_CSV)

required = ["year", "aws_bench", "aws_court_code", "pdf_filename", "s3_uri"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"CSV is missing required columns: {missing}")

if len(df) != 30:
    raise ValueError(f"Expected 30 rows, found {len(df)}")

results = []

for number, row in enumerate(df.to_dict("records"), start=1):
    year = int(row["year"])
    bench = str(row["aws_bench"])
    filename = Path(str(row["pdf_filename"])).name
    s3_uri = str(row["s3_uri"])

    # Prevent malformed paths or unexpected folders.
    if not filename.lower().endswith(".pdf") or "/" in filename or "\\" in filename:
        print(f"SKIP {number}: invalid filename: {filename}")
        results.append({
            "selection_id": row.get("selection_id", number),
            "title": row.get("title", ""),
            "s3_uri": s3_uri,
            "local_file": "",
            "status": "SKIPPED_INVALID_FILENAME"
        })
        continue

    local_name = f"{year}_{bench}_{filename}"
    destination = OUTPUT_DIR / local_name

    if destination.exists() and destination.stat().st_size > 0:
        print(f"ALREADY EXISTS {number}/30: {local_name}")
        status = "ALREADY_EXISTS"
    else:
        print(f"\nDownloading {number}/30: {row.get('title', filename)}")
        command = [
            "aws", "s3", "cp", s3_uri, str(destination),
            "--no-sign-request"
        ]
        completed = subprocess.run(command)

        if completed.returncode == 0 and destination.exists() and destination.stat().st_size > 0:
            print("SUCCESS:", local_name)
            status = "DOWNLOADED"
        else:
            print("FAILED:", s3_uri)
            if destination.exists() and destination.stat().st_size == 0:
                destination.unlink()
            status = "FAILED"

    results.append({
        "selection_id": row.get("selection_id", number),
        "title": row.get("title", ""),
        "s3_uri": s3_uri,
        "local_file": str(destination) if status in ("DOWNLOADED", "ALREADY_EXISTS") else "",
        "status": status
    })

pd.DataFrame(results).to_csv(LOG_FILE, index=False)

print("\nDownload run finished.")
print(pd.Series([r["status"] for r in results]).value_counts())
print("PDF folder:", OUTPUT_DIR)
print("Download log:", LOG_FILE)
