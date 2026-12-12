
import json
from pathlib import Path

path = Path(
    r"D:\B - TECH CSE\Final_year_project\Dataset\indexes\delhi_2015_index.json"
)

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

print("Top-level keys:", data.keys())

print("\nArchive part details:")

for part in data["parts"]:
    print("\nPart keys:", part.keys())

    print("\nFirst file entry:")
    print(part["files"][0])

    print("\nSecond file entry:")
    print(part["files"][1])

    break
