"""Read-only discovery of downloaded PDFs and mapping to existing CSV metadata."""

import csv
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from app.db.models.enums import CommercialStatus

_FILENAME_DATE_RE = re.compile(r"_(\d{4}-\d{2}-\d{2})\.pdf$", re.IGNORECASE)
_CASE_PREFIX_RE = re.compile(r"^([A-Za-z0-9().\-\s]+?)/(\d+/\d{4})\s+of\s+", re.IGNORECASE)


@dataclass(frozen=True)
class DiscoveredPdf:
    """Represents one discovered PDF paired with matched CSV metadata (if available)."""

    file_path: Path
    relative_path: str
    local_filename: str
    original_filename: str
    cnr: str | None
    s3_uri: str | None
    court_name: str | None
    aws_court_code: str | None
    aws_bench: str | None
    bench_label: str | None
    year: int | None
    case_title: str | None
    case_type: str | None
    case_number: str | None
    parquet_decision_date: date | None
    filename_date: date | None
    disposal_nature: str | None
    commercial_status: CommercialStatus
    metadata_seed: dict[str, Any] | None


def _parse_iso_date(value: str | None) -> date | None:
    if not value or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def _parse_filename_date(filename: str) -> date | None:
    match = _FILENAME_DATE_RE.search(filename)
    if not match:
        return None
    return _parse_iso_date(match.group(1))


def _parse_case_type_and_number(title: str | None) -> tuple[str | None, str | None]:
    if not title:
        return (None, None)
    match = _CASE_PREFIX_RE.match(title.strip())
    if not match:
        return (None, None)
    case_type = re.sub(r"\s+", " ", match.group(1)).strip()
    case_number = f"{case_type}/{match.group(2).strip()}"
    return (case_type, case_number)


def _load_candidate_csv(csv_path: Path) -> dict[str, dict[str, str]]:
    """Load selected_30_commercial_candidates.csv keyed by expected local disk filename."""
    if not csv_path.exists():
        return {}

    mapping: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            year = (row.get("year") or "").strip()
            aws_bench = (row.get("aws_bench") or "").strip()
            pdf_filename = Path((row.get("pdf_filename") or "").strip()).name
            if year and aws_bench and pdf_filename:
                expected_local = f"{year}_{aws_bench}_{pdf_filename}"
                mapping[expected_local] = row
    return mapping


def discover_selected_pdfs(
    dataset_root: Path,
    *,
    pdf_subdir: Path = Path("judgments") / "selected_2024_2025",
    candidate_csv_relpath: Path = Path("selected_30_commercial_candidates.csv"),
) -> list[DiscoveredPdf]:
    """Discover PDFs under DATASET_ROOT without modifying or duplicating source files."""
    target_dir = (dataset_root / pdf_subdir).resolve()
    if not target_dir.exists():
        raise FileNotFoundError(f"PDF directory does not exist: {target_dir}")

    csv_path = (dataset_root / candidate_csv_relpath).resolve()
    csv_by_local_name = _load_candidate_csv(csv_path)

    discovered: list[DiscoveredPdf] = []
    for pdf_path in sorted(target_dir.glob("*.pdf")):
        local_filename = pdf_path.name
        relative_path = pdf_path.relative_to(dataset_root.resolve()).as_posix()
        row = csv_by_local_name.get(local_filename)

        if row is not None:
            original_filename = Path((row.get("pdf_filename") or local_filename).strip()).name
            case_title = (row.get("title") or "").strip() or None
            case_type, case_number = _parse_case_type_and_number(case_title)
            year_raw = (row.get("year") or "").strip()
            year = int(year_raw) if year_raw.isdigit() else None
            disposal_nature = (row.get("disposal_nature") or "").strip() or None
            judges_raw = (row.get("judge") or "").strip()
            judges = [j.strip() for j in judges_raw.split(",") if j.strip()] if judges_raw else []
            keyword_hits = [
                k.strip() for k in (row.get("keyword_hits") or "").split(",") if k.strip()
            ]

            metadata_seed: dict[str, Any] = {
                "judges": judges,
                "dispute_category": (row.get("proposed_category") or "").strip() or None,
                "field_provenance_json": {
                    "source_file": candidate_csv_relpath.as_posix(),
                    "selection_id": (row.get("selection_id") or "").strip() or None,
                    "pdf_link": (row.get("pdf_link") or "").strip() or None,
                    "keyword_hits": keyword_hits,
                    "pdf_exists_flag_in_parquet": (row.get("pdf_exists") or "").strip() or None,
                },
            }

            discovered.append(
                DiscoveredPdf(
                    file_path=pdf_path,
                    relative_path=relative_path,
                    local_filename=local_filename,
                    original_filename=original_filename,
                    cnr=(row.get("cnr") or "").strip() or None,
                    s3_uri=(row.get("s3_uri") or "").strip() or None,
                    court_name=(row.get("court") or "").strip() or None,
                    aws_court_code=(row.get("aws_court_code") or "").strip() or None,
                    aws_bench=(row.get("aws_bench") or "").strip() or None,
                    bench_label=(row.get("bench") or "").strip() or None,
                    year=year,
                    case_title=case_title,
                    case_type=case_type,
                    case_number=case_number,
                    parquet_decision_date=_parse_iso_date(row.get("decision_date")),
                    filename_date=_parse_filename_date(original_filename),
                    disposal_nature=disposal_nature,
                    commercial_status=CommercialStatus.CANDIDATE,
                    metadata_seed=metadata_seed,
                )
            )
        else:
            discovered.append(
                DiscoveredPdf(
                    file_path=pdf_path,
                    relative_path=relative_path,
                    local_filename=local_filename,
                    original_filename=local_filename,
                    cnr=None,
                    s3_uri=None,
                    court_name=None,
                    aws_court_code=None,
                    aws_bench=None,
                    bench_label=None,
                    year=None,
                    case_title=None,
                    case_type=None,
                    case_number=None,
                    parquet_decision_date=None,
                    filename_date=_parse_filename_date(local_filename),
                    disposal_nature=None,
                    commercial_status=CommercialStatus.UNVERIFIED,
                    metadata_seed=None,
                )
            )

    return discovered
