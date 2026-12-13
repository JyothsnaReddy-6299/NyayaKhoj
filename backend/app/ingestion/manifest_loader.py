"""Read-only discovery of downloaded PDFs and mapping to existing CSV metadata."""

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from app.db.models.enums import CommercialStatus

_FILENAME_DATE_RE = re.compile(r"_(\d{4}-\d{2}-\d{2})\.pdf$", re.IGNORECASE)
_CASE_PREFIX_RE = re.compile(r"^([A-Za-z0-9().\-\s]+?)/(\d+/\d{4})\s+of\s+", re.IGNORECASE)
_HC_PARTY_SPLIT_RE = re.compile(r"^(.+?)\s+of\s+(.+?)\s+Vs\.?\s+(.+)$", re.IGNORECASE)

_PRECEDENT_BENCH_LABELS = {
    "dhcdb": "Delhi",
    "calcutta_original_side": "Calcutta Original Side",
    "calcutta_appellate_side": "Calcutta Appellate Side",
}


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
    raw = value.strip()
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        pass
    try:
        return datetime.strptime(raw[:10], "%d-%m-%Y").date()
    except ValueError:
        return None


def _compute_file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _split_hc_parties(case_title: str | None) -> tuple[list[str], list[str]]:
    if not case_title:
        return ([], [])
    match = _HC_PARTY_SPLIT_RE.match(case_title.strip())
    if not match:
        return ([], [])
    pet = match.group(2).strip(" ,")
    resp = match.group(3).strip(" ,")
    return ([pet] if pet else [], [resp] if resp else [])


def _clean_nullable_str(value: Any, *, max_len: int | None = None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    if max_len is not None and len(text) > max_len:
        return text[:max_len]
    return text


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
            petitioners, respondents = _split_hc_parties(case_title)

            metadata_seed: dict[str, Any] = {
                "judges": judges,
                "petitioners": petitioners,
                "respondents": respondents,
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


def discover_precedent_pdfs(
    dataset_root: Path,
    *,
    manifest_relpath: Path = Path("precedent_expansion") / "manifests" / "precedent_download_manifest.csv",
    verify_sha256: bool = True,
) -> list[DiscoveredPdf]:
    """Load targeted precedent expansion manifest and pair with official Parquet metadata."""
    root_resolved = dataset_root.resolve()
    manifest_path = (root_resolved / manifest_relpath).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Precedent manifest does not exist: {manifest_path}")

    official_meta_path = manifest_path.with_name("precedent_official_metadata.json")
    official_by_local: dict[str, dict[str, Any]] = {}
    if official_meta_path.is_file():
        official_by_local = json.loads(official_meta_path.read_text(encoding="utf-8"))

    discovered: list[DiscoveredPdf] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            local_filename = _clean_nullable_str(row.get("Local filename"))
            source_dataset = _clean_nullable_str(row.get("Source dataset"))
            s3_uri = _clean_nullable_str(row.get("Original source object path"))
            if not local_filename or not source_dataset:
                continue

            subdir = (
                Path("precedent_expansion") / "judgments" / "supreme_court"
                if source_dataset == "indian-supreme-court-judgments"
                else Path("precedent_expansion") / "judgments" / "high_courts"
            )
            pdf_path = (root_resolved / subdir / local_filename).resolve()
            if not pdf_path.is_relative_to(root_resolved):
                raise ValueError(f"Precedent PDF path escapes dataset root: {pdf_path}")
            if not pdf_path.is_file():
                raise FileNotFoundError(f"Precedent PDF missing on disk: {pdf_path}")

            recorded_sha = _clean_nullable_str(row.get("SHA-256 hash"))
            if verify_sha256 and recorded_sha:
                actual_sha = _compute_file_sha256(pdf_path)
                if actual_sha != recorded_sha.lower():
                    raise ValueError(
                        f"SHA-256 mismatch for {local_filename}: expected {recorded_sha}, got {actual_sha}"
                    )

            official = official_by_local.get(local_filename, {})
            original_filename = (
                Path(s3_uri.rsplit("/", 1)[-1]).name if s3_uri else local_filename
            )
            relative_path = pdf_path.relative_to(root_resolved).as_posix()

            decision_date = _parse_iso_date(
                _clean_nullable_str(official.get("decision_date"))
                or _clean_nullable_str(row.get("Decision date"))
            )
            filename_date = (
                _parse_filename_date(original_filename)
                if source_dataset != "indian-supreme-court-judgments"
                else None
            )
            year = (
                decision_date.year
                if decision_date is not None
                else (
                    int(official["parquet_year"])
                    if _clean_nullable_str(official.get("parquet_year"))
                    and str(official["parquet_year"]).isdigit()
                    else None
                )
            )

            case_title = _clean_nullable_str(official.get("title")) or _clean_nullable_str(
                row.get("Case title")
            )
            parsed_case_type, parsed_case_number = _parse_case_type_and_number(case_title)
            case_number = (
                parsed_case_number
                or _clean_nullable_str(official.get("case_id"), max_len=128)
                or _clean_nullable_str(row.get("Case number"), max_len=128)
            )

            if source_dataset == "indian-supreme-court-judgments":
                court_name = _clean_nullable_str(official.get("court"), max_len=255) or "Supreme Court of India"
                aws_court_code = None
                aws_bench = None
                bench_label = None
                pet = _clean_nullable_str(official.get("petitioner"))
                resp = _clean_nullable_str(official.get("respondent"))
                petitioners = [pet] if pet else []
                respondents = [resp] if resp else []
                case_type = None
            else:
                court_name = _clean_nullable_str(row.get("Court"), max_len=255) or _clean_nullable_str(
                    official.get("court"), max_len=255
                )
                aws_court_code = _clean_nullable_str(official.get("court_code"), max_len=32)
                aws_bench = _clean_nullable_str(official.get("aws_bench"), max_len=64)
                bench_label = (
                    _PRECEDENT_BENCH_LABELS.get(aws_bench or "") if aws_bench else None
                )
                petitioners, respondents = _split_hc_parties(case_title)
                case_type = _clean_nullable_str(parsed_case_type, max_len=128)

            judges_raw = _clean_nullable_str(official.get("judge"))
            judges = (
                [j.strip() for j in judges_raw.split(",") if j.strip()]
                if judges_raw
                else []
            )

            field_provenance: dict[str, Any] = {
                "source_file": manifest_relpath.as_posix(),
                "source_dataset": source_dataset,
                "s3_uri": s3_uri,
                "attribution": "CC BY 4.0",
                "metadata_source_file": _clean_nullable_str(official.get("metadata_source_file")),
                "recorded_sha256": recorded_sha,
            }
            if source_dataset == "indian-supreme-court-judgments":
                if _clean_nullable_str(official.get("case_id")):
                    field_provenance["neutral_citation"] = _clean_nullable_str(official.get("case_id"))
                if _clean_nullable_str(official.get("citation")):
                    field_provenance["reporter_citation"] = _clean_nullable_str(official.get("citation"))
                if _clean_nullable_str(official.get("nc_display")):
                    field_provenance["nc_display"] = _clean_nullable_str(official.get("nc_display"))
                if _clean_nullable_str(official.get("author_judge")):
                    field_provenance["author_judge"] = _clean_nullable_str(official.get("author_judge"))
            else:
                if _clean_nullable_str(official.get("pdf_link")):
                    field_provenance["pdf_link"] = _clean_nullable_str(official.get("pdf_link"))
                if _clean_nullable_str(official.get("date_of_registration")):
                    field_provenance["date_of_registration"] = _clean_nullable_str(
                        official.get("date_of_registration")
                    )

            metadata_seed: dict[str, Any] = {
                "judges": judges,
                "petitioners": petitioners,
                "respondents": respondents,
                "dispute_category": None,
                "field_provenance_json": field_provenance,
            }

            discovered.append(
                DiscoveredPdf(
                    file_path=pdf_path,
                    relative_path=relative_path,
                    local_filename=local_filename,
                    original_filename=original_filename,
                    cnr=_clean_nullable_str(official.get("cnr"), max_len=64),
                    s3_uri=s3_uri,
                    court_name=court_name,
                    aws_court_code=aws_court_code,
                    aws_bench=aws_bench,
                    bench_label=bench_label,
                    year=year,
                    case_title=case_title,
                    case_type=case_type,
                    case_number=case_number,
                    parquet_decision_date=decision_date,
                    filename_date=filename_date,
                    disposal_nature=_clean_nullable_str(official.get("disposal_nature"), max_len=255),
                    commercial_status=CommercialStatus.UNVERIFIED,
                    metadata_seed=metadata_seed,
                )
            )

    return discovered
