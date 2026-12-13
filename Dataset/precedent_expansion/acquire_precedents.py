"""Targeted precedent metadata matching and verified PDF acquisition for NyayaKhoj Phase 3.2.

Preserves all original datasets, runs strictly against Dataset/precedent_expansion/,
matches PostgreSQL extracted_citations against targeted SC/HC Parquet metadata using
deterministic priority rules, verifies S3 object existence, downloads verified English
PDFs idempotently via `aws s3 cp --no-sign-request`, and validates every downloaded PDF
with PyMuPDF.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPANSION_ROOT = PROJECT_ROOT / "Dataset" / "precedent_expansion"
SC_META_DIR = EXPANSION_ROOT / "metadata" / "supreme_court"
HC_META_DIR = EXPANSION_ROOT / "metadata" / "high_courts"
SC_PDF_DIR = EXPANSION_ROOT / "judgments" / "supreme_court"
HC_PDF_DIR = EXPANSION_ROOT / "judgments" / "high_courts"
MANIFEST_DIR = EXPANSION_ROOT / "manifests"
LOG_DIR = EXPANSION_ROOT / "logs"

EXISTING_30_DIR = PROJECT_ROOT / "Dataset" / "judgments" / "selected_2024_2025"
AWS_CLI = PROJECT_ROOT / "AWS dataset" / "aws.exe"
BACKEND_VENV_PYTHON = PROJECT_ROOT / "backend" / ".venv" / "Scripts" / "python.exe"
BACKEND_ENV_PATH = PROJECT_ROOT / "backend" / ".env"

SC_BUCKET = "indian-supreme-court-judgments"
HC_BUCKET = "indian-high-court-judgments"
MAX_DOWNLOAD_CAP = 150

STOPWORDS = {
    "THE",
    "OF",
    "AND",
    "OR",
    "IN",
    "AT",
    "BY",
    "FOR",
    "WITH",
    "TO",
    "FROM",
    "ON",
    "AN",
    "A",
    "MS",
    "M/S",
    "MIS",
    "PVT",
    "PRIVATE",
    "LTD",
    "LIMITED",
    "INC",
    "CO",
    "CORP",
    "CORPORATION",
    "COMPANY",
    "ANR",
    "ORS",
    "ANOTHER",
    "OTHERS",
    "THROUGH",
    "THRU",
    "REP",
    "REPRESENTED",
    "SHRI",
    "SMT",
    "DR",
    "MR",
    "MRS",
    "ITS",
    "AUTHORISED",
    "SIGNATORY",
    "DIRECTOR",
    "SECRETARY",
    "REGISTRAR",
    "GENERAL",
    "P",
    "I",
    "GOVT",
    "GOVERNMENT",
    "JUDICATURE",
    "AFORESAID",
    "JUDGEMENT",
    "JUDGMENT",
    "CJ",
    "HONBLE",
    "KARNAL",
}

GENERIC_PARTIES = {
    "INDIA",
    "INDIAN",
    "STATE",
    "UNION",
    "HIGH",
    "COURT",
    "ENGINEER",
    "CHIEF",
    "MILITARY",
    "SERVICE",
    "SERVICES",
    "AUTHORITY",
    "NATIONAL",
    "HIGHWAY",
    "HIGHWAYS",
    "POWER",
    "PROJECTS",
    "ENTERPRISES",
    "INDUSTRIES",
    "SOLUTIONS",
    "ENERGY",
    "BANK",
    "ENGINEERING",
    "LIMITED",
    "TECH",
    "TECHNOLOGIES",
    "COMMISSIONER",
    "DEVELOPMENT",
    "URBAN",
    "METRO",
    "RAIL",
    "HARYANA",
    "MAHARASHTRA",
    "HIMACHAL",
    "PRADESH",
    "MADRAS",
    "DELHI",
    "BOMBAY",
    "CALCUTTA",
    "RAJASTHAN",
    "KARNATAKA",
    "KERALA",
    "PUNJAB",
}

ABBREV_EXPANSIONS = {
    "DDA": ["DELHI", "DEVELOPMENT", "AUTHORITY"],
    "CIT": ["COMMISSIONER", "INCOME", "TAX"],
    "SAIL": ["STEEL", "AUTHORITY", "INDIA"],
    "ONGC": ["OIL", "NATURAL", "GAS"],
    "NHAI": ["NATIONAL", "HIGHWAYS", "AUTHORITY", "INDIA"],
    "HIGHWAY": ["HIGHWAYS"],
    "HPCL": ["HINDUSTAN", "PETROLEUM", "CORPORATION"],
    "HUDA": ["HARYANA", "URBAN", "DEVELOPMENT", "AUTHORITY"],
    "DMRC": ["DELHI", "METRO", "RAIL", "CORPORATION"],
    "HSCC": ["HSCC"],
    "ITD": ["ITD"],
    "MMTC": ["MMTC"],
    "UHL": ["UHL"],
    "SMC": ["SMC"],
    "COC": ["COMMITTEE", "CREDITORS"],
    "ESSAR": ["ESSAR"],
}

COURT_CODE_MAP = {
    "7_26": "High Court of Delhi",
    "19_16": "Calcutta High Court",
    "27_1": "High Court of Bombay",
}

logger = logging.getLogger("nyayakhoj.precedent_acquisition")


def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / "acquisition_run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def load_citations_from_db() -> list[dict[str, Any]]:
    """Read extracted_citations and source document info from PostgreSQL read-only."""
    helper_code = "\n".join([
        "import json, os",
        "from dotenv import load_dotenv",
        "from sqlalchemy import create_engine, text",
        f"load_dotenv(r'{BACKEND_ENV_PATH}')",
        "eng = create_engine(os.environ['DATABASE_URL'])",
        "q = text('''SELECT ec.id::text, ec.normalized_citation, ec.original_citation_text, "
        "ec.citation_type, ec.cited_case_title, ec.source_page_numbers, "
        "ec.context_excerpt, d.original_filename AS source_filename "
        "FROM extracted_citations ec JOIN documents d ON d.id = ec.source_document_id "
        "ORDER BY ec.normalized_citation, d.original_filename''')",
        "with eng.connect() as c:",
        "    print(json.dumps([dict(r._mapping) for r in c.execute(q)], default=str))",
    ])
    if BACKEND_VENV_PYTHON.exists():
        proc = subprocess.run(
            [str(BACKEND_VENV_PYTHON), "-c", helper_code],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"PostgreSQL helper failed: {proc.stderr}")
        return json.loads(proc.stdout)
    raise RuntimeError(f"Backend venv Python not found at {BACKEND_VENV_PYTHON}")


def clean_text_tokens(raw: str) -> list[str]:
    text = raw.upper()
    text = re.sub(r"\bU\s*/\s*S\b|\bV/S\b|\bVS\.?\b|\bVERSUS\b|\b-VS-\b", " ", text)
    text = re.sub(r"[^A-Z0-9]+", " ", text)
    tokens: list[str] = []
    for tok in text.split():
        if tok in ABBREV_EXPANSIONS:
            tokens.extend(ABBREV_EXPANSIONS[tok])
        elif tok not in STOPWORDS and len(tok) > 1:
            tokens.append(tok)
    return tokens


def split_party_pair(title: str) -> tuple[str, str] | None:
    if not title:
        return None
    parts = re.split(r"\s+(?:versus|vs\.?|v\.|-vs-)\s+", title, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return None
    left, right = parts[0].strip(" ,.;:[]()"), parts[1].strip(" ,.;:[]()")
    if not left or not right:
        return None
    return left, right


def extract_title_from_context(ctx: str, norm: str, orig: str = "") -> str | None:
    if not ctx:
        return None
    flat = re.sub(r"\s+", " ", ctx)
    segment = flat
    for probe in [orig, norm]:
        if not probe:
            continue
        probe_flat = re.sub(r"\s+", " ", probe).strip()
        # Allow optional parens around leading year like (2001) SCC OnLine ...
        probe_pat = re.escape(probe_flat)
        probe_pat = re.sub(r"^(\d{4})\\ ", r"(?:\(\1\)|\1)\\s+", probe_pat)
        m_pos = re.search(rf"(.{{0,240}}?){probe_pat}", flat, flags=re.IGNORECASE)
        if m_pos:
            segment = m_pos.group(1)
            break

    pattern = (
        r"([A-Z][A-Za-z0-9.&,'()/\- ]{2,110}?)"
        r"\s+(?i:vs\.?|v\.|-vs-|versus)\s+"
        r"([A-Z][A-Za-z0-9.&,'()/\- ]{2,110}?)"
        r"(?=\s*(?:\[|\((?!\s*(?:P|I|INDIA|NHAI|ANR|ORS)\s*\))|\d{4}|,|;|$|\.\s|\s+reported\b|\s+AIR\b|\s+SCC\b|\s+ILR\b|\s+LiveLaw\b))"
    )
    matches = list(re.finditer(pattern, segment))
    if not matches:
        return None
    m = matches[-1]
    left = re.sub(
        r"^.*\b(?:in|case of|judgment in|judgement in|decision in|Hon'ble Apex Court in|Hon'ble Supreme Court in|Supreme Court in|this Court in|note \d+|•)\s+",
        "",
        m.group(1),
        flags=re.IGNORECASE,
    )
    # Remove leading footnote numbers like "13 Green Infra..."
    left = re.sub(r"^(?:.*?\b\d{1,3}\s+)(?=[A-Z])", "", left)
    left = left.strip(" ,.;:[](1234567890")
    right = m.group(2).strip(" ,.;:[")
    if right.endswith("("):
        right = right[:-1].strip()
    if len(left) >= 3 and len(right) >= 3:
        return f"{left} v. {right}"
    return None


def extract_scr_from_context(ctx: str) -> list[str]:
    if not ctx:
        return []
    flat = re.sub(r"\s+", " ", ctx)
    out = []
    for m in re.finditer(r"(\d{4})\s+(Supp\.?\s*)?\(?(\d+)\)?\s*S\.?C\.?R\.?\s*(\d+)", flat, flags=re.IGNORECASE):
        yr, supp, vol, pg = m.group(1), m.group(2), m.group(3), m.group(4)
        if supp:
            out.append(f"[{yr}] SUPP. {vol} S.C.R. {pg}")
        else:
            out.append(f"[{yr}] {vol} S.C.R. {pg}")
    return out


def extract_case_number_from_context_or_norm(norm: str, ctx: str) -> tuple[str, str] | None:
    # Check normalized citation directly for HC case numbers like "O.M.P. (MISC.)(COMM.) 416/2023"
    m = re.search(r"([A-Z.\s()/-]+?)\s*(\d+)\s*/\s*(\d{4})", norm)
    if m and not norm.startswith("("):
        return re.sub(r"[^A-Z0-9]+", "", m.group(1)).upper(), f"{m.group(2)}/{m.group(3)}"
    # Check context for explicit AP / OMP / ARB numbers tied to citation
    if ctx:
        flat = re.sub(r"\s+", " ", ctx)
        m2 = re.search(r"\bA\.?P\.?\s*(?:No\.?)?\s*(\d+)\s+of\s+(\d{4})\b", flat, flags=re.IGNORECASE)
        if m2 and ("Cal" in norm or "Sirpur" in norm):
            return "AP", f"{m2.group(1)}/{m2.group(2)}"
    return None


def infer_court_and_year(norm: str, ctype: str, occs: list[dict[str, Any]]) -> tuple[str, int | None]:
    yr_m = re.search(r"\b(19\d{2}|20\d{2})\b", norm)
    year = int(yr_m.group(1)) if yr_m else None

    if "Del" in norm or "(Del)" in norm or "O.M.P." in norm or "ARB." in norm:
        return "HC_DEL", year
    if "Cal" in norm or "Sirpur Paper Mills" in norm or "Hindusthan Bank" in norm:
        return "HC_CAL", year
    if "Bom" in norm or "Bombay" in norm:
        return "HC_BOM", year
    if ctype in {"scc", "scc_supp", "air", "livelaw", "scr"} or "SCC OnLine SC" in norm:
        return "SC", year

    # Check context for explicit clues when citation_type == case_title_only
    ctx_all = " ".join((o.get("context_excerpt") or "") for o in occs)
    if "Bombay High Court" in ctx_all:
        return "HC_BOM", year
    if "Calcutta High Court" in ctx_all:
        return "HC_CAL", year
    if "Tahal Consulting" in norm:
        return "HC_DEL", 2023
    if "Simplex Concrete" in norm:
        return "HC_DEL", None
    if "Supreme Court" in ctx_all or ctype == "case_title_only":
        return "SC_OR_HC", year
    return "UNKNOWN", year


def normalize_hc_title_parties(hc_title: str) -> tuple[str, str] | None:
    # HC title format: "<CASE_TYPE>/<NUM>/<YEAR> of <PET> Vs <RESP>"
    m = re.search(r"\s+of\s+(.+?)\s+Vs\.?\s+(.+)$", hc_title, flags=re.IGNORECASE)
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip()


def party_side_score(query_side: str, cand_side: str) -> tuple[bool, float]:
    q_toks = set(clean_text_tokens(query_side))
    c_toks = set(clean_text_tokens(cand_side))
    if not q_toks or not c_toks:
        return False, 0.0
    q_dist = q_toks - GENERIC_PARTIES
    if q_dist:
        matched_dist = 0
        for qt in q_dist:
            if qt in c_toks:
                matched_dist += 1
            elif len(qt) >= 7:
                # Strict fuzzy spelling tolerance only for long corporate/person names (e.g. GHANSHYAM/GHANASHYAM, PHARAMCEUTICAL/PHARMACEUTICAL)
                for ct in c_toks:
                    if len(ct) >= 7 and qt[0] == ct[0] and qt[-1] == ct[-1] and abs(len(qt) - len(ct)) <= 2:
                        if difflib.SequenceMatcher(None, qt, ct).ratio() >= 0.85:
                            matched_dist += 1
                            break
        if matched_dist == 0:
            return False, 0.0
        # Require at least ceil(0.6 * len) AND when query has >=2 distinctive tokens, reject single-token partial match
        req = 1 if len(q_dist) == 1 else max(2, int(len(q_dist) * 0.6 + 0.5))
        if matched_dist < min(req, len(q_dist)):
            return False, 0.0
        # Ensure multi-token non-generic party doesn't match just one state/city token
        if len(q_toks) >= 3 and len(q_toks & c_toks) < 2 and matched_dist == 0:
            return False, 0.0
        overlap = len(q_toks & c_toks) / max(len(q_toks), 1)
        return True, matched_dist / len(q_dist) + 0.1 * overlap
    # Pure generic party like "UNION OF INDIA" or "STATE OF MAHARASHTRA"
    common = q_toks & c_toks
    if q_toks <= c_toks:
        return True, len(common) / max(len(q_toks), 1)
    return False, 0.0


def match_party_pair_row(
    query_pair: tuple[str, str],
    cand_pet: str,
    cand_resp: str,
) -> tuple[bool, bool, float]:
    q_left, q_right = query_pair
    ok_fwd_l, s_fl = party_side_score(q_left, cand_pet)
    ok_fwd_r, s_fr = party_side_score(q_right, cand_resp)
    if ok_fwd_l and ok_fwd_r:
        return True, True, s_fl + s_fr
    ok_rev_l, s_rl = party_side_score(q_left, cand_resp)
    ok_rev_r, s_rr = party_side_score(q_right, cand_pet)
    if ok_rev_l and ok_rev_r:
        return True, False, s_rl + s_rr
    return False, False, 0.0


def parse_decision_year(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    m = re.search(r"(\d{4})", s)
    if m:
        return int(m.group(1))
    return None


def parse_decision_month(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    # SC format dd-mm-yyyy or HC yyyy-mm-dd
    m1 = re.match(r"(\d{2})-(\d{2})-(\d{4})", s)
    if m1:
        return int(m1.group(2))
    m2 = re.match(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m2:
        return int(m2.group(2))
    return None


def load_metadata_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    sc_frames = []
    for p in sorted(SC_META_DIR.glob("year=*/metadata.parquet")):
        df = pd.read_parquet(p)
        df["parquet_year"] = int(p.parent.name.replace("year=", ""))
        df["metadata_file"] = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
        sc_frames.append(df)
    sc_df = pd.concat(sc_frames, ignore_index=True) if sc_frames else pd.DataFrame()
    if not sc_df.empty:
        sc_df = sc_df[sc_df["available_languages"].fillna("").str.contains("ENG", regex=False)].copy()
        sc_df["dec_year"] = sc_df["decision_date"].apply(parse_decision_year)
        sc_df["dec_month"] = sc_df["decision_date"].apply(parse_decision_month)
        sc_df["scr_norm"] = sc_df["citation"].fillna("").str.upper().str.replace(r"\s+", " ", regex=True).str.strip()

    hc_frames = []
    for p in sorted(HC_META_DIR.glob("year=*/court=*/bench=*/metadata.parquet")):
        df = pd.read_parquet(p)
        parts = p.parts
        df["parquet_year"] = int([x for x in parts if x.startswith("year=")][0].replace("year=", ""))
        df["parquet_court"] = [x for x in parts if x.startswith("court=")][0].replace("court=", "")
        df["parquet_bench"] = [x for x in parts if x.startswith("bench=")][0].replace("bench=", "")
        df["metadata_file"] = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
        hc_frames.append(df)
    hc_df = pd.concat(hc_frames, ignore_index=True) if hc_frames else pd.DataFrame()
    if not hc_df.empty:
        hc_df["dec_year"] = hc_df["decision_date"].apply(parse_decision_year)
    return sc_df, hc_df


def s3_object_exists(s3_uri: str) -> bool:
    proc = subprocess.run(
        [str(AWS_CLI), "s3", "ls", s3_uri, "--no-sign-request"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return False
    basename = s3_uri.rsplit("/", 1)[-1]
    return basename in proc.stdout


def extract_candidate_party_titles(norm: str, occs: list[dict[str, Any]]) -> list[str]:
    """Return unique party-pair title candidates ordered from explicit DB/norm title to context clauses."""
    candidates: list[str] = []
    # 1. Explicit normalized title:... citation string (never override with adjacent context cases)
    if norm.startswith("title:"):
        raw = norm[len("title:"):].strip()
        if split_party_pair(raw):
            candidates.append(raw)
    # 2. DB cited_case_title values sorted longest-first
    titles = sorted(
        {o["cited_case_title"] for o in occs if o.get("cited_case_title") and split_party_pair(o["cited_case_title"])},
        key=len,
        reverse=True,
    )
    for t in titles:
        if t not in candidates:
            candidates.append(t)
    # 3. Context clauses explicitly preceding this citation across ALL occurrences
    for o in occs:
        t = extract_title_from_context(
            o.get("context_excerpt") or "",
            norm,
            o.get("original_citation_text") or "",
        )
        if t and split_party_pair(t) and t not in candidates:
            candidates.append(t)
    return candidates


def match_all_references(
    grouped: dict[str, list[dict[str, Any]]],
    sc_df: pd.DataFrame,
    hc_df: pd.DataFrame,
    existing_basenames: set[str],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    for norm, occs in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ctype = occs[0]["citation_type"]
        orig_sample = occs[0]["original_citation_text"]
        court_hint, year_hint = infer_court_and_year(norm, ctype, occs)
        cand_titles = extract_candidate_party_titles(norm, occs)
        party_title = cand_titles[0] if cand_titles else ""
        cand_pairs = [(t, split_party_pair(t)) for t in cand_titles if split_party_pair(t)]
        party_pair = cand_pairs[0][1] if cand_pairs else None

        # Pre-check colonial pre-1950 cases not present in AWS SC/eCourts HC archives
        if year_hint is not None and year_hint < 1950:
            results.append({
                "normalized_citation": norm,
                "original_citation_text": orig_sample,
                "occurrence_count": len(occs),
                "citation_type": ctype,
                "extracted_case_title": party_title or "",
                "inferred_court": court_hint,
                "inferred_year": year_hint,
                "match_status": "unmatched",
                "match_method": "none",
                "match_confidence": "high_negative",
                "reason": "Pre-1950 colonial High Court decision absent from AWS eCourts/SC archives",
                "source_dataset": "",
                "matched_title": "",
                "matched_court": "",
                "decision_date": "",
                "case_number": "",
                "citation_identifier": "",
                "metadata_source_file": "",
                "s3_object_uri": "",
                "local_filename": "",
            })
            continue

        # 1. Exact SCR reporter or INSC neutral citation match in Supreme Court
        sc_match_rows = pd.DataFrame()
        match_method = ""
        match_confidence = ""

        scr_candidates: list[str] = []
        for o in occs:
            scr_candidates.extend(extract_scr_from_context(o.get("context_excerpt") or ""))
        if ctype == "scr":
            scr_candidates.append(norm.upper())

        if scr_candidates and not sc_df.empty:
            for scr_str in scr_candidates:
                hit = sc_df[sc_df["scr_norm"] == scr_str.upper()]
                if len(hit) == 1:
                    sc_match_rows = hit
                    match_method = "exact_reporter_scr"
                    match_confidence = "exact"
                    break

        # 2. Exact Case Number + Court + Year (especially HC)
        if sc_match_rows.empty:
            cnum = None
            for o in occs:
                cnum = extract_case_number_from_context_or_norm(norm, o.get("context_excerpt") or "")
                if cnum:
                    break
            if cnum and not hc_df.empty and court_hint in {"HC_DEL", "HC_CAL", "HC_BOM"}:
                prefix_code, num_yr = cnum
                court_code = {"HC_DEL": "7_26", "HC_CAL": "19_16", "HC_BOM": "27_1"}[court_hint]
                sub = hc_df[hc_df["parquet_court"] == court_code]
                cand_hc = sub[sub["title"].fillna("").str.upper().str.contains(num_yr, regex=False)]
                # Filter by exact case-type prefix + number
                filtered_idxs = []
                for idx, row in cand_hc.iterrows():
                    t_up = str(row["title"]).upper()
                    head = t_up.split(" OF ", 1)[0]
                    head_clean = re.sub(r"[^A-Z0-9]+", "", head)
                    target_clean = re.sub(r"[^A-Z0-9]+", "", f"{prefix_code}{num_yr}")
                    if target_clean in head_clean:
                        # If party_pair also known, verify party overlap
                        if party_pair:
                            hp = normalize_hc_title_parties(str(row["title"]))
                            if hp:
                                ok, _, _ = match_party_pair_row(party_pair, hp[0], hp[1])
                                if not ok:
                                    continue
                        filtered_idxs.append(idx)
                cand_hc = cand_hc.loc[filtered_idxs]
                if len(cand_hc) == 1:
                    r = cand_hc.iloc[0]
                    pdf_name = Path(str(r["pdf_link"])).name
                    s3_uri = f"s3://{HC_BUCKET}/data/pdf/year={r['parquet_year']}/court={r['parquet_court']}/bench={r['parquet_bench']}/{pdf_name}"
                    results.append({
                        "normalized_citation": norm,
                        "original_citation_text": orig_sample,
                        "occurrence_count": len(occs),
                        "citation_type": ctype,
                        "extracted_case_title": party_title or "",
                        "inferred_court": court_hint,
                        "inferred_year": year_hint or "",
                        "match_status": "exact",
                        "match_method": "exact_case_number_court_year",
                        "match_confidence": "exact",
                        "reason": "Matched exact case number + court in HC metadata",
                        "source_dataset": "indian-high-court-judgments",
                        "matched_title": str(r["title"]),
                        "matched_court": COURT_CODE_MAP.get(r["parquet_court"], str(r["court"])),
                        "decision_date": str(r["decision_date"])[:10],
                        "case_number": str(r["title"]).split(" of ", 1)[0],
                        "citation_identifier": norm,
                        "metadata_source_file": r["metadata_file"],
                        "s3_object_uri": s3_uri,
                        "local_filename": f"{r['parquet_year']}_{r['parquet_bench']}_{pdf_name}",
                    })
                    continue

        # Already exact SC SCR hit?
        if len(sc_match_rows) == 1:
            r = sc_match_rows.iloc[0]
            pdf_name = f"{r['path']}_EN.pdf"
            s3_uri = f"s3://{SC_BUCKET}/data/pdf/year={r['parquet_year']}/english/{pdf_name}"
            results.append({
                "normalized_citation": norm,
                "original_citation_text": orig_sample,
                "occurrence_count": len(occs),
                "citation_type": ctype,
                "extracted_case_title": party_title or "",
                "inferred_court": "SC",
                "inferred_year": year_hint or "",
                "match_status": "exact",
                "match_method": match_method,
                "match_confidence": match_confidence,
                "reason": "Matched exact S.C.R. reporter citation in SC metadata",
                "source_dataset": "indian-supreme-court-judgments",
                "matched_title": str(r["title"]),
                "matched_court": "Supreme Court of India",
                "decision_date": str(r["decision_date"]),
                "case_number": str(r["case_id"]),
                "citation_identifier": str(r["citation"]),
                "metadata_source_file": r["metadata_file"],
                "s3_object_uri": s3_uri,
                "local_filename": f"SC_{r['parquet_year']}_{pdf_name}",
            })
            continue

        # 3. Party-pair + court + year matching
        if not party_pair:
            results.append({
                "normalized_citation": norm,
                "original_citation_text": orig_sample,
                "occurrence_count": len(occs),
                "citation_type": ctype,
                "extracted_case_title": "",
                "inferred_court": court_hint,
                "inferred_year": year_hint or "",
                "match_status": "unmatched",
                "match_method": "none",
                "match_confidence": "unmatched",
                "reason": "No party title or neutral/SCR/case-number identifier available for metadata matching",
                "source_dataset": "",
                "matched_title": "",
                "matched_court": "",
                "decision_date": "",
                "case_number": "",
                "citation_identifier": "",
                "metadata_source_file": "",
                "s3_object_uri": "",
                "local_filename": "",
            })
            continue

        # Try HC matching if HC inferred
        norm_l = norm.lower()
        if court_hint in {"HC_DEL", "HC_CAL", "HC_BOM"} or (court_hint == "SC_OR_HC" and ("tahal" in norm_l or "sirpur" in norm_l or "hindusthan bank" in norm_l)):
            target_court = {
                "HC_DEL": "7_26",
                "HC_CAL": "19_16",
                "HC_BOM": "27_1",
            }.get(court_hint)
            if not target_court:
                if "tahal" in norm_l:
                    target_court = "7_26"
                elif "sirpur" in norm_l or "hindusthan" in norm_l:
                    target_court = "19_16"

            if target_court and not hc_df.empty:
                sub = hc_df[hc_df["parquet_court"] == target_court]
                if year_hint is not None:
                    sub = sub[sub["parquet_year"].isin([year_hint, year_hint - 1])]
                matched_hc_block = False
                for active_title, active_pair in cand_pairs:
                    assert active_pair is not None
                    q_toks = [t for t in clean_text_tokens(active_pair[0]) if t not in GENERIC_PARTIES] + [
                        t for t in clean_text_tokens(active_pair[1]) if t not in GENERIC_PARTIES
                    ]
                    sub_q = sub
                    if q_toks:
                        anchor = max(q_toks, key=len)[:4]
                        sub_q = sub_q[sub_q["title"].fillna("").str.upper().str.contains(anchor, regex=False)]
                    cands = []
                    for idx, r in sub_q.iterrows():
                        hp = normalize_hc_title_parties(str(r["title"]))
                        if not hp:
                            continue
                        ok, fwd, score = match_party_pair_row(active_pair, hp[0], hp[1])
                        if ok:
                            cands.append((idx, fwd, score, r))
                    if not cands:
                        continue

                    # Prefer same year, then petitioner-first match
                    if len(cands) > 1 and year_hint is not None:
                        same_yr = [c for c in cands if c[3]["parquet_year"] == year_hint]
                        if same_yr:
                            cands = same_yr
                    if len(cands) > 1:
                        fwd_only = [c for c in cands if c[1]]
                        if len(fwd_only) == 1:
                            cands = fwd_only
                    if len(cands) > 1:
                        # Prefer strict 100% query-token subset match on both parties (e.g. GREEN INFRA WIND ENERGY vs SOLUTIONS)
                        exact_tok_cands = []
                        for c in cands:
                            hp = normalize_hc_title_parties(str(c[3]["title"]))
                            if hp:
                                q0, q1 = set(clean_text_tokens(active_pair[0])), set(clean_text_tokens(active_pair[1]))
                                c0, c1 = set(clean_text_tokens(hp[0])), set(clean_text_tokens(hp[1]))
                                if q0 <= c0 and q1 <= c1:
                                    exact_tok_cands.append(c)
                        if len(exact_tok_cands) == 1:
                            cands = exact_tok_cands

                    if len(cands) == 1:
                        _, fwd, _, r = cands[0]
                        pdf_name = Path(str(r["pdf_link"])).name
                        s3_uri = f"s3://{HC_BUCKET}/data/pdf/year={r['parquet_year']}/court={r['parquet_court']}/bench={r['parquet_bench']}/{pdf_name}"
                        if any(pdf_name in ex for ex in existing_basenames):
                            status, reason = "unmatched", "Already exists in original 30-document corpus"
                        else:
                            status, reason = "strong", "Unique HC case-title + court match in HC Parquet"
                        results.append({
                            "normalized_citation": norm,
                            "original_citation_text": orig_sample,
                            "occurrence_count": len(occs),
                            "citation_type": ctype,
                            "extracted_case_title": active_title,
                            "inferred_court": court_hint,
                            "inferred_year": year_hint or int(r["parquet_year"]),
                            "match_status": status,
                            "match_method": "strong_case_title_court_year" if year_hint else "strong_unique_hc_title_corpus",
                            "match_confidence": "strong" if fwd else "strong_reversed_parties",
                            "reason": reason,
                            "source_dataset": "indian-high-court-judgments",
                            "matched_title": str(r["title"]),
                            "matched_court": COURT_CODE_MAP.get(r["parquet_court"], str(r["court"])),
                            "decision_date": str(r["decision_date"])[:10],
                            "case_number": str(r["title"]).split(" of ", 1)[0],
                            "citation_identifier": norm,
                            "metadata_source_file": r["metadata_file"],
                            "s3_object_uri": s3_uri,
                            "local_filename": f"{r['parquet_year']}_{r['parquet_bench']}_{pdf_name}",
                        })
                        matched_hc_block = True
                        break
                    elif len(cands) > 1:
                        cand_summary = "; ".join(f"{c[3]['decision_date']} {c[3]['title']}" for c in cands[:4])
                        results.append({
                            "normalized_citation": norm,
                            "original_citation_text": orig_sample,
                            "occurrence_count": len(occs),
                            "citation_type": ctype,
                            "extracted_case_title": active_title,
                            "inferred_court": court_hint,
                            "inferred_year": year_hint or "",
                            "match_status": "ambiguous",
                            "match_method": "multiple_hc_candidates",
                            "match_confidence": "ambiguous",
                            "reason": f"{len(cands)} indistinguishable HC orders match party pair ({cand_summary})",
                            "source_dataset": "indian-high-court-judgments",
                            "matched_title": "",
                            "matched_court": "",
                            "decision_date": "",
                            "case_number": "",
                            "citation_identifier": "",
                            "metadata_source_file": "",
                            "s3_object_uri": "",
                            "local_filename": "",
                        })
                        matched_hc_block = True
                        break
                if matched_hc_block:
                    continue

        # Try SC matching
        if court_hint in {"SC", "SC_OR_HC"} and not sc_df.empty:
            sub = sc_df
            if year_hint is not None:
                allowed_years = {year_hint, year_hint - 1}
                sub = sub[sub["parquet_year"].isin(allowed_years) | sub["dec_year"].isin(allowed_years)]

            matched_sc_block = False
            for active_title, active_pair in cand_pairs:
                assert active_pair is not None
                q_toks = [t for t in clean_text_tokens(active_pair[0]) if t not in GENERIC_PARTIES] + [
                    t for t in clean_text_tokens(active_pair[1]) if t not in GENERIC_PARTIES
                ]
                sub_q = sub
                if q_toks:
                    anchor = max(q_toks, key=len)[:4]
                    sub_q = sub_q[sub_q["title"].fillna("").str.upper().str.contains(anchor, regex=False)]

                raw_cands = []
                for idx, r in sub_q.iterrows():
                    ok, fwd, score = match_party_pair_row(
                        active_pair,
                        str(r.get("petitioner") or r["title"]),
                        str(r.get("respondent") or r["title"]),
                    )
                    if ok:
                        raw_cands.append((idx, fwd, score, r))
                if not raw_cands:
                    continue

                # Deduplicate identical judgments indexed across overlapping year partitions (e.g. 1974 INSC 173 in year=1974 & year=1975)
                dedup: dict[str, tuple[Any, bool, float, Any]] = {}
                for item_c in raw_cands:
                    key_c = f"{item_c[3]['case_id']}|{item_c[3]['path']}"
                    if key_c not in dedup:
                        dedup[key_c] = item_c
                    else:
                        # Prefer partition whose year matches path prefix (e.g. path=1975_... -> parquet_year=1975)
                        p_str = str(item_c[3]["path"])
                        if p_str.startswith(str(item_c[3]["parquet_year"])) or f"_{item_c[3]['parquet_year']}_" in p_str:
                            dedup[key_c] = item_c
                cands = list(dedup.values())

                # Deterministic disambiguation when SCC citation is year Y Vol 1-2
                if len(cands) > 1 and ctype in {"scc", "scc_supp", "air"} and year_hint is not None:
                    vol_m = re.match(r"\((\d{4})\)\s+(\d+)\s+SCC", norm)
                    if vol_m and int(vol_m.group(2)) <= 2:
                        earlier = [
                            c for c in cands
                            if (c[3]["dec_year"] == year_hint - 1)
                            or (c[3]["dec_year"] == year_hint and (c[3]["dec_month"] or 12) <= 2)
                        ]
                        if len(earlier) == 1:
                            cands = earlier

                if len(cands) == 1:
                    _, fwd, _, r = cands[0]
                    pdf_name = f"{r['path']}_EN.pdf"
                    s3_uri = f"s3://{SC_BUCKET}/data/pdf/year={r['parquet_year']}/english/{pdf_name}"
                    results.append({
                        "normalized_citation": norm,
                        "original_citation_text": orig_sample,
                        "occurrence_count": len(occs),
                        "citation_type": ctype,
                        "extracted_case_title": active_title,
                        "inferred_court": "SC",
                        "inferred_year": year_hint or int(r["dec_year"] or r["parquet_year"]),
                        "match_status": "strong",
                        "match_method": "strong_case_title_court_year" if year_hint else "strong_unique_sc_title_corpus",
                        "match_confidence": "strong" if fwd else "strong_reversed_parties",
                        "reason": "Unique petitioner + respondent match in SC Parquet metadata",
                        "source_dataset": "indian-supreme-court-judgments",
                        "matched_title": str(r["title"]),
                        "matched_court": "Supreme Court of India",
                        "decision_date": str(r["decision_date"]),
                        "case_number": str(r["case_id"]),
                        "citation_identifier": str(r["citation"]),
                        "metadata_source_file": r["metadata_file"],
                        "s3_object_uri": s3_uri,
                        "local_filename": f"SC_{r['parquet_year']}_{pdf_name}",
                    })
                    matched_sc_block = True
                    break
                elif len(cands) > 1:
                    cand_summary = "; ".join(f"{c[3]['decision_date']} {c[3]['case_id']} {c[3]['title']}" for c in cands[:4])
                    results.append({
                        "normalized_citation": norm,
                        "original_citation_text": orig_sample,
                        "occurrence_count": len(occs),
                        "citation_type": ctype,
                        "extracted_case_title": active_title,
                        "inferred_court": "SC",
                        "inferred_year": year_hint or "",
                        "match_status": "ambiguous",
                        "match_method": "multiple_sc_candidates",
                        "match_confidence": "ambiguous",
                        "reason": f"{len(cands)} SC judgments match party pair ({cand_summary})",
                        "source_dataset": "indian-supreme-court-judgments",
                        "matched_title": "",
                        "matched_court": "",
                        "decision_date": "",
                        "case_number": "",
                        "citation_identifier": "",
                        "metadata_source_file": "",
                        "s3_object_uri": "",
                        "local_filename": "",
                    })
                    matched_sc_block = True
                    break
            if matched_sc_block:
                continue

        # Otherwise unmatched
        results.append({
            "normalized_citation": norm,
            "original_citation_text": orig_sample,
            "occurrence_count": len(occs),
            "citation_type": ctype,
            "extracted_case_title": party_title or "",
            "inferred_court": court_hint,
            "inferred_year": year_hint or "",
            "match_status": "unmatched",
            "match_method": "none",
            "match_confidence": "unmatched",
            "reason": "No matching English judgment record found in targeted SC/HC Parquet metadata",
            "source_dataset": "",
            "matched_title": "",
            "matched_court": "",
            "decision_date": "",
            "case_number": "",
            "citation_identifier": "",
            "metadata_source_file": "",
            "s3_object_uri": "",
            "local_filename": "",
        })

    return results


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_pdf(path: Path, expected_title: str) -> tuple[bool, int, str]:
    if not path.exists() or path.stat().st_size == 0:
        return False, 0, "Missing or empty file"
    try:
        doc = pymupdf.open(path)
        page_count = doc.page_count
        if page_count == 0:
            doc.close()
            return False, 0, "Zero pages"
        sample_text = ""
        for pno in range(min(3, page_count)):
            sample_text += " " + doc[pno].get_text("text")
        doc.close()
    except Exception as exc:
        return False, 0, f"PyMuPDF open error: {exc}"

    sample_upper = re.sub(r"\s+", " ", sample_text).upper()
    if len(sample_upper.strip()) < 30:
        return True, page_count, "Readable PDF (low/scanned extractable text on first 3 pages)"

    # Check broad overlap with expected party tokens
    hp = normalize_hc_title_parties(expected_title)
    if hp:
        toks = set(clean_text_tokens(hp[0]) + clean_text_tokens(hp[1])) - GENERIC_PARTIES
    else:
        toks = set(clean_text_tokens(expected_title)) - GENERIC_PARTIES
    overlap = [t for t in toks if t in sample_upper]
    if toks and not overlap:
        return True, page_count, "Readable PDF (party token mismatch check: verify manually)"
    return True, page_count, f"Validated ({page_count} pages, matched tokens: {', '.join(sorted(overlap)[:4])})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Match and acquire verified NyayaKhoj precedent PDFs.")
    parser.add_argument("--match-only", action="store_true", help="Run metadata matching and verify S3 existence without downloading PDFs.")
    parser.add_argument("--citations-json", type=Path, help="Optional cached DB citations JSON instead of querying PostgreSQL.")
    parser.add_argument("--max-downloads", type=int, default=MAX_DOWNLOAD_CAP, help="Maximum unique precedent PDFs to download.")
    args = parser.parse_args()

    setup_logging()
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    SC_PDF_DIR.mkdir(parents=True, exist_ok=True)
    HC_PDF_DIR.mkdir(parents=True, exist_ok=True)

    if args.citations_json:
        rows = json.loads(args.citations_json.read_text(encoding="utf-8"))
    else:
        logger.info("Reading extracted_citations from PostgreSQL...")
        rows = load_citations_from_db()

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[r["normalized_citation"]].append(r)

    logger.info("Loaded %d citation occurrences (%d unique normalized citations).", len(rows), len(grouped))
    existing_basenames = {p.name for p in EXISTING_30_DIR.glob("*.pdf")}
    sc_df, hc_df = load_metadata_tables()
    logger.info("Loaded %d English SC metadata rows and %d HC metadata rows.", len(sc_df), len(hc_df))

    match_rows = match_all_references(grouped, sc_df, hc_df, existing_basenames)

    # Write citation_match_report.csv
    match_csv = MANIFEST_DIR / "citation_match_report.csv"
    match_fields = [
        "normalized_citation",
        "original_citation_text",
        "occurrence_count",
        "citation_type",
        "extracted_case_title",
        "inferred_court",
        "inferred_year",
        "match_status",
        "match_method",
        "match_confidence",
        "reason",
        "source_dataset",
        "matched_title",
        "matched_court",
        "decision_date",
        "case_number",
        "citation_identifier",
        "metadata_source_file",
        "s3_object_uri",
        "local_filename",
    ]
    with match_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=match_fields)
        writer.writeheader()
        writer.writerows(match_rows)
    logger.info("Wrote match report: %s", match_csv)

    # Deduplicate selected PDFs by s3_object_uri, keeping highest occurrence priority
    unique_targets: dict[str, dict[str, Any]] = {}
    for m in match_rows:
        if m["match_status"] not in {"exact", "strong"}:
            continue
        uri = m["s3_object_uri"]
        if uri not in unique_targets:
            unique_targets[uri] = {
                **m,
                "matched_citations_list": [m["normalized_citation"]],
                "total_occurrence_weight": int(m["occurrence_count"]),
            }
        else:
            unique_targets[uri]["matched_citations_list"].append(m["normalized_citation"])
            unique_targets[uri]["total_occurrence_weight"] += int(m["occurrence_count"])

    selected = sorted(
        unique_targets.values(),
        key=lambda x: (-x["total_occurrence_weight"], 0 if x["match_status"] == "exact" else 1, x["local_filename"]),
    )[: args.max_downloads]

    status_counts = defaultdict(int)
    for m in match_rows:
        status_counts[m["match_status"]] += 1
    logger.info("Match summary (77 refs): %s | Unique downloadable targets: %d", dict(status_counts), len(selected))

    if args.match_only:
        logger.info("Match-only mode: verifying S3 existence for %d selected targets (parallel)...", len(selected))
        missing = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            checks = list(pool.map(lambda it: (it, s3_object_exists(it["s3_object_uri"])), selected))
        for item, exists in checks:
            logger.info("[%s] %s -> %s", "OK" if exists else "MISSING", item["local_filename"], item["s3_object_uri"])
            if not exists:
                missing += 1
        logger.info("S3 preflight complete: %d verified, %d missing.", len(selected) - missing, missing)
        return

    # Download & validate selected PDFs cleanly with bounded concurrency
    def process_item(idx_item: tuple[int, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, str] | None, str]:
        idx, item = idx_item
        target_dir = SC_PDF_DIR if item["source_dataset"] == "indian-supreme-court-judgments" else HC_PDF_DIR
        dest_path = target_dir / item["local_filename"]
        matched_cits_str = " ; ".join(item["matched_citations_list"])

        dl_status = ""
        if dest_path.exists() and dest_path.stat().st_size > 0:
            ok_pre, _, _ = validate_pdf(dest_path, item["matched_title"])
            if ok_pre:
                dl_status = "skipped_existing_valid"

        if not dl_status:
            if not s3_object_exists(item["s3_object_uri"]):
                dl_status = "failed_s3_missing"
                logger.error("[%d/%d] S3 missing: %s", idx, len(selected), item["s3_object_uri"])
            else:
                logger.info("[%d/%d] Downloading %s ...", idx, len(selected), item["local_filename"])
                proc = subprocess.run(
                    [str(AWS_CLI), "s3", "cp", item["s3_object_uri"], str(dest_path), "--no-sign-request"],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode == 0 and dest_path.exists():
                    dl_status = "downloaded"
                else:
                    dl_status = f"failed_download_exit_{proc.returncode}"
                    logger.error("[%d/%d] Download failed: %s", idx, len(selected), proc.stderr.strip())

        val_fail = None
        if dest_path.exists():
            fsize = dest_path.stat().st_size
            fhash = sha256_file(dest_path)
            val_ok, pages, val_msg = validate_pdf(dest_path, item["matched_title"])
            if not val_ok:
                val_fail = {"filename": item["local_filename"], "error": val_msg}
                dl_status = f"{dl_status}_invalid_pdf"
        else:
            fsize = 0
            fhash = ""
            pages = 0
            val_msg = "File not present"
            val_fail = {"filename": item["local_filename"], "error": val_msg}

        row = {
            "Local filename": item["local_filename"],
            "Source dataset": item["source_dataset"],
            "Original source object path": item["s3_object_uri"],
            "Court": item["matched_court"],
            "Case title": item["matched_title"],
            "Case number": item["case_number"],
            "Decision date": item["decision_date"],
            "Citation": item["citation_identifier"],
            "Matched original citation": matched_cits_str,
            "Match confidence": item["match_confidence"],
            "Download status": dl_status,
            "File size": fsize,
            "SHA-256 hash": fhash,
            "Page count": pages,
            "Validation note": val_msg,
            "Citation occurrences": item["total_occurrence_weight"],
        }
        return row, val_fail, dl_status

    manifest_rows = []
    val_failures = []
    downloaded_count = 0
    skipped_existing = 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(process_item, enumerate(selected, 1)))
    for row, vfail, st in outcomes:
        manifest_rows.append(row)
        if vfail:
            val_failures.append(vfail)
        if st == "downloaded":
            downloaded_count += 1
        elif st == "skipped_existing_valid":
            skipped_existing += 1

    manifest_csv = MANIFEST_DIR / "precedent_download_manifest.csv"
    manifest_fields = [
        "Local filename",
        "Source dataset",
        "Original source object path",
        "Court",
        "Case title",
        "Case number",
        "Decision date",
        "Citation",
        "Matched original citation",
        "Match confidence",
        "Download status",
        "File size",
        "SHA-256 hash",
        "Page count",
        "Validation note",
        "Citation occurrences",
    ]
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sc_metadata_files": len(list(SC_META_DIR.glob("year=*/metadata.parquet"))),
        "hc_metadata_partitions": len(list(HC_META_DIR.glob("year=*/court=*/bench=*/metadata.parquet"))),
        "unique_references_searched": len(grouped),
        "total_occurrences": len(rows),
        "match_status_counts": dict(status_counts),
        "selected_unique_pdfs": len(selected),
        "downloaded_new": downloaded_count,
        "skipped_existing_valid": skipped_existing,
        "validation_failures": val_failures,
        "total_downloaded_bytes": sum(int(r["File size"]) for r in manifest_rows),
    }
    summary_json = LOG_DIR / "acquisition_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Finished acquisition. Summary: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
