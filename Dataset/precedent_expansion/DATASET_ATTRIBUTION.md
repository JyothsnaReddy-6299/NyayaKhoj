# Precedent Expansion Dataset Attribution

This directory (`Dataset/precedent_expansion/`) contains targeted metadata Parquet partitions and English precedent judgment/order PDFs acquired specifically to resolve outgoing citations from NyayaKhoj's initial 30-judgment corpus.

All original project files under `Dataset/judgments/selected_2024_2025/`, `Dataset/metadata/`, `AWS dataset/`, and `scripts/` remain untouched and unmodified.

## Official Data Sources & Licenses

1. **Indian Supreme Court Judgments**
   - **Registry:** <https://registry.opendata.aws/indian-supreme-court-judgments/>
   - **S3 Bucket:** `s3://indian-supreme-court-judgments/`
   - **Repository Documentation:** <https://github.com/vanga/indian-supreme-court-judgments>
   - **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
   - **Language Filter:** English (`ENG` / `*_EN.pdf`) only. Regional-language PDFs were excluded.
   - **Scope Accessed:** 33 yearly Parquet metadata partitions (`year=1959`–`2024` as needed for cited years and `Y-1` reporting lag) and 33 targeted English judgment PDFs (`33` unique Supreme Court decisions resolving cited references).

2. **Indian High Court Judgments**
   - **Registry:** <https://registry.opendata.aws/indian-high-court-judgments/>
   - **S3 Bucket:** `s3://indian-high-court-judgments/`
   - **Repository Documentation:** <https://github.com/vanga/indian-high-court-judgments>
   - **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
   - **Scope Accessed:** 15 targeted `(year, court, bench)` Parquet metadata partitions (`High Court of Delhi` `7_26/dhcdb`, `Calcutta High Court` `19_16/calcutta_original_side` & `calcutta_appellate_side`, `High Court of Bombay` `27_1/newos`, `newas`, `newos_spl`) and 10 targeted High Court judgment/order PDFs.

## Acquisition Metadata

- **Access Date:** `2026-12-13` (UTC timestamp recorded in `logs/acquisition_summary.json`)
- **Acquisition Strategy:** Metadata-first filtering via official AWS CLI (`--no-sign-request`). Neither the full Supreme Court archive (~52 GB) nor the full High Court archive (~1.43 TiB) was synchronized.
- **Ambiguity & Unmatched Handling:** Pre-1950 colonial High Court reports (1920, 1931, 1946, 1948), unreported/unindexed short orders absent from the official Parquet partitions, and multi-candidate ambiguous matches (e.g., `2020 SCC OnLine Del 300`) were excluded from automatic download and documented in `manifests/citation_match_report.csv`.
- **Verification:** Every downloaded PDF in `manifests/precedent_download_manifest.csv` was verified for non-zero file size, SHA-256 digest, readable page count via PyMuPDF, and metadata token overlap.
