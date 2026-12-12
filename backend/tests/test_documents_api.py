"""Focused tests for PDF streaming and citation highlight coordinate endpoints."""

from __future__ import annotations

import uuid
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from app.api.deps import get_app_settings
from app.api.v1.documents import get_db_session_factory
from app.core.config import Settings, clear_settings_cache
from app.main import create_app


@dataclass
class _FakeDoc:
    id: uuid.UUID
    original_filename: str
    relative_path: str


@dataclass
class _FakePage:
    page_number: int


@dataclass
class _FakeSpan:
    document_page: _FakePage
    passage_start_char: int
    passage_end_char: int
    page_start_char: int
    page_end_char: int


@dataclass
class _FakePassage:
    id: int
    document_id: uuid.UUID
    content: str
    page_spans: list[_FakeSpan]


def _build_two_page_pdf(pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text(
        (72, 100),
        "Introductory order context.\nUnder Section 34 of the Arbitration Act,\n"
        "the Court examines patent illegality.",
        fontsize=11,
    )
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text(
        (72, 100),
        "Misappreciation of evidence is not a ground\nto set aside an arbitral award.",
        fontsize=11,
    )
    doc.save(pdf_path)
    doc.close()


def _build_blank_image_like_pdf(pdf_path: Path) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    doc.new_page(width=595, height=842)
    doc.save(pdf_path)
    doc.close()


def _setup_test_client(
    monkeypatch,
    *,
    dataset_root: Path,
    docs_by_id: dict[uuid.UUID, _FakeDoc],
    passages_by_id: dict[int, _FakePassage],
) -> TestClient:
    clear_settings_cache()
    settings = Settings(_env_file=None, DATASET_ROOT=dataset_root)

    class _FakeDocRepo:
        def __init__(self, _session) -> None:
            pass

        def get_by_id(self, doc_id: uuid.UUID):
            return docs_by_id.get(doc_id)

    class _FakePassageRepo:
        def __init__(self, _session) -> None:
            pass

        def get_by_ids_with_provenance(self, ids: list[int]):
            return {pid: passages_by_id[pid] for pid in ids if pid in passages_by_id}

    monkeypatch.setattr("app.services.pdf_highlighter.DocumentRepository", _FakeDocRepo)
    monkeypatch.setattr("app.services.pdf_highlighter.PassageRepository", _FakePassageRepo)

    app = create_app()
    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_db_session_factory] = lambda: (lambda: nullcontext(object()))
    return TestClient(app)


def test_pdf_endpoint_rejects_unknown_document_uuid(monkeypatch, tmp_path: Path) -> None:
    client = _setup_test_client(
        monkeypatch,
        dataset_root=tmp_path,
        docs_by_id={},
        passages_by_id={},
    )
    unknown_id = uuid.uuid4()
    resp = client.get(f"/api/v1/documents/{unknown_id}/pdf")
    assert resp.status_code == 404
    assert str(tmp_path) not in resp.text


def test_pdf_endpoint_handles_missing_file_without_exposing_paths(monkeypatch, tmp_path: Path) -> None:
    doc_id = uuid.uuid4()
    client = _setup_test_client(
        monkeypatch,
        dataset_root=tmp_path,
        docs_by_id={
            doc_id: _FakeDoc(
                id=doc_id,
                original_filename="missing.pdf",
                relative_path="judgments/missing.pdf",
            )
        },
        passages_by_id={},
    )
    resp = client.get(f"/api/v1/documents/{doc_id}/pdf")
    assert resp.status_code == 404
    assert str(tmp_path) not in resp.text
    assert "judgments/missing.pdf" not in resp.text


def test_pdf_endpoint_blocks_path_traversal_and_non_pdf(monkeypatch, tmp_path: Path) -> None:
    dataset_root = tmp_path / "Dataset"
    dataset_root.mkdir()
    outside_secret = tmp_path / "secret.pdf"
    _build_two_page_pdf(outside_secret)
    non_pdf = dataset_root / "notes.txt"
    non_pdf.write_text("not a pdf", encoding="utf-8")

    traversal_id = uuid.uuid4()
    non_pdf_id = uuid.uuid4()
    client = _setup_test_client(
        monkeypatch,
        dataset_root=dataset_root,
        docs_by_id={
            traversal_id: _FakeDoc(
                id=traversal_id,
                original_filename="secret.pdf",
                relative_path="../secret.pdf",
            ),
            non_pdf_id: _FakeDoc(
                id=non_pdf_id,
                original_filename="notes.txt",
                relative_path="notes.txt",
            ),
        },
        passages_by_id={},
    )

    resp_traversal = client.get(f"/api/v1/documents/{traversal_id}/pdf")
    assert resp_traversal.status_code == 403
    assert str(tmp_path) not in resp_traversal.text

    resp_non_pdf = client.get(f"/api/v1/documents/{non_pdf_id}/pdf")
    assert resp_non_pdf.status_code == 403


def test_pdf_endpoint_streams_valid_pdf_and_supports_byte_ranges(monkeypatch, tmp_path: Path) -> None:
    dataset_root = tmp_path / "Dataset"
    pdf_path = dataset_root / "judgments" / "2024_dhcdb_sample.pdf"
    _build_two_page_pdf(pdf_path)

    doc_id = uuid.uuid4()
    client = _setup_test_client(
        monkeypatch,
        dataset_root=dataset_root,
        docs_by_id={
            doc_id: _FakeDoc(
                id=doc_id,
                original_filename='case_"quoted"/sample_2024.pdf',
                relative_path="judgments/2024_dhcdb_sample.pdf",
            )
        },
        passages_by_id={},
    )

    resp = client.get(f"/api/v1/documents/{doc_id}/pdf")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/pdf")
    assert resp.headers["content-disposition"] == 'inline; filename="sample_2024.pdf"'
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.content.startswith(b"%PDF-")

    range_resp = client.get(
        f"/api/v1/documents/{doc_id}/pdf",
        headers={"Range": "bytes=0-15"},
    )
    assert range_resp.status_code in (200, 206)
    if range_resp.status_code == 206:
        assert len(range_resp.content) == 16
        assert range_resp.content.startswith(b"%PDF-")


def test_highlights_rejects_passage_from_different_document(monkeypatch, tmp_path: Path) -> None:
    dataset_root = tmp_path / "Dataset"
    _build_two_page_pdf(dataset_root / "judgments" / "doc_a.pdf")

    doc_a = uuid.uuid4()
    doc_b = uuid.uuid4()
    client = _setup_test_client(
        monkeypatch,
        dataset_root=dataset_root,
        docs_by_id={
            doc_a: _FakeDoc(id=doc_a, original_filename="doc_a.pdf", relative_path="judgments/doc_a.pdf"),
            doc_b: _FakeDoc(id=doc_b, original_filename="doc_b.pdf", relative_path="judgments/doc_a.pdf"),
        },
        passages_by_id={
            10: _FakePassage(
                id=10,
                document_id=doc_b,
                content="Under Section 34 of the Arbitration Act",
                page_spans=[_FakeSpan(_FakePage(1), 0, 39, 0, 39)],
            )
        },
    )

    resp = client.get(f"/api/v1/documents/{doc_a}/highlights", params={"passage_id": 10})
    assert resp.status_code == 404


def test_highlights_maps_exact_single_and_multipage_excerpts(monkeypatch, tmp_path: Path) -> None:
    dataset_root = tmp_path / "Dataset"
    _build_two_page_pdf(dataset_root / "judgments" / "case.pdf")

    p1_text = "Under Section 34 of the Arbitration Act,\nthe Court examines patent illegality."
    p2_text = "Misappreciation of evidence is not a ground\nto set aside an arbitral award."
    passage_content = f"{p1_text}\n\n{p2_text}"
    p1_end = len(p1_text)
    p2_start = len(p1_text) + 2

    doc_id = uuid.uuid4()
    client = _setup_test_client(
        monkeypatch,
        dataset_root=dataset_root,
        docs_by_id={
            doc_id: _FakeDoc(id=doc_id, original_filename="case.pdf", relative_path="judgments/case.pdf"),
        },
        passages_by_id={
            27: _FakePassage(
                id=27,
                document_id=doc_id,
                content=passage_content,
                page_spans=[
                    _FakeSpan(_FakePage(1), 0, p1_end, 28, 28 + p1_end),
                    _FakeSpan(_FakePage(2), p2_start, len(passage_content), 0, len(p2_text)),
                ],
            )
        },
    )

    # 1. Excerpt isolated on page 2 should return only target_pages=[2]
    resp_p2 = client.get(
        f"/api/v1/documents/{doc_id}/highlights",
        params={"passage_id": 27, "excerpt": "Misappreciation of evidence is not a ground"},
    )
    assert resp_p2.status_code == 200
    body_p2 = resp_p2.json()
    assert body_p2["mode"] == "excerpt"
    assert body_p2["excerpt_matched_in_passage"] is True
    assert body_p2["target_pages"] == [2]
    assert body_p2["pages"][0]["match_status"] == "matched"
    assert len(body_p2["pages"][0]["rects"]) >= 1
    for rect in body_p2["pages"][0]["rects"]:
        assert 0.0 <= rect["x0"] < rect["x1"] <= 1.0
        assert 0.0 <= rect["y0"] < rect["y1"] <= 1.0

    # 2. Excerpt spanning pages 1 and 2 should return ordered target_pages=[1, 2]
    spanning_excerpt = (
        "the Court examines patent illegality.\n\n"
        "Misappreciation of evidence is not a ground"
    )
    resp_span = client.get(
        f"/api/v1/documents/{doc_id}/highlights",
        params={"passage_id": 27, "excerpt": spanning_excerpt},
    )
    assert resp_span.status_code == 200
    body_span = resp_span.json()
    assert body_span["target_pages"] == [1, 2]
    assert [p["page_number"] for p in body_span["pages"]] == [1, 2]
    assert len(body_span["pages"][0]["rects"]) >= 1
    assert len(body_span["pages"][1]["rects"]) >= 1


def test_highlights_returns_fallback_text_when_pdf_match_fails(monkeypatch, tmp_path: Path) -> None:
    dataset_root = tmp_path / "Dataset"
    _build_blank_image_like_pdf(dataset_root / "judgments" / "blank_ocr.pdf")

    doc_id = uuid.uuid4()
    passage_text = "Unsearchable glyph string from OCR-pending page."
    client = _setup_test_client(
        monkeypatch,
        dataset_root=dataset_root,
        docs_by_id={
            doc_id: _FakeDoc(
                id=doc_id,
                original_filename="blank_ocr.pdf",
                relative_path="judgments/blank_ocr.pdf",
            ),
        },
        passages_by_id={
            99: _FakePassage(
                id=99,
                document_id=doc_id,
                content=passage_text,
                page_spans=[_FakeSpan(_FakePage(1), 0, len(passage_text), 0, len(passage_text))],
            )
        },
    )

    # Case A: Excerpt matches passage text in DB, but PDF has no extractable text layer -> fallback_text
    resp_unsearchable = client.get(
        f"/api/v1/documents/{doc_id}/highlights",
        params={"passage_id": 99, "excerpt": passage_text},
    )
    assert resp_unsearchable.status_code == 200
    body_a = resp_unsearchable.json()
    assert body_a["excerpt_matched_in_passage"] is True
    assert body_a["pages"][0]["rects"] == []
    assert body_a["pages"][0]["match_status"] == "fallback_text"
    assert body_a["pages"][0]["fallback_text"] == passage_text

    # Case B: Fabricated excerpt not present in passage.content -> zero rects, excerpt_not_in_passage
    resp_mismatch = client.get(
        f"/api/v1/documents/{doc_id}/highlights",
        params={"passage_id": 99, "excerpt": "Nonexistent paraphrased quote"},
    )
    assert resp_mismatch.status_code == 200
    body_b = resp_mismatch.json()
    assert body_b["excerpt_matched_in_passage"] is False
    assert body_b["pages"][0]["rects"] == []
    assert body_b["pages"][0]["match_status"] == "excerpt_not_in_passage"
