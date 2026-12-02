import shutil

import numpy as np
from docx import Document

from src.extractors import extract_docx, extract_file, extract_mp4, extract_pdf
from src.indexer import build_index, chunk_records
from src.similarity import analyze_document, compute_risk, mark_templates


class FakeEmbedder:
    def encode(
        self,
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ):
        vocab = [
            "solar",
            "microgrid",
            "vaccine",
            "prompt",
            "instruction",
            "alpha",
            "beta",
            "gamma",
        ]
        rows = []
        for t in texts:
            low = t.lower()
            vec = np.array([float(low.count(w)) for w in vocab], dtype="float32")
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            else:
                vec[0] = 1.0
            rows.append(vec)
        return np.vstack(rows)


def test_degraded_files(tmp_path, monkeypatch):
    status, recs = extract_pdf("sample_submissions/empty.pdf")
    assert status == "EMPTY"
    assert recs == []

    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"not a pdf")
    status, recs = extract_pdf(str(bad))
    assert status == "CORRUPT"

    status, recs = extract_mp4("sample_submissions/silent.mp4", None)
    assert status == "NO_AUDIO"
    assert recs == []

    monkeypatch.setattr(shutil, "which", lambda _: None)
    status, recs = extract_mp4("sample_submissions/silent.mp4", None)
    assert status == "NO_FFMPEG"

    status, recs = extract_file("unknown.xyz")
    assert status == "CORRUPT"


def test_docx_table_extraction(tmp_path):
    p = tmp_path / "sample.docx"
    doc = Document()
    doc.add_paragraph("Body paragraph.")
    table = doc.add_table(rows=1, cols=1)
    table.cell(0, 0).text = "Table cell content."
    doc.save(str(p))

    status, recs = extract_docx(str(p))
    assert status == "OK"
    texts = [r["text"] for r in recs]
    assert "Body paragraph." in texts
    assert "Table cell content." in texts


def test_header_footer_stripping():
    records = [
        {
            "text": "Repeated Header\nFirst page unique sentence.\n1",
            "file": "a.pdf",
            "page": 1,
            "start": None,
            "end": None,
        },
        {
            "text": "Repeated Header\nSecond page unique sentence.\n2",
            "file": "a.pdf",
            "page": 2,
            "start": None,
            "end": None,
        },
        {
            "text": "Repeated Header\nThird page unique sentence.\n3",
            "file": "a.pdf",
            "page": 3,
            "start": None,
            "end": None,
        },
    ]
    chunks = chunk_records(records)
    joined = " ".join(c["text"] for c in chunks)
    assert "Repeated Header" not in joined
    assert "First page unique sentence." in joined


def test_self_match_exclusion_and_template_filter():
    embedder = FakeEmbedder()
    prompt = " ".join(["prompt instruction"] * 45) + "."
    records = [
        {"text": prompt, "file": "d1.pdf", "page": 1, "start": None, "end": None},
        {
            "text": " ".join(["alpha"] * 40) + ".",
            "file": "d1.pdf",
            "page": 2,
            "start": None,
            "end": None,
        },
        {"text": prompt, "file": "d2.pdf", "page": 1, "start": None, "end": None},
        {
            "text": " ".join(["beta"] * 40) + ".",
            "file": "d2.pdf",
            "page": 2,
            "start": None,
            "end": None,
        },
        {"text": prompt, "file": "d3.pdf", "page": 1, "start": None, "end": None},
        {
            "text": " ".join(["gamma"] * 40) + ".",
            "file": "d3.pdf",
            "page": 2,
            "start": None,
            "end": None,
        },
        {
            "text": " ".join(["solar microgrid vaccine"] * 30) + ".",
            "file": "d4.pdf",
            "page": 1,
            "start": None,
            "end": None,
        },
        {
            "text": " ".join(["solar microgrid vaccine"] * 30) + ".",
            "file": "d4.pdf",
            "page": 2,
            "start": None,
            "end": None,
        },
    ]
    chunks = chunk_records(records)
    index, vecs = build_index(chunks, embedder)
    ignored = mark_templates(chunks, index, vecs)

    assert "d1.pdf" in ignored
    r_d1 = analyze_document(
        "d1.pdf", chunks, index, vecs, [], None, embedder, 0.0, ignored["d1.pdf"], []
    )
    assert r_d1["scores"]["peer_similarity_percentage"] == 0.0
    assert r_d1["total_integrity_risk"] == "LOW"

    r_d4 = analyze_document(
        "d4.pdf", chunks, index, vecs, [], None, embedder, 0.0, [], []
    )
    assert r_d4["scores"]["peer_similarity_percentage"] == 0.0


def test_short_copy_not_hidden_as_template():
    embedder = FakeEmbedder()
    short_copy = " ".join(["solar microgrid"] * 10) + "."
    records = [
        {"text": short_copy, "file": "p1.pdf", "page": 1, "start": None, "end": None},
        {"text": short_copy, "file": "p2.pdf", "page": 1, "start": None, "end": None},
        {
            "text": " ".join(["alpha"] * 20) + ".",
            "file": "p3.pdf",
            "page": 1,
            "start": None,
            "end": None,
        },
    ]
    chunks = chunk_records(records)
    index, vecs = build_index(chunks, embedder)
    ignored = mark_templates(chunks, index, vecs)

    assert "p1.pdf" not in ignored
    r_p1 = analyze_document(
        "p1.pdf", chunks, index, vecs, [], None, embedder, 0.0, [], []
    )
    assert r_p1["scores"]["peer_similarity_percentage"] == 100.0


def test_risk_rules():
    assert compute_risk(55.0, 0.0, 0.0, None) == "HIGH"
    assert compute_risk(35.0, 35.0, 0.0, None) == "HIGH"
    assert compute_risk(25.0, 0.0, 0.0, None) == "MEDIUM"
    assert compute_risk(12.0, 0.0, 0.0, 80.0) == "MEDIUM"
    assert compute_risk(5.0, 0.0, 0.0, 90.0) == "LOW"
