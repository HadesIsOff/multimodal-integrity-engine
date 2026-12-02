import shutil

import numpy as np
from docx import Document

from src.extractors import extract_docx, extract_file, extract_mp4, extract_pdf
from src.indexer import build_index, chunk_recs
from src.similarity import mark_templates, risk_label, score_doc


class FakeEmbedder:
    def encode(
        self,
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ):
        vocab = [
            "solar", "microgrid", "vaccine", "prompt",
            "instruction", "alpha", "beta", "gamma",
        ]
        rows = []
        for t in texts:
            low = t.lower()
            v = np.array([float(low.count(w)) for w in vocab], dtype="float32")
            n = np.linalg.norm(v)
            if n > 0:
                v = v / n
            else:
                v[0] = 1.0
            rows.append(v)
        return np.vstack(rows)


def test_degraded_files(tmp_path, monkeypatch):
    st, recs = extract_pdf("sample_submissions/empty.pdf")
    assert st == "EMPTY" and recs == []

    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"not a pdf")
    st, _ = extract_pdf(str(bad))
    assert st == "CORRUPT"

    st, recs = extract_mp4("sample_submissions/silent.mp4", None)
    assert st == "NO_AUDIO" and recs == []

    monkeypatch.setattr(shutil, "which", lambda _: None)
    st, _ = extract_mp4("sample_submissions/silent.mp4", None)
    assert st == "NO_FFMPEG"

    st, _ = extract_file("unknown.xyz")
    assert st == "CORRUPT"


def test_docx_table_extraction(tmp_path):
    p = tmp_path / "sample.docx"
    doc = Document()
    doc.add_paragraph("Body paragraph.")
    tbl = doc.add_table(rows=1, cols=1)
    tbl.cell(0, 0).text = "Table cell content."
    doc.save(str(p))

    st, recs = extract_docx(str(p))
    assert st == "OK"
    txts = [r["text"] for r in recs]
    assert "Body paragraph." in txts and "Table cell content." in txts


def test_header_footer_stripping():
    recs = [
        {
            "text": "Repeated Header\nFirst page answer\n42\n1",
            "file": "a.pdf", "page": 1, "start": None, "end": None,
        },
        {
            "text": "Repeated Header\nSecond page unique sentence.\n2",
            "file": "a.pdf", "page": 2, "start": None, "end": None,
        },
        {
            "text": "Repeated Header\nThird page unique sentence.\n3",
            "file": "a.pdf", "page": 3, "start": None, "end": None,
        },
    ]
    joined = " ".join(c["text"] for c in chunk_recs(recs))
    assert "Repeated Header" not in joined
    assert "42" in joined
    assert "First page answer" in joined

    no_pg_nums = [
        {
            "text": "Answer is\n1",
            "file": "b.pdf", "page": 1, "start": None, "end": None,
        },
        {
            "text": "Next answer\n99",
            "file": "b.pdf", "page": 2, "start": None, "end": None,
        },
        {
            "text": "Final answer",
            "file": "b.pdf", "page": 3, "start": None, "end": None,
        },
    ]
    joined_b = " ".join(c["text"] for c in chunk_recs(no_pg_nums))
    assert "1" in joined_b and "99" in joined_b


def test_self_match_exclusion_and_template_filter():
    em = FakeEmbedder()
    prompt = " ".join(["prompt instruction"] * 45) + "."
    recs = [
        {"text": prompt, "file": "d1.pdf", "page": 1, "start": None, "end": None},
        {
            "text": " ".join(["alpha"] * 40) + ".",
            "file": "d1.pdf", "page": 2, "start": None, "end": None,
        },
        {"text": prompt, "file": "d2.pdf", "page": 1, "start": None, "end": None},
        {
            "text": " ".join(["beta"] * 40) + ".",
            "file": "d2.pdf", "page": 2, "start": None, "end": None,
        },
        {"text": prompt, "file": "d3.pdf", "page": 1, "start": None, "end": None},
        {
            "text": " ".join(["gamma"] * 40) + ".",
            "file": "d3.pdf", "page": 2, "start": None, "end": None,
        },
        {
            "text": " ".join(["solar microgrid vaccine"] * 30) + ".",
            "file": "d4.pdf", "page": 1, "start": None, "end": None,
        },
        {
            "text": " ".join(["solar microgrid vaccine"] * 30) + ".",
            "file": "d4.pdf", "page": 2, "start": None, "end": None,
        },
    ]
    chunks = chunk_recs(recs)
    idx, vecs = build_index(chunks, em)
    ign = mark_templates(chunks, idx, vecs)

    assert "d1.pdf" in ign
    r1 = score_doc("d1.pdf", chunks, idx, vecs, None, em, 0.0, ign["d1.pdf"], [])
    assert r1["scores"]["peer_similarity_percentage"] == 0.0
    assert r1["total_integrity_risk"] == "LOW"

    r4 = score_doc("d4.pdf", chunks, idx, vecs, None, em, 0.0, [], [])
    assert r4["scores"]["peer_similarity_percentage"] == 0.0


def test_short_copy_not_hidden_as_template():
    em = FakeEmbedder()
    sc = " ".join(["solar microgrid"] * 10) + "."
    recs = [
        {"text": sc, "file": "p1.pdf", "page": 1, "start": None, "end": None},
        {"text": sc, "file": "p2.pdf", "page": 1, "start": None, "end": None},
        {
            "text": " ".join(["alpha"] * 20) + ".",
            "file": "p3.pdf", "page": 1, "start": None, "end": None,
        },
    ]
    chunks = chunk_recs(recs)
    idx, vecs = build_index(chunks, em)
    ign = mark_templates(chunks, idx, vecs)

    assert "p1.pdf" not in ign
    r1 = score_doc("p1.pdf", chunks, idx, vecs, None, em, 0.0, [], [])
    assert r1["scores"]["peer_similarity_percentage"] == 100.0


def test_risk_rules():
    assert risk_label(55.0, 0.0, 0.0, None) == "HIGH"
    assert risk_label(35.0, 35.0, 0.0, None) == "HIGH"
    assert risk_label(25.0, 0.0, 0.0, None) == "MEDIUM"
    assert risk_label(12.0, 0.0, 0.0, 80.0) == "MEDIUM"
    assert risk_label(5.0, 0.0, 0.0, 90.0) == "LOW"
