import argparse
import os
import random
import shutil

import numpy as np
import torch
from faster_whisper import WhisperModel
from sentence_transformers import SentenceTransformer

from src.ai_detector import ai_score, load_gpt2
from src.config import AI_HIGH_THRESHOLD, EMBEDDING_MODEL, WHISPER_MODEL
from src.extractors import extract_file
from src.indexer import build_index, chunk_recs
from src.reporter import save_reports, save_summary
from src.similarity import mark_templates, score_doc

STATUS_MSGS = {
    "EMPTY": "Zero-byte file or no extractable text.",
    "NO_AUDIO": "Video has no audio stream or no spoken speech.",
    "NO_FFMPEG": "ffmpeg is not installed on PATH; audio extraction skipped.",
    "CORRUPT": "Corrupt or unreadable file.",
}


def seed_all():
    """lock random seeds for repeatable runs"""
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def load_kb(kb_dir, em):
    """build faiss index from reference kb text files"""
    if not os.path.isdir(kb_dir):
        return None
    recs = []
    for name in sorted(os.listdir(kb_dir)):
        if not name.lower().endswith(".txt"):
            continue
        with open(os.path.join(kb_dir, name), "r", encoding="utf-8") as f:
            txt = f.read().strip()
        if txt:
            recs.append({
                "text": txt, "file": name, "page": 1, "start": None, "end": None
            })
    kb_idx, _ = build_index(chunk_recs(recs), em)
    return kb_idx


def run_check(in_dir, out_dir, kb_dir="./reference_kb"):
    """run extraction scoring and reporting over input folder"""
    seed_all()
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(
        os.path.join(in_dir, n)
        for n in os.listdir(in_dir)
        if n.lower().endswith((".pdf", ".docx", ".mp4"))
    )

    has_mp4 = any(f.lower().endswith(".mp4") for f in files)
    has_ff = shutil.which("ffmpeg") is not None
    if has_mp4 and not has_ff:
        print("[WARNING] ffmpeg not found on PATH; MP4 files will be skipped.")

    wm = (
        WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        if has_mp4 and has_ff
        else None
    )
    em = SentenceTransformer(EMBEDDING_MODEL)
    det = load_gpt2()
    kb_idx = load_kb(kb_dir, em)

    recs, statuses, texts, warns = [], {}, {}, {}
    for p in files:
        fn = os.path.basename(p)
        st, ext = extract_file(p, wm)
        statuses[fn] = st
        if st == "OK":
            recs.extend(ext)
            texts[fn] = " ".join(r["text"] for r in ext)
            warns[fn] = []
        else:
            msg = STATUS_MSGS.get(st, "File could not be processed.")
            print(f"[WARNING] {fn}: {st} - {msg}")
            texts[fn] = ""
            warns[fn] = [f"{st}: {msg}"]

    chunks = chunk_recs(recs)
    idx, vecs = build_index(chunks, em)
    ignored = mark_templates(chunks, idx, vecs)

    reports, rows = {}, []
    for p in files:
        fn = os.path.basename(p)
        st = statuses[fn]
        if st != "OK":
            msg = STATUS_MSGS.get(st, "File could not be processed.")
            reports[fn] = {
                "document_id": fn,
                "total_integrity_risk": "UNPROCESSED",
                "scores": {
                    "peer_similarity_percentage": 0.0,
                    "external_similarity_percentage": 0.0,
                    "ai_generated_probability": None,
                },
                "peer_matches": [],
                "multimodal_matches": [],
                "explanations": f"File skipped ({st}): {msg}",
                "ignored_templates": [],
                "warnings": warns[fn],
            }
            rows.append({
                "document_id": fn,
                "status": "SKIPPED",
                "reason": st,
                "risk": "UNPROCESSED",
                "peer_pct": 0.0,
                "external_pct": 0.0,
                "ai_prob": "N/A",
                "ai_flag": "N/A",
            })
            continue

        ap = ai_score(texts[fn], det)
        af = (
            "FLAG"
            if (ap is not None and ap >= AI_HIGH_THRESHOLD)
            else ("N/A" if ap is None else "-")
        )
        rep = score_doc(
            fn, chunks, idx, vecs, kb_idx, em, ap, ignored.get(fn, []), warns[fn]
        )
        reports[fn] = rep
        rows.append({
            "document_id": fn,
            "status": st,
            "reason": "OK",
            "risk": rep["total_integrity_risk"],
            "peer_pct": rep["scores"]["peer_similarity_percentage"],
            "external_pct": rep["scores"]["external_similarity_percentage"],
            "ai_prob": ap if ap is not None else "N/A",
            "ai_flag": af,
        })

    save_reports(reports, out_dir)
    save_summary(rows, out_dir)

    hdr = (
        f"\n{'Document':<22} {'Status':<8} {'Risk':<12} "
        f"{'Peer%':<7} {'Ext%':<7} {'AI%':<7} {'AI_Flag':<7}"
    )
    print(hdr)
    print("-" * 76)
    for r in rows:
        print(
            f"{r['document_id']:<22} {r['status']:<8} {r['risk']:<12} "
            f"{r['peer_pct']:<7} {r['external_pct']:<7} "
            f"{str(r['ai_prob']):<7} {r['ai_flag']:<7}"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()
    run_check(args.input_dir, args.output_dir)
