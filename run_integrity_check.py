import argparse
import os
import random
import shutil

import numpy as np
import torch
from faster_whisper import WhisperModel
from sentence_transformers import SentenceTransformer

from src.ai_detector import estimate_ai_probability, load_ai_detector
from src.config import AI_HIGH_THRESHOLD, EMBEDDING_MODEL, WHISPER_MODEL
from src.extractors import extract_file
from src.indexer import build_index, chunk_records
from src.reporter import write_reports, write_summary
from src.similarity import analyze_document, mark_templates

STATUS_MESSAGES = {
    "EMPTY": "Zero-byte file or no extractable text.",
    "NO_AUDIO": "Video has no audio stream or no spoken speech.",
    "NO_FFMPEG": "ffmpeg is not installed on PATH; audio extraction skipped.",
    "CORRUPT": "Corrupt or unreadable file.",
}


def set_seeds():
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def load_reference_kb(kb_dir, embed_model):
    """Chunk and index reference_kb text files for external checks."""
    if not os.path.isdir(kb_dir):
        return [], None
    records = []
    for name in sorted(os.listdir(kb_dir)):
        if name.lower().endswith(".txt"):
            path = os.path.join(kb_dir, name)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            if text:
                records.append({
                    "text": text,
                    "file": name,
                    "page": 1,
                    "start": None,
                    "end": None,
                })
    chunks = chunk_records(records)
    index, _ = build_index(chunks, embed_model)
    return chunks, index


def run_integrity_check(input_dir, output_dir, kb_dir="./reference_kb"):
    """Run extraction, indexing, scoring, and reporting on an input folder."""
    set_seeds()
    os.makedirs(output_dir, exist_ok=True)

    files = sorted(
        os.path.join(input_dir, name)
        for name in os.listdir(input_dir)
        if name.lower().endswith((".pdf", ".docx", ".mp4"))
    )

    has_mp4 = any(f.lower().endswith(".mp4") for f in files)
    has_ffmpeg = shutil.which("ffmpeg") is not None
    if has_mp4 and not has_ffmpeg:
        print("[WARNING] ffmpeg not found on PATH; MP4 files will be skipped.")

    whisper_model = (
        WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        if has_mp4 and has_ffmpeg
        else None
    )
    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    ai_detector = load_ai_detector()
    kb_chunks, kb_index = load_reference_kb(kb_dir, embed_model)

    all_records = []
    file_statuses = {}
    file_texts = {}
    file_warnings = {}

    for path in files:
        fname = os.path.basename(path)
        status, extracted = extract_file(path, whisper_model)
        file_statuses[fname] = status
        if status == "OK":
            all_records.extend(extracted)
            file_texts[fname] = " ".join(r["text"] for r in extracted)
            file_warnings[fname] = []
        else:
            msg = STATUS_MESSAGES.get(status, "File could not be processed.")
            print(f"[WARNING] {fname}: {status} - {msg}")
            file_texts[fname] = ""
            file_warnings[fname] = [f"{status}: {msg}"]

    chunks = chunk_records(all_records)
    index, vectors = build_index(chunks, embed_model)
    ignored_by_file = mark_templates(chunks, index, vectors)

    report_dict = {}
    rows = []

    for path in files:
        fname = os.path.basename(path)
        status = file_statuses[fname]
        if status != "OK":
            msg = STATUS_MESSAGES.get(status, "File could not be processed.")
            report = {
                "document_id": fname,
                "total_integrity_risk": "UNPROCESSED",
                "scores": {
                    "peer_similarity_percentage": 0.0,
                    "external_similarity_percentage": 0.0,
                    "ai_generated_probability": None,
                },
                "peer_matches": [],
                "multimodal_matches": [],
                "explanations": f"File skipped ({status}): {msg}",
                "ignored_templates": [],
                "warnings": file_warnings[fname],
            }
            report_dict[fname] = report
            rows.append({
                "document_id": fname,
                "status": "SKIPPED",
                "reason": status,
                "risk": "UNPROCESSED",
                "peer_pct": 0.0,
                "external_pct": 0.0,
                "ai_prob": "N/A",
                "ai_flag": "N/A",
            })
            continue

        ai_prob = estimate_ai_probability(file_texts[fname], ai_detector)
        ai_flag = (
            "FLAG"
            if (ai_prob is not None and ai_prob >= AI_HIGH_THRESHOLD)
            else ("N/A" if ai_prob is None else "-")
        )
        report = analyze_document(
            fname=fname,
            chunks=chunks,
            index=index,
            vectors=vectors,
            kb_chunks=kb_chunks,
            kb_index=kb_index,
            embed_model=embed_model,
            ai_prob=ai_prob,
            ignored_templates=ignored_by_file.get(fname, []),
            warnings=file_warnings[fname],
        )
        report_dict[fname] = report
        rows.append({
            "document_id": fname,
            "status": status,
            "reason": "OK",
            "risk": report["total_integrity_risk"],
            "peer_pct": report["scores"]["peer_similarity_percentage"],
            "external_pct": report["scores"]["external_similarity_percentage"],
            "ai_prob": ai_prob if ai_prob is not None else "N/A",
            "ai_flag": ai_flag,
        })

    write_reports(report_dict, output_dir)
    write_summary(rows, output_dir)

    header = (
        f"\n{'Document':<22} {'Status':<8} {'Risk':<12} "
        f"{'Peer%':<7} {'Ext%':<7} {'AI%':<7} {'AI_Flag':<7}"
    )
    print(header)
    print("-" * 76)
    for row in rows:
        print(
            f"{row['document_id']:<22} {row['status']:<8} {row['risk']:<12} "
            f"{row['peer_pct']:<7} {row['external_pct']:<7} "
            f"{str(row['ai_prob']):<7} {row['ai_flag']:<7}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    run_integrity_check(args.input_dir, args.output_dir)
