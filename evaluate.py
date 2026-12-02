import argparse
import json
import os
import shutil
import time

from faster_whisper import WhisperModel
from sentence_transformers import SentenceTransformer

from src.ai_detector import estimate_ai_probability, load_ai_detector
from src.config import EMBEDDING_MODEL, WHISPER_MODEL
from src.extractors import extract_file
from src.indexer import build_index, chunk_records
from src.similarity import mark_templates


def evaluate(input_dir):
    """Benchmark timings and sweep cosine thresholds against the manifest."""
    manifest_path = os.path.join(input_dir, "dataset_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    positive_pairs = {
        tuple(sorted([p["a"], p["b"]]))
        for p in manifest["pairs"]
        if p["expected_flag"]
    }

    files = sorted(
        os.path.join(input_dir, name)
        for name in os.listdir(input_dir)
        if name.lower().endswith((".pdf", ".docx", ".mp4"))
    )

    t0 = time.perf_counter()
    has_mp4 = any(f.lower().endswith(".mp4") for f in files)
    has_ffmpeg = shutil.which("ffmpeg") is not None
    wm = (
        WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        if has_mp4 and has_ffmpeg
        else None
    )
    em = SentenceTransformer(EMBEDDING_MODEL)
    det = load_ai_detector()
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    records = []
    texts = {}
    ok_files = []
    t_asr = 0.0
    for path in files:
        fname = os.path.basename(path)
        ts = time.perf_counter()
        st, ext = extract_file(path, wm)
        if fname.endswith(".mp4"):
            t_asr += time.perf_counter() - ts
        if st == "OK":
            ok_files.append(fname)
            records.extend(ext)
            texts[fname] = " ".join(r["text"] for r in ext)
    t_extract = time.perf_counter() - t1

    t2 = time.perf_counter()
    chunks = chunk_records(records)
    index, vecs = build_index(chunks, em)
    mark_templates(chunks, index, vecs)
    t_embed = time.perf_counter() - t2

    t3 = time.perf_counter()
    ai_scores = {f: estimate_ai_probability(texts[f], det) for f in ok_files}
    t_ai = time.perf_counter() - t3

    print(
        f"Timings (s): load={t_load:.2f}, extract={t_extract:.2f} "
        f"(asr={t_asr:.2f}), embed_faiss={t_embed:.2f}, ai={t_ai:.2f}"
    )

    non_tmpl = [(i, c) for i, c in enumerate(chunks) if not c["is_template"]]
    pair_max = {}
    for a_idx in range(len(ok_files)):
        for b_idx in range(a_idx + 1, len(ok_files)):
            pair_max[(ok_files[a_idx], ok_files[b_idx])] = 0.0

    for i, ci in non_tmpl:
        for j, cj in non_tmpl:
            if ci["file"] >= cj["file"]:
                continue
            sim = float(vecs[i] @ vecs[j])
            key = (ci["file"], cj["file"])
            if sim > pair_max[key]:
                pair_max[key] = sim

    print(
        f"\nThreshold sweep across {len(pair_max)} pairs "
        f"({len(positive_pairs)} positive):"
    )
    for th in [0.70, 0.75, 0.80, 0.85, 0.90]:
        tp = fp = fn = tn = 0
        for pair, sim in pair_max.items():
            pred = sim >= th
            truth = pair in positive_pairs
            if pred and truth:
                tp += 1
            elif pred and not truth:
                fp += 1
            elif not pred and truth:
                fn += 1
            else:
                tn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(
            f"th={th:.2f} TP={tp} FP={fp} FN={fn} TN={tn} "
            f"P={prec:.2f} R={rec:.2f} F1={f1:.2f}"
        )

    print("\nAI scores:")
    for f in ok_files:
        print(f"  {f}: {ai_scores[f]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="./sample_submissions")
    args = parser.parse_args()
    evaluate(args.input_dir)
