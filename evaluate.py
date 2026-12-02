import argparse
import json
import os
import shutil
import time

from faster_whisper import WhisperModel
from sentence_transformers import SentenceTransformer

from src.ai_detector import ai_score, load_gpt2
from src.config import EMBEDDING_MODEL, WHISPER_MODEL
from src.extractors import extract_file
from src.indexer import build_index, chunk_recs
from src.similarity import mark_templates


def evaluate(in_dir):
    """time pipeline stages and sweep thresholds against manifest"""
    mp = os.path.join(in_dir, "dataset_manifest.json")
    with open(mp, "r", encoding="utf-8") as f:
        man = json.load(f)

    pos = {tuple(sorted([p["a"], p["b"]])) for p in man["pairs"] if p["expected_flag"]}
    files = sorted(
        os.path.join(in_dir, n)
        for n in os.listdir(in_dir)
        if n.lower().endswith((".pdf", ".docx", ".mp4"))
    )

    t0 = time.perf_counter()
    has_mp4 = any(f.lower().endswith(".mp4") for f in files)
    has_ff = shutil.which("ffmpeg") is not None
    wm = (
        WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
        if has_mp4 and has_ff
        else None
    )
    em = SentenceTransformer(EMBEDDING_MODEL)
    det = load_gpt2()
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    recs, texts, ok, t_asr = [], {}, [], 0.0
    for p in files:
        fn = os.path.basename(p)
        ts = time.perf_counter()
        st, ext = extract_file(p, wm)
        if fn.endswith(".mp4"):
            t_asr += time.perf_counter() - ts
        if st == "OK":
            ok.append(fn)
            recs.extend(ext)
            texts[fn] = " ".join(r["text"] for r in ext)
    t_ext = time.perf_counter() - t1

    t2 = time.perf_counter()
    chunks = chunk_recs(recs)
    idx, vecs = build_index(chunks, em)
    mark_templates(chunks, idx, vecs)
    t_emb = time.perf_counter() - t2

    t3 = time.perf_counter()
    ai_map = {fn: ai_score(texts[fn], det) for fn in ok}
    t_ai = time.perf_counter() - t3

    print(
        f"Timings (s): load={t_load:.2f}, extract={t_ext:.2f} "
        f"(asr={t_asr:.2f}), embed_faiss={t_emb:.2f}, ai={t_ai:.2f}"
    )

    non_t = [(i, c) for i, c in enumerate(chunks) if not c["is_template"]]
    pair_max = {}
    for i in range(len(ok)):
        for j in range(i + 1, len(ok)):
            pair_max[(ok[i], ok[j])] = 0.0

    for i, ci in non_t:
        for j, cj in non_t:
            if ci["file"] >= cj["file"]:
                continue
            sim = float(vecs[i] @ vecs[j])
            k = (ci["file"], cj["file"])
            if sim > pair_max[k]:
                pair_max[k] = sim

    print(f"\nThreshold sweep across {len(pair_max)} pairs ({len(pos)} positive):")
    for th in [0.70, 0.75, 0.80, 0.85, 0.90]:
        tp = fp = fn_cnt = tn = 0
        for pair, sim in pair_max.items():
            pred, truth = sim >= th, pair in pos
            if pred and truth:
                tp += 1
            elif pred and not truth:
                fp += 1
            elif not pred and truth:
                fn_cnt += 1
            else:
                tn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn_cnt) if (tp + fn_cnt) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(
            f"th={th:.2f} TP={tp} FP={fp} FN={fn_cnt} TN={tn} "
            f"P={prec:.2f} R={rec:.2f} F1={f1:.2f}"
        )

    print("\nAI scores:")
    for fn in ok:
        print(f"  {fn}: {ai_map[fn]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", default="./sample_submissions")
    args = ap.parse_args()
    evaluate(args.input_dir)
