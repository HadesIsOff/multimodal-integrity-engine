# Evaluation

Reproduce all metrics, threshold sweeps, timings, and AI scores with:

```bash
python evaluate.py --input_dir ./sample_submissions
```

## 1. Dataset and Ground Truth

The synthetic evaluation set in `sample_submissions/` contains 19 files: 7 PDFs, 9 DOCX files, and 3 MP4 clips (`dataset_manifest.json`). Two files (`empty.pdf` and `silent.mp4`) are intentionally degraded and skipped cleanly by the pipeline. Across the 17 valid files, there are 136 unordered file pairs: 3 positive plagiarism pairs (`copy_1.pdf` / `copy_2.docx`, `para_1.docx` / `para_2.docx`, `source.pdf` / `pitch_read.mp4`) and 133 negative pairs (including 5 files sharing an identical 160-word case prompt header).

Note on evaluation granularity: `evaluate.py` scores each pair by its maximum non-template chunk-to-chunk cosine similarity against `dataset_manifest.json` (`>= threshold`), whereas `run_integrity_check.py` aggregates matched chunks per document into token-weighted percentages and `HIGH`/`MEDIUM`/`LOW` risk labels.

## 2. Pair-Level Confusion Matrix (Threshold = 0.80)

| Metric | Value |
| --- | --- |
| True Positives (TP) | 3 |
| False Positives (FP) | 0 |
| False Negatives (FN) | 0 |
| True Negatives (TN) | 133 |
| Precision | 1.00 |
| Recall | 1.00 |
| F1 Score | 1.00 |

Per-scenario outcomes:

- Exact copy (`copy_1.pdf` vs `copy_2.docx`): both flagged `HIGH` at `100.0%` peer similarity.
- Paraphrase (`para_1.docx` vs `para_2.docx`): cosine `0.87`, lexical Jaccard `0.39`, flagged `HIGH` (`100.0%` peer similarity).
- Cross-modal (`source.pdf` page 2 vs `pitch_read.mp4` `00:00:00 - 00:00:20`): cosine `0.96`, flagged `HIGH` on the video and `MEDIUM` (`22.5%`) on the two-page PDF.
- Common prompt (`template_1.pdf` through `template_5.docx`): shared 160-word header matched across all 5 files (`>= 0.95`), marked `TEMPLATE`, and excluded; all 5 scored `0.0%` peer similarity (`LOW`).
- External knowledge base (`wiki_copy.docx` vs `reference_kb/vector_databases.txt`): `88.7%` external similarity (`HIGH`).
- Degraded inputs (`empty.pdf`, `silent.mp4`): logged descriptive warnings (`EMPTY`, `NO_AUDIO`) and marked `SKIPPED` / `UNPROCESSED` without stopping the batch.

## 3. Threshold Sweep

| Cosine Threshold | TP | FP | FN | TN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.70 | 3 | 0 | 0 | 133 | 1.00 | 1.00 | 1.00 |
| 0.75 | 3 | 0 | 0 | 133 | 1.00 | 1.00 | 1.00 |
| 0.80 | 3 | 0 | 0 | 133 | 1.00 | 1.00 | 1.00 |
| 0.85 | 3 | 0 | 0 | 133 | 1.00 | 1.00 | 1.00 |
| 0.90 | 2 | 0 | 1 | 133 | 1.00 | 0.67 | 0.80 |

At `0.90`, the paraphrased pair (`para_1.docx` vs `para_2.docx`, cosine `0.873`) drops out as a false negative. Keeping `0.80` leaves margin for looser paraphrases while avoiding false positives on unrelated case topics.

## 4. AI-Likelihood Estimation

`distilgpt2` per-sentence perplexity and burstiness (`center=500.0`, `scale=100.0`) ran on all documents with at least 100 words:

- Authentic ChatGPT essays: `llm_1.pdf` scored `80.6%` (`mean_ppl=298.2`, `std_ppl=119.3`) and `llm_2.docx` scored `89.3%` (`mean_ppl=227.6`, `std_ppl=119.6`).
- Non-LLM documents (`>= 100` words): `orig_a.pdf` (`0.0%`), `orig_b.docx` (`1.2%`), `copy_1.pdf` (`0.0%`), `copy_2.docx` (`0.0%`), `source.pdf` (`0.0%`), `template_1..5` (`0.0%` to `2.6%`), and `wiki_copy.docx` (`36.7%`).
- Short documents (`< 100` words): `para_1.docx`, `para_2.docx`, `pitch_orig.mp4`, and `pitch_read.mp4` returned `None` (`N/A`) because short excerpts make perplexity variance unstable.

## 5. Failure Analysis

1. **Chunk boundary bleed across template headers and PDF pages:**
   On the initial run with a plain `250`-word sliding chunker, the first chunk of `template_1..5` absorbed the opening sentence of each student's original answer. Pairwise cosine between shared headers dropped from `1.00` to `~0.94`, missing the `0.95` template threshold and falsely flagging all five template files as `HIGH` (`~69%` peer). Similarly, `source.pdf` page 1 swallowed half of page 2, dropping the cross-modal match against `pitch_read.mp4` from `0.957` to `0.687`.
   **Fix:** Added a page/paragraph boundary flush in `src/indexer.py` whenever the buffer reaches 80 words (`CHUNK_TOKENS=200`).

2. **ASR lexical drift on technical terms and spoken numbers:**
   `faster-whisper` (`tiny`, `int8`) transcribed `"hydraulic buoys"` in `pitch_orig.mp4` as `"hydraulic boys"`, `"thirty metropolitan"` in `pitch_read.mp4` as `"30-metropolitain"`, and `"seventy-two percent"` as `"72%"`. While semantic similarity held at `0.96`, lexical Jaccard dropped to `0.77`. On noisier real recordings, heavier misspellings would push cosine below `0.80`.
   **Fix:** Normalize number words before lexical checks, or step up to `whisper-base` / `small` with domain vocabulary prompting when GPU compute is available.

3. **Topic overlap in external knowledge base search:**
   When `reference_kb/` initially included a general cold-chain supply-chain summary, `llm_2.docx` (an original ChatGPT essay about online grocery cold chains) scored `90.2%` external match purely from shared domain vocabulary.
   **Fix:** External attribution at scale should combine dense cosine similarity with n-gram/lexical confirmation rather than relying on embeddings alone.

4. **Perplexity separating topic vocabulary rather than authorship:**
   `distilgpt2` scored `0.0%`–`1.2%` on `orig_a.pdf` and `orig_b.docx` (synthetic technical case prose generated during fixture setup) while scoring `80.6%`–`89.3%` on `llm_1.pdf` and `llm_2.docx` (fluent ChatGPT business essays). Because both sets were synthetic, perplexity separated dense technical phrasing (high perplexity) from fluent corporate prose (low perplexity) rather than proving human vs. AI authorship.
   **Fix:** Replace or pair raw perplexity with a classifier trained on matched-domain human and LLM writing, and treat the AI score as advisory only (`ai_flag`).

## 6. Model and Index Trade-Offs

- **Embeddings (`all-MiniLM-L6-v2` vs larger encoders):** 384 dimensions keeps CPU inference and FAISS memory small (~1.5 KB per chunk) while catching paraphrases (`0.87`). Larger models such as `bge-large` improve subtle paraphrase recall at roughly 4x–8x compute and 2.7x memory cost.
- **Vector Index (`IndexFlatIP` vs HNSW):** Exact inner product on normalized vectors guarantees zero recall loss for a 15–20 file corpus. At 10,000+ documents, HNSW trades a small recall drop for sub-10ms query latency.
- **ASR (`faster-whisper tiny int8` vs `base`/`small`):** `tiny` runs in ~4s total across 3 clips on CPU without heavy downloads, at the cost of higher word error rate on technical terms.

## 7. Limitations

- Small synthetic dataset (19 files) where thresholds and the AI logistic center were tuned on the same sample set, making metrics optimistic.
- Spoken MP4 clips were generated with clean text-to-speech rather than noisy real-world microphones or accented speech.
- Three students who copy the same non-template passage verbatim will match the `>= 3` document template rule and be discounted as boilerplate.
- Perplexity-based AI estimation is a weak signal and can misclassify very formal human writing or non-native phrasing.
