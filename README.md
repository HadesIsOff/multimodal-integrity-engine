# Multimodal Submission Integrity & Plagiarism Detection Engine

A Python pipeline that ingests PDF, DOCX, and MP4 submissions, detects internal peer overlap (exact, paraphrased, and cross-modal), checks external knowledge base similarity, estimates AI-generated likelihood, filters shared prompt templates, and generates JSON and Markdown audit reports.

## Setup and Run

Requires Python 3.11+ (tested on Python 3.11.9 with pinned `numpy==2.4.4` and `torch==2.12.1`) and `ffmpeg` installed on PATH.

One-command setup and sample run:

```bash
bash setup.sh
```

Or run manually:

```bash
pip install -r requirements.txt
python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
```

Reproduce evaluation metrics and threshold sweep:

```bash
python evaluate.py --input_dir ./sample_submissions
```

Run unit tests:

```bash
python -m pytest -v
```

## Architecture

```text
PDF / DOCX / MP4
       |
[1] Extract (src/extractors.py) -> text segments + page / paragraph / timestamp
       |
[2] Clean + Chunk (src/indexer.py) -> normalized ~200-word chunks, page-aligned
       |
[3] Embed + Index (all-MiniLM-L6-v2 + FAISS IndexFlatIP)
       |
[4] Boilerplate Filter -> chunks at >= 0.95 in >= max(3, 20% docs) marked TEMPLATE
       |
[5] Multi-Signal Scoring (src/similarity.py, src/ai_detector.py)
       |-- Peer Similarity: top-k search excluding same file_id (threshold >= 0.80)
       |-- External Match: search against reference_kb/ FAISS index
       |-- AI Likelihood: distilgpt2 per-sentence perplexity + burstiness
       |
[6] Explain + Report (src/reporter.py) -> per-file JSON + MD, summary_matrix.csv, summary.md
```

## Assumptions

- **Sample corpus size (19 files):** The brief suggests 10–15 files and Scenario 5 specifies 10–20 files; 19 files were included so all 5 shared-prompt template submissions and every positive/negative/degraded edge case stay cleanly separated without merging test roles.
- **DOCX page proxy:** DOCX files lack fixed page breaks before rendering, so paragraph index is recorded as the `page` field (`0`-indexed) in reports.
- **Token approximation:** Word count (`.split()`) is used as a fast proxy for tokens (`CHUNK_TOKENS=200`, `CHUNK_OVERLAP=25`, `MIN_CHUNK_TOKENS=35` for short video clips, `AI_MIN_TOKENS=100`).
- **Thresholds (`src/config.py`):** Peer and external cosine match threshold is `0.80`; matches with sentence lexical Jaccard `>= 0.55` are labeled `exact`, otherwise `paraphrase`. Search uses `TOP_K=50` before filtering same-file and template hits.
- **Boilerplate rule:** Near-identical chunks (`cosine >= 0.95`) appearing in at least `max(3, ceil(20% of corpus))` documents are marked `TEMPLATE` and excluded from plagiarism percentages.
- **Report schema details:** When the query submission itself is an MP4 video, `location` uses `query_timestamp` instead of `query_page`. `ai_generated_probability` is `null` in JSON (`N/A` in summary) when a document has fewer than 100 words. Unreadable or silent files (`EMPTY`, `NO_AUDIO`, `NO_FFMPEG`, `CORRUPT`) are assigned `UNPROCESSED` risk instead of `LOW` so skipped files are never mistaken for clean submissions.
- **Risk label rule:** `HIGH` if peer or external similarity `>= 50%` or exact non-template cross-document copy `> 30%`; `MEDIUM` if peer or external `>= 20%`, or if AI probability `>= 70%` alongside `>= 10%` overlap; otherwise `LOW`. `summary_matrix.csv` and `summary.md` also include an `ai_flag` column (`FLAG` at `>= 70%`) so standalone AI-written submissions stand out immediately.
- **External search:** Simulated using 8 local `.txt` summaries in `reference_kb/` instead of live web scraping to avoid rate limits and keep runs deterministic.
- **AI detection:** `distilgpt2` sentence perplexity (`center=500.0`, `scale=100.0`) is an empirical heuristic only and should not be treated as standalone proof of authorship.

## AI Assistant Disclosure

- **ChatGPT** (https://chatgpt.com/share/6b101ff3-dc64-83ee-9ccb-892cfc27500c): Used for initial boilerplate (`src/extractors.py`, `src/reporter.py`, `run_integrity_check.py`), debugging support, and sample LLM case-study text.
- **Claude:** Explained the assignment, proposed the architecture, dataset plan, and starting thresholds, and reviewed the repository against the brief.
- **Gemini:** Implemented the pipeline modules, edge-case fixes, `evaluate.py`, unit tests, and synthetic non-LLM fixtures under my direction.
- **My role:** I directed the build, reviewed and ran the pipeline, threshold sweep, and tests, verified the generated reports, and prepared to explain the design choices, thresholds, and evaluation findings.

## Evaluation Summary

Evaluated across 19 sample submissions (17 valid files = 136 unordered pairs, plus `empty.pdf` and `silent.mp4`):

- **Pair-level accuracy (threshold `0.80`):** Precision `1.00`, Recall `1.00`, F1 `1.00` (`TP=3, FP=0, FN=0, TN=133`).
- **Scenario coverage:** Exact cross-format copy (`100%`), paraphrase (`0.87` cosine, `0.39` Jaccard), cross-modal PDF-to-MP4 (`0.96` cosine with timestamps), common prompt filtering (`0%` across all 5 template files), and graceful skipping of empty/silent files.

See [EVALUATION.md](EVALUATION.md) for the threshold sweep, AI score breakdown, and failure analysis.

## Scaling Brief: 15 to 10,000 Submissions

### Measured Prototype Timings (CPU, 19 files)

- Model loading: `6.39s`
- Extraction + ASR (`faster-whisper tiny int8` on 3 short clips): `4.32s` total (`4.05s` in ASR alone)
- Chunking, MiniLM embeddings, FAISS indexing, template check: `1.57s`
- `distilgpt2` AI scoring: `11.79s`

### Production Architecture (10,000 Concurrent Submissions)

```text
Upload -> Object Storage (S3/GCS) -> Queue (SQS / Redis Streams)
                                           |
             +-----------------------------+-----------------------------+
             v                             v                             v
   CPU Parse Workers             GPU ASR Workers               GPU AI/Embed Workers
  (PyMuPDF / python-docx)     (Whisper batch / int8)        (MiniLM + DistilGPT2 batch)
             |                             |                             |
             +-----------------------------+-----------------------------+
                                           v
                     Pre-filter (SHA-256 / MinHash exact dedup)
                                           v
                       Vector DB (Qdrant / pgvector HNSW)
                                           v
                     Scoring Service -> JSON / MD Report Store
```

- **Compute & Queuing:** Decouple ingestion behind an async queue with retries and a dead-letter queue for corrupt files. Run PDF/DOCX extraction on stateless CPU workers and isolate Whisper ASR + batched transformer inference (`MiniLM`, `distilgpt2`) on GPU worker pools.
- **Pre-filtering & Storage:** Run content-hash and MinHash checks before embedding so exact copies and known institutional prompt headers are flagged or cached immediately without GPU cost.
- **Vector Index (HNSW vs Flat):** Assuming ~50 chunks per document, 10,000 submissions produce ~500,000 chunks (`500,000 x 384 x 4 bytes ≈ 0.77 GB` raw float32 vectors). While `IndexFlatIP` fits in RAM, an `O(N^2)` batch scan scales poorly. Switching to an HNSW index (`M=16`, `efConstruction=200`, `efSearch=64–128`) in Qdrant or pgvector keeps top-k per-chunk search sub-10ms with >98% recall.
- **Bottlenecks & Cost Levers:** Video transcription is the dominant latency bottleneck (93.8% of extraction time in the prototype) and scales linearly with audio duration, followed by LLM perplexity scoring. Production cost stays low by using `faster-whisper tiny`/`base` in `int8` on spot GPUs, skipping ASR when audio streams are silent (`ffprobe`), caching embeddings by chunk SHA-256, and indexing incrementally as submissions arrive.

## Known Limitations

- Local `reference_kb/` only checks overlap against stored texts; production external checking requires a web search API fallback.
- Real-world noisy or heavily accented audio increases Whisper word errors, reducing lexical and semantic match scores.
- Verbatim copying shared by `>= 3` students looks identical to a shared assignment template under the frequency heuristic.
