import re
import unicodedata

import faiss

from src.config import CHUNK_OVERLAP, CHUNK_TOKENS, MIN_CHUNK_TOKENS


def normalize_text(text):
    """Normalize unicode and collapse hyphenated line breaks."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\r\n?", "\n", text)
    return text


def strip_headers_footers(records):
    """Drop repeated multi-page headers, footers, and page numbers."""
    pdf_pages = [
        r for r in records if r["start"] is None and isinstance(r["page"], int)
    ]
    repeated = set()
    if len(pdf_pages) > 2:
        line_counts = {}
        for r in pdf_pages:
            seen = set()
            for line in r["text"].splitlines():
                s = line.strip()
                if s and s not in seen:
                    line_counts[s] = line_counts.get(s, 0) + 1
                    seen.add(s)
        cutoff = len(pdf_pages) * 0.5
        repeated = {line for line, count in line_counts.items() if count > cutoff}

    cleaned = []
    for r in records:
        lines = []
        for line in normalize_text(r["text"]).splitlines():
            s = line.strip()
            if not s or s in repeated or re.fullmatch(r"\d+", s):
                continue
            lines.append(s)
        text = re.sub(r"\s+", " ", " ".join(lines)).strip()
        if text:
            cleaned.append({**r, "text": text})
    return cleaned


def clean_records(records):
    """Clean extracted text per file while preserving video timestamps."""
    by_file = {}
    for r in records:
        by_file.setdefault(r["file"], []).append(r)

    result = []
    for file_records in by_file.values():
        has_video = any(r["start"] is not None for r in file_records)
        if has_video:
            for r in file_records:
                text = re.sub(r"\s+", " ", normalize_text(r["text"])).strip()
                if text:
                    result.append({**r, "text": text})
        else:
            result.extend(strip_headers_footers(file_records))
    return result


def chunk_records(records):
    """Group sentences into page-aligned chunks with token overlap."""
    cleaned = clean_records(records)
    by_file = {}
    for r in cleaned:
        by_file.setdefault(r["file"], []).append(r)

    chunks = []
    for fname, recs in by_file.items():
        is_video = any(r["start"] is not None for r in recs)
        min_tokens = MIN_CHUNK_TOKENS if is_video else 15

        sent_items = []
        for r in recs:
            for s in re.split(r"(?<=[.!?])\s+", r["text"]):
                s = s.strip()
                if s:
                    sent_items.append({
                        "text": s,
                        "tokens": len(s.split()),
                        "page": r["page"],
                        "start": r["start"],
                        "end": r["end"],
                    })

        buf = []
        buf_tokens = 0
        last_page = None
        for item in sent_items:
            if buf and item["page"] != last_page and buf_tokens >= 80:
                chunks.append(make_chunk(fname, buf, is_video))
                buf = []
                buf_tokens = 0

            buf.append(item)
            buf_tokens += item["tokens"]
            last_page = item["page"]

            if buf_tokens >= CHUNK_TOKENS:
                chunks.append(make_chunk(fname, buf, is_video))
                overlap = []
                ov_tokens = 0
                for prev in reversed(buf):
                    if ov_tokens + prev["tokens"] > CHUNK_OVERLAP and overlap:
                        break
                    overlap.insert(0, prev)
                    ov_tokens += prev["tokens"]
                buf = overlap
                buf_tokens = ov_tokens

        has_chunks = any(c["file"] == fname for c in chunks)
        if buf and (buf_tokens >= min_tokens or not has_chunks):
            chunks.append(make_chunk(fname, buf, is_video))

    return chunks


def make_chunk(fname, items, is_video):
    """Build one chunk dictionary with page or timestamp metadata."""
    pages = [x["page"] for x in items if x["page"] is not None]
    starts = [x["start"] for x in items if x["start"] is not None]
    ends = [x["end"] for x in items if x["end"] is not None]
    text = " ".join(x["text"] for x in items)
    return {
        "file": fname,
        "text": text,
        "sentences": [x["text"] for x in items],
        "tokens": len(text.split()),
        "page": pages[0] if pages else None,
        "start": min(starts) if starts else None,
        "end": max(ends) if ends else None,
        "is_video": is_video,
        "is_template": False,
    }


def build_index(chunks, embed_model):
    """Encode chunks into normalized embeddings and a FAISS IP index."""
    if not chunks:
        return None, None
    vectors = embed_model.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, vectors
