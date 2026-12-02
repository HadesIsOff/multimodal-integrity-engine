import re
import unicodedata

import faiss

from src.config import CHUNK_OVERLAP, CHUNK_TOKENS, MIN_CHUNK_TOKENS


def norm_text(text):
    """clean unicode and broken line hyphens"""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s*\n\s*", "", text)
    return re.sub(r"\r\n?", "\n", text)


def drop_headers(recs):
    """strip repeated headers and page numbers from multi page pdfs"""
    pages = [r for r in recs if r["start"] is None and isinstance(r["page"], int)]
    rep = set()
    if len(pages) > 2:
        cnt = {}
        for r in pages:
            seen = set()
            for ln in r["text"].splitlines():
                s = ln.strip()
                if s and s not in seen:
                    cnt[s] = cnt.get(s, 0) + 1
                    seen.add(s)
        rep = {ln for ln, n in cnt.items() if n > len(pages) * 0.5}

    per_page = [
        [
            ln.strip()
            for ln in norm_text(r["text"]).splitlines()
            if ln.strip() and ln.strip() not in rep
        ]
        for r in recs
    ]
    is_pdf = bool(recs) and recs[0]["file"].lower().endswith(".pdf")
    if is_pdf and len(per_page) > 2:
        for pos in (0, -1):
            nums = [
                int(ls[pos]) if ls and ls[pos].isdigit() else None
                for ls in per_page
            ]
            drop = [
                i for i, n in enumerate(nums)
                if n is not None and (
                    (i > 0 and nums[i - 1] == n - 1)
                    or (i + 1 < len(nums) and nums[i + 1] == n + 1)
                )
            ]
            for i in drop:
                per_page[i].pop(pos)

    out = []
    for r, kept in zip(recs, per_page):
        txt = re.sub(r"\s+", " ", " ".join(kept)).strip()
        if txt:
            out.append({**r, "text": txt})
    return out


def clean_recs(recs):
    """normalize extracted text per file"""
    by_fn = {}
    for r in recs:
        by_fn.setdefault(r["file"], []).append(r)

    out = []
    for group in by_fn.values():
        if any(r["start"] is not None for r in group):
            for r in group:
                txt = re.sub(r"\s+", " ", norm_text(r["text"])).strip()
                if txt:
                    out.append({**r, "text": txt})
        else:
            out.extend(drop_headers(group))
    return out


def make_chunk(fn, items, is_vid):
    """pack sentences into one chunk dict with metadata"""
    pgs = [x["page"] for x in items if x["page"] is not None]
    sts = [x["start"] for x in items if x["start"] is not None]
    ens = [x["end"] for x in items if x["end"] is not None]
    txt = " ".join(x["text"] for x in items)
    return {
        "file": fn,
        "text": txt,
        "sentences": [x["text"] for x in items],
        "tokens": len(txt.split()),
        "page": pgs[0] if pgs else None,
        "start": min(sts) if sts else None,
        "end": max(ens) if ens else None,
        "is_video": is_vid,
        "is_template": False,
    }


def chunk_recs(recs):
    """split cleaned text into overlapping chunks along page breaks"""
    by_fn = {}
    for r in clean_recs(recs):
        by_fn.setdefault(r["file"], []).append(r)

    chunks = []
    for fn, group in by_fn.items():
        is_vid = any(r["start"] is not None for r in group)
        min_tok = MIN_CHUNK_TOKENS if is_vid else 15

        sents = []
        for r in group:
            for s in re.split(r"(?<=[.!?])\s+", r["text"]):
                s = s.strip()
                if s:
                    sents.append({
                        "text": s,
                        "tokens": len(s.split()),
                        "page": r["page"],
                        "start": r["start"],
                        "end": r["end"],
                    })

        buf, n_tok, last_pg = [], 0, None
        for it in sents:
            # flush cleanly at page/paragraph break so prompts stay isolated
            if buf and it["page"] != last_pg and n_tok >= 80:
                chunks.append(make_chunk(fn, buf, is_vid))
                buf, n_tok = [], 0

            buf.append(it)
            n_tok += it["tokens"]
            last_pg = it["page"]

            if n_tok >= CHUNK_TOKENS:
                chunks.append(make_chunk(fn, buf, is_vid))
                ov, ov_n = [], 0
                for prev in reversed(buf):
                    if ov_n + prev["tokens"] > CHUNK_OVERLAP and ov:
                        break
                    ov.insert(0, prev)
                    ov_n += prev["tokens"]
                buf, n_tok = ov, ov_n

        has_any = any(c["file"] == fn for c in chunks)
        if buf and (n_tok >= min_tok or not has_any):
            chunks.append(make_chunk(fn, buf, is_vid))

    return chunks


def build_index(chunks, em):
    """embed chunks and put them in a faiss flat index"""
    if not chunks:
        return None, None
    vecs = em.encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype("float32")
    idx = faiss.IndexFlatIP(vecs.shape[1])
    idx.add(vecs)
    return idx, vecs
