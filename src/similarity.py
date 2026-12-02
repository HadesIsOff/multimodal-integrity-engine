import math
import re

from src.config import (
    AI_HIGH_THRESHOLD,
    EXACT_JACCARD_THRESHOLD,
    MAX_REPORT_MATCHES,
    PEER_THRESHOLD,
    RISK_HIGH_EXACT_SCORE,
    RISK_HIGH_SCORE,
    RISK_MEDIUM_SCORE,
    TEMPLATE_DOC_RATIO,
    TEMPLATE_MIN_DOCS,
    TEMPLATE_SIM_THRESHOLD,
    TOP_K,
)


def jaccard_similarity(a, b):
    """Compute word-level Jaccard overlap between two strings."""
    wa = set(re.findall(r"\w+", a.lower()))
    wb = set(re.findall(r"\w+", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def format_timestamp(seconds):
    """Format seconds as an HH:MM:SS timestamp string."""
    if seconds is None:
        return "00:00:00"
    total = int(round(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def mark_templates(chunks, index, vectors):
    """Flag chunks appearing across >= max(3, 20%) documents as templates."""
    if not chunks or index is None:
        return {}

    total_docs = len({c["file"] for c in chunks})
    min_docs = max(TEMPLATE_MIN_DOCS, math.ceil(TEMPLATE_DOC_RATIO * total_docs))
    k = min(len(chunks), max(20, total_docs * 2))
    scores, indices = index.search(vectors, k)

    ignored_by_file = {}
    for i, c in enumerate(chunks):
        matched_docs = set()
        for sim, j in zip(scores[i], indices[i]):
            if j >= 0 and sim >= TEMPLATE_SIM_THRESHOLD:
                matched_docs.add(chunks[j]["file"])
        if len(matched_docs) >= min_docs:
            c["is_template"] = True
            snippet = c["text"][:140] + ("..." if len(c["text"]) > 140 else "")
            ignored_by_file.setdefault(c["file"], [])
            if snippet not in ignored_by_file[c["file"]]:
                ignored_by_file[c["file"]].append(snippet)

    return ignored_by_file


def best_sentence_pair(q_sents, m_sents, embed_model):
    """Find the highest-similarity query and source sentence pair."""
    if not q_sents or not m_sents:
        return "", "", 0.0
    q_vec = embed_model.encode(
        q_sents,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    m_vec = embed_model.encode(
        m_sents,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    mat = q_vec @ m_vec.T
    best_flat = int(mat.argmax())
    qi, mi = divmod(best_flat, mat.shape[1])
    return q_sents[qi], m_sents[mi], float(mat[qi, mi])


def build_location(qc, mc):
    """Build page or timestamp location metadata for a matched pair."""
    loc = {}
    if qc["is_video"]:
        q_ts = f"{format_timestamp(qc['start'])} - {format_timestamp(qc['end'])}"
        loc["query_timestamp"] = q_ts
    else:
        loc["query_page"] = qc["page"]

    if mc["is_video"]:
        m_ts = f"{format_timestamp(mc['start'])} - {format_timestamp(mc['end'])}"
        loc["matched_timestamp"] = m_ts
    else:
        loc["matched_page"] = mc["page"]
    return loc


def analyze_document(
    fname,
    chunks,
    index,
    vectors,
    kb_chunks,
    kb_index,
    embed_model,
    ai_prob,
    ignored_templates,
    warnings,
):
    """Score peer and external similarity and assemble a document report."""
    doc_indices = [
        i for i, c in enumerate(chunks)
        if c["file"] == fname and not c["is_template"]
    ]
    total_tokens = sum(chunks[i]["tokens"] for i in doc_indices)

    peer_tokens = 0
    exact_tokens = 0
    ext_tokens = 0
    peer_matches = []
    multimodal_matches = []

    if total_tokens > 0 and index is not None:
        k = min(len(chunks), TOP_K)
        for i in doc_indices:
            qc = chunks[i]
            scores, indices = index.search(vectors[i : i + 1], k)
            best_sim = -1.0
            best_mc = None
            for sim, j in zip(scores[0], indices[0]):
                if j < 0:
                    continue
                mc = chunks[j]
                if mc["file"] == fname or mc["is_template"]:
                    continue
                best_sim = float(sim)
                best_mc = mc
                break

            if best_mc is not None and best_sim >= PEER_THRESHOLD:
                peer_tokens += qc["tokens"]
                q_sent, m_sent, _ = best_sentence_pair(
                    qc["sentences"], best_mc["sentences"], embed_model
                )
                jac = jaccard_similarity(
                    q_sent or qc["text"], m_sent or best_mc["text"]
                )
                mtype = "exact" if jac >= EXACT_JACCARD_THRESHOLD else "paraphrase"
                if mtype == "exact":
                    exact_tokens += qc["tokens"]

                entry = {
                    "matched_file": best_mc["file"],
                    "similarity_score": round(best_sim, 2),
                    "match_type": mtype,
                    "jaccard_score": round(jac, 2),
                    "query_passage": q_sent or qc["text"],
                    "matched_passage": m_sent or best_mc["text"],
                    "location": build_location(qc, best_mc),
                }
                if qc["is_video"] or best_mc["is_video"]:
                    multimodal_matches.append(entry)
                else:
                    peer_matches.append(entry)

            if kb_index is not None:
                kb_scores, kb_indices = kb_index.search(vectors[i : i + 1], 1)
                if kb_indices[0][0] >= 0 and float(kb_scores[0][0]) >= PEER_THRESHOLD:
                    ext_tokens += qc["tokens"]

    peer_pct = round(100.0 * peer_tokens / total_tokens, 1) if total_tokens else 0.0
    exact_pct = round(100.0 * exact_tokens / total_tokens, 1) if total_tokens else 0.0
    ext_pct = round(100.0 * ext_tokens / total_tokens, 1) if total_tokens else 0.0

    peer_matches = sorted(
        peer_matches, key=lambda x: x["similarity_score"], reverse=True
    )[:MAX_REPORT_MATCHES]
    multimodal_matches = sorted(
        multimodal_matches, key=lambda x: x["similarity_score"], reverse=True
    )[:MAX_REPORT_MATCHES]

    risk = compute_risk(peer_pct, exact_pct, ext_pct, ai_prob)
    explanation = build_explanation(
        peer_pct,
        ext_pct,
        ai_prob,
        peer_matches,
        multimodal_matches,
        ignored_templates,
        warnings,
    )

    return {
        "document_id": fname,
        "total_integrity_risk": risk,
        "scores": {
            "peer_similarity_percentage": peer_pct,
            "external_similarity_percentage": ext_pct,
            "ai_generated_probability": ai_prob,
        },
        "peer_matches": peer_matches,
        "multimodal_matches": multimodal_matches,
        "explanations": explanation,
        "ignored_templates": ignored_templates,
        "warnings": warnings,
    }


def compute_risk(peer_pct, exact_pct, ext_pct, ai_prob):
    """Assign HIGH, MEDIUM, or LOW risk from similarity and AI thresholds."""
    if (
        peer_pct >= RISK_HIGH_SCORE
        or ext_pct >= RISK_HIGH_SCORE
        or exact_pct > RISK_HIGH_EXACT_SCORE
    ):
        return "HIGH"
    if peer_pct >= RISK_MEDIUM_SCORE or ext_pct >= RISK_MEDIUM_SCORE:
        return "MEDIUM"
    if (
        ai_prob is not None
        and ai_prob >= AI_HIGH_THRESHOLD
        and max(peer_pct, ext_pct) >= 10.0
    ):
        return "MEDIUM"
    return "LOW"


def build_explanation(
    peer_pct,
    ext_pct,
    ai_prob,
    peer_matches,
    multimodal_matches,
    ignored_templates,
    warnings,
):
    """Generate a short human-readable summary of detected signals."""
    parts = []
    if warnings:
        parts.append(" ".join(warnings))
    if peer_matches:
        top = peer_matches[0]
        parts.append(
            f"Internal peer overlap of {peer_pct}% detected; strongest match with "
            f"{top['matched_file']} (cosine {top['similarity_score']}, "
            f"{top['match_type']})."
        )
    if multimodal_matches:
        top = multimodal_matches[0]
        parts.append(
            f"Cross-modal overlap detected with {top['matched_file']} "
            f"(cosine {top['similarity_score']})."
        )
    if ext_pct > 0:
        parts.append(f"External knowledge base overlap is {ext_pct}%.")
    if ai_prob is not None and ai_prob >= AI_HIGH_THRESHOLD:
        parts.append(f"Elevated AI-likelihood signal ({ai_prob}%).")
    if ignored_templates:
        parts.append(f"Discounted {len(ignored_templates)} common template segment(s).")
    if not parts:
        parts.append("No significant peer, cross-modal, or external overlap detected.")
    return " ".join(parts)
