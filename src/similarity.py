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


def jaccard(a, b):
    """word overlap ratio between two passages"""
    wa = set(re.findall(r"\w+", a.lower()))
    wb = set(re.findall(r"\w+", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def fmt_time(sec):
    """turn seconds into hh mm ss string"""
    if sec is None:
        return "00:00:00"
    t = int(round(sec))
    return f"{t // 3600:02d}:{(t % 3600) // 60:02d}:{t % 60:02d}"


def mark_templates(chunks, idx, vecs):
    """flag repeated boilerplate chunks seen in 3 or more files"""
    if not chunks or idx is None:
        return {}
    n_docs = len({c["file"] for c in chunks})
    min_docs = max(TEMPLATE_MIN_DOCS, math.ceil(TEMPLATE_DOC_RATIO * n_docs))
    k = min(len(chunks), max(20, n_docs * 2))
    sims, hits = idx.search(vecs, k)

    ignored = {}
    for i, c in enumerate(chunks):
        docs = {
            chunks[j]["file"]
            for s, j in zip(sims[i], hits[i])
            if j >= 0 and s >= TEMPLATE_SIM_THRESHOLD
        }
        if len(docs) >= min_docs:
            c["is_template"] = True
            snip = c["text"][:140] + ("..." if len(c["text"]) > 140 else "")
            ignored.setdefault(c["file"], [])
            if snip not in ignored[c["file"]]:
                ignored[c["file"]].append(snip)
    return ignored


def best_sents(qs, ms, em):
    """pick the closest sentence pair inside a chunk match"""
    if not qs or not ms:
        return "", "", 0.0
    qv = em.encode(
        qs, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    mv = em.encode(
        ms, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    mat = qv @ mv.T
    qi, mi = divmod(int(mat.argmax()), mat.shape[1])
    return qs[qi], ms[mi], float(mat[qi, mi])


def make_loc(qc, mc):
    """format page or video timestamp for report json"""
    loc = {}
    if qc["is_video"]:
        loc["query_timestamp"] = f"{fmt_time(qc['start'])} - {fmt_time(qc['end'])}"
    else:
        loc["query_page"] = qc["page"]

    if mc["is_video"]:
        loc["matched_timestamp"] = f"{fmt_time(mc['start'])} - {fmt_time(mc['end'])}"
    else:
        loc["matched_page"] = mc["page"]
    return loc


def risk_label(peer_pct, exact_pct, ext_pct, ai_prob):
    """map peer external and ai scores to risk label"""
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


def make_note(peer_pct, ext_pct, ai_prob, peer_hits, mm_hits, tmpls, warns):
    """build short plain text summary of findings"""
    pts = []
    if warns:
        pts.append(" ".join(warns))
    if peer_hits:
        top = peer_hits[0]
        pts.append(
            f"Internal peer overlap of {peer_pct}% detected; strongest match with "
            f"{top['matched_file']} (cosine {top['similarity_score']}, "
            f"{top['match_type']})."
        )
    if mm_hits:
        top = mm_hits[0]
        pts.append(
            f"Cross-modal overlap detected with {top['matched_file']} "
            f"(cosine {top['similarity_score']})."
        )
    if ext_pct > 0:
        pts.append(f"External knowledge base overlap is {ext_pct}%.")
    if ai_prob is not None and ai_prob >= AI_HIGH_THRESHOLD:
        pts.append(f"Elevated AI-likelihood signal ({ai_prob}%).")
    if tmpls:
        pts.append(f"Discounted {len(tmpls)} common template segment(s).")
    if not pts:
        pts.append("No significant peer, cross-modal, or external overlap detected.")
    return " ".join(pts)


def score_doc(fn, chunks, idx, vecs, kb_idx, em, ai_prob, tmpls, warns):
    """run peer and external search for one file and build report"""
    mine = [i for i, c in enumerate(chunks) if c["file"] == fn and not c["is_template"]]
    tot_tok = sum(chunks[i]["tokens"] for i in mine)

    peer_tok, exact_tok, ext_tok = 0, 0, 0
    peer_hits, mm_hits = [], []

    if tot_tok > 0 and idx is not None:
        k = min(len(chunks), TOP_K)
        for i in mine:
            qc = chunks[i]
            sims, hits = idx.search(vecs[i : i + 1], k)
            best_sim, best_mc = -1.0, None
            for s, j in zip(sims[0], hits[0]):
                if j < 0:
                    continue
                mc = chunks[j]
                # exclude same-file chunks and boilerplate by file id
                if mc["file"] == fn or mc["is_template"]:
                    continue
                best_sim, best_mc = float(s), mc
                break

            if best_mc is not None and best_sim >= PEER_THRESHOLD:
                peer_tok += qc["tokens"]
                qs, ms, _ = best_sents(qc["sentences"], best_mc["sentences"], em)
                jac = jaccard(qs or qc["text"], ms or best_mc["text"])
                mt = "exact" if jac >= EXACT_JACCARD_THRESHOLD else "paraphrase"
                if mt == "exact":
                    exact_tok += qc["tokens"]

                entry = {
                    "matched_file": best_mc["file"],
                    "similarity_score": round(best_sim, 2),
                    "match_type": mt,
                    "jaccard_score": round(jac, 2),
                    "query_passage": qs or qc["text"],
                    "matched_passage": ms or best_mc["text"],
                    "location": make_loc(qc, best_mc),
                }
                if qc["is_video"] or best_mc["is_video"]:
                    mm_hits.append(entry)
                else:
                    peer_hits.append(entry)

            if kb_idx is not None:
                ks, ki = kb_idx.search(vecs[i : i + 1], 1)
                if ki[0][0] >= 0 and float(ks[0][0]) >= PEER_THRESHOLD:
                    ext_tok += qc["tokens"]

    peer_pct = round(100.0 * peer_tok / tot_tok, 1) if tot_tok else 0.0
    exact_pct = round(100.0 * exact_tok / tot_tok, 1) if tot_tok else 0.0
    ext_pct = round(100.0 * ext_tok / tot_tok, 1) if tot_tok else 0.0

    peer_hits = sorted(
        peer_hits, key=lambda x: x["similarity_score"], reverse=True
    )[:MAX_REPORT_MATCHES]
    mm_hits = sorted(
        mm_hits, key=lambda x: x["similarity_score"], reverse=True
    )[:MAX_REPORT_MATCHES]

    risk = risk_label(peer_pct, exact_pct, ext_pct, ai_prob)
    note = make_note(peer_pct, ext_pct, ai_prob, peer_hits, mm_hits, tmpls, warns)

    return {
        "document_id": fn,
        "total_integrity_risk": risk,
        "scores": {
            "peer_similarity_percentage": peer_pct,
            "external_similarity_percentage": ext_pct,
            "ai_generated_probability": ai_prob,
        },
        "peer_matches": peer_hits,
        "multimodal_matches": mm_hits,
        "explanations": note,
        "ignored_templates": tmpls,
        "warnings": warns,
    }
