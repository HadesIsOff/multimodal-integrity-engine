import csv
import json
import os


def save_reports(reports, out_dir):
    """write json and markdown report for each file"""
    os.makedirs(out_dir, exist_ok=True)
    for doc_id, rep in reports.items():
        jp = os.path.join(out_dir, f"{doc_id}.json")
        mp = os.path.join(out_dir, f"{doc_id}.md")

        payload = {
            "document_id": rep["document_id"],
            "total_integrity_risk": rep["total_integrity_risk"],
            "scores": rep["scores"],
            "peer_matches": rep["peer_matches"],
            "multimodal_matches": rep["multimodal_matches"],
            "explanations": rep["explanations"],
        }
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        with open(mp, "w", encoding="utf-8") as f:
            f.write(f"# Integrity Report: {doc_id}\n\n")
            f.write(f"**Total Integrity Risk:** {rep['total_integrity_risk']}\n\n")
            f.write("## Scores\n\n")
            for k, v in rep["scores"].items():
                f.write(f"- {k}: {v}\n")
            f.write(f"\n## Summary\n\n{rep['explanations']}\n")

            for sec in ["peer_matches", "multimodal_matches"]:
                hits = rep.get(sec, [])
                f.write(f"\n## {sec.replace('_', ' ').title()}\n\n")
                if not hits:
                    f.write("None detected.\n")
                    continue
                for m in hits:
                    mt = m.get("match_type", "semantic")
                    f.write(
                        f"- **{m['matched_file']}** "
                        f"(similarity: {m['similarity_score']}, "
                        f"type: {mt}, location: {m['location']})\n"
                        f"  - Query: \"{m['query_passage']}\"\n"
                        f"  - Matched: \"{m['matched_passage']}\"\n"
                    )

            tmpls = rep.get("ignored_templates", [])
            if tmpls:
                f.write("\n## Ignored Common Text (Templates)\n\n")
                for t in tmpls:
                    f.write(f"- {t}\n")

            warns = rep.get("warnings", [])
            if warns:
                f.write("\n## Warnings\n\n")
                for w in warns:
                    f.write(f"- {w}\n")


def save_summary(rows, out_dir):
    """write folder summary csv and markdown table"""
    os.makedirs(out_dir, exist_ok=True)
    cp = os.path.join(out_dir, "summary_matrix.csv")
    mp = os.path.join(out_dir, "summary.md")

    if rows:
        with open(cp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    else:
        open(cp, "w", encoding="utf-8").close()

    with open(mp, "w", encoding="utf-8") as f:
        f.write("# Integrity Summary\n\n")
        if rows:
            hdrs = list(rows[0].keys())
            f.write("| " + " | ".join(hdrs) + " |\n")
            f.write("| " + " | ".join(["---"] * len(hdrs)) + " |\n")
            for r in rows:
                f.write("| " + " | ".join(str(r.get(k, "")) for k in hdrs) + " |\n")
