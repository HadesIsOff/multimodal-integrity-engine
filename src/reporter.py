import csv
import json
import os


def write_reports(report_dict, output_dir):
    """Write per-document JSON and Markdown audit reports."""
    os.makedirs(output_dir, exist_ok=True)

    for document_id, report in report_dict.items():
        json_path = os.path.join(output_dir, f"{document_id}.json")
        md_path = os.path.join(output_dir, f"{document_id}.md")

        clean_report = {
            "document_id": report["document_id"],
            "total_integrity_risk": report["total_integrity_risk"],
            "scores": report["scores"],
            "peer_matches": report["peer_matches"],
            "multimodal_matches": report["multimodal_matches"],
            "explanations": report["explanations"],
        }

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(clean_report, f, indent=2)

        with open(md_path, "w", encoding="utf-8") as f:
            f.write(f"# Integrity Report: {document_id}\n\n")
            f.write(f"**Total Integrity Risk:** {report['total_integrity_risk']}\n\n")
            f.write("## Scores\n\n")
            for key, value in report["scores"].items():
                f.write(f"- {key}: {value}\n")

            f.write(f"\n## Summary\n\n{report['explanations']}\n")

            for section in ["peer_matches", "multimodal_matches"]:
                matches = report.get(section, [])
                f.write(f"\n## {section.replace('_', ' ').title()}\n\n")
                if not matches:
                    f.write("None detected.\n")
                    continue
                for m in matches:
                    loc = m["location"]
                    mtype = m.get("match_type", "semantic")
                    f.write(
                        f"- **{m['matched_file']}** "
                        f"(similarity: {m['similarity_score']}, "
                        f"type: {mtype}, location: {loc})\n"
                        f"  - Query: \"{m['query_passage']}\"\n"
                        f"  - Matched: \"{m['matched_passage']}\"\n"
                    )

            ignored = report.get("ignored_templates", [])
            if ignored:
                f.write("\n## Ignored Common Text (Templates)\n\n")
                for item in ignored:
                    f.write(f"- {item}\n")

            warnings = report.get("warnings", [])
            if warnings:
                f.write("\n## Warnings\n\n")
                for w in warnings:
                    f.write(f"- {w}\n")


def write_summary(rows, output_dir):
    """Write batch summary_matrix.csv and summary.md tables."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "summary_matrix.csv")
    md_path = os.path.join(output_dir, "summary.md")

    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    else:
        open(csv_path, "w", encoding="utf-8").close()

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Integrity Summary\n\n")
        if rows:
            headers = list(rows[0].keys())
            f.write("| " + " | ".join(headers) + " |\n")
            f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
            for row in rows:
                vals = [str(row.get(k, "")) for k in headers]
                f.write("| " + " | ".join(vals) + " |\n")
