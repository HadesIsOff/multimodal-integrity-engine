import os
import shutil
import subprocess
import tempfile

import pymupdf
from docx import Document
from faster_whisper import WhisperModel


def extract_pdf(path):
    """Extract non-empty page texts from a PDF with 1-based page numbers."""
    name = os.path.basename(path)
    try:
        if os.path.getsize(path) == 0:
            return "EMPTY", []

        records = []
        with pymupdf.open(path) as doc:
            for i, page in enumerate(doc):
                text = page.get_text().strip()
                if text:
                    records.append({
                        "text": text,
                        "file": name,
                        "page": i + 1,
                        "start": None,
                        "end": None,
                    })

        return ("OK", records) if records else ("EMPTY", [])
    except Exception:
        return "CORRUPT", []


def extract_docx(path):
    """Extract paragraph and table cell texts from a DOCX by index."""
    name = os.path.basename(path)
    try:
        if os.path.getsize(path) == 0:
            return "EMPTY", []

        doc = Document(path)
        records = []
        index = 0

        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if text:
                records.append({
                    "text": text,
                    "file": name,
                    "page": index,
                    "start": None,
                    "end": None,
                })
            index += 1

        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    for paragraph in cell.paragraphs:
                        text = paragraph.text.strip()
                        if text:
                            records.append({
                                "text": text,
                                "file": name,
                                "page": index,
                                "start": None,
                                "end": None,
                            })
                        index += 1

        return ("OK", records) if records else ("EMPTY", [])
    except Exception:
        return "CORRUPT", []


def extract_mp4(path, whisper_model):
    """Extract audio with ffmpeg and transcribe speech segments via Whisper."""
    name = os.path.basename(path)
    if shutil.which("ffmpeg") is None:
        return "NO_FFMPEG", []
    try:
        if os.path.getsize(path) == 0:
            return "CORRUPT", []

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp:
            wav_path = temp.name

        try:
            proc = subprocess.run(
                [
                    "ffmpeg", "-y", "-i", path,
                    "-vn", "-ac", "1", "-ar", "16000",
                    wav_path,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            if proc.returncode != 0:
                if "does not contain any stream" in proc.stderr.lower():
                    return "NO_AUDIO", []
                return "CORRUPT", []

            if os.path.getsize(wav_path) <= 44:
                return "NO_AUDIO", []

            model = whisper_model
            if isinstance(model, str):
                model = WhisperModel(model, device="cpu", compute_type="int8")

            segments, _ = model.transcribe(wav_path)
            records = []

            for segment in segments:
                text = segment.text.strip()
                if text:
                    records.append({
                        "text": text,
                        "file": name,
                        "page": None,
                        "start": float(segment.start),
                        "end": float(segment.end),
                    })

            return ("OK", records) if records else ("NO_AUDIO", [])
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)
    except Exception:
        return "CORRUPT", []


def extract_file(path, whisper_model=None):
    """Dispatch extraction by file extension and return status plus segments."""
    extension = os.path.splitext(path)[1].lower()
    if extension == ".pdf":
        return extract_pdf(path)
    if extension == ".docx":
        return extract_docx(path)
    if extension == ".mp4":
        return extract_mp4(path, whisper_model)
    return "CORRUPT", []
