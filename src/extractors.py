import os
import shutil
import subprocess
import tempfile

import pymupdf
from docx import Document
from faster_whisper import WhisperModel


def extract_pdf(path):
    """grab text page by page from pdf"""
    fn = os.path.basename(path)
    try:
        if os.path.getsize(path) == 0:
            return "EMPTY", []
        out = []
        with pymupdf.open(path) as doc:
            for i, pg in enumerate(doc):
                txt = pg.get_text().strip()
                if txt:
                    out.append({
                        "text": txt,
                        "file": fn,
                        "page": i + 1,
                        "start": None,
                        "end": None,
                    })
        return ("OK", out) if out else ("EMPTY", [])
    except Exception:
        return "CORRUPT", []


def extract_docx(path):
    """read paragraphs and table cells from docx"""
    fn = os.path.basename(path)
    try:
        if os.path.getsize(path) == 0:
            return "EMPTY", []
        doc = Document(path)
        out = []
        idx = 0
        for p in doc.paragraphs:
            txt = p.text.strip()
            if txt:
                out.append({
                    "text": txt,
                    "file": fn,
                    "page": idx,
                    "start": None,
                    "end": None,
                })
            idx += 1
        for tbl in doc.tables:
            for row in tbl.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        txt = p.text.strip()
                        if txt:
                            out.append({
                                "text": txt,
                                "file": fn,
                                "page": idx,
                                "start": None,
                                "end": None,
                            })
                        idx += 1
        return ("OK", out) if out else ("EMPTY", [])
    except Exception:
        return "CORRUPT", []


def extract_mp4(path, whisper_model):
    """dump audio with ffmpeg and run whisper on it"""
    fn = os.path.basename(path)
    if shutil.which("ffmpeg") is None:
        return "NO_FFMPEG", []
    try:
        if os.path.getsize(path) == 0:
            return "CORRUPT", []
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav = tf.name
        try:
            cmd = [
                "ffmpeg", "-y", "-i", path,
                "-vn", "-ac", "1", "-ar", "16000", wav,
            ]
            res = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            if res.returncode != 0:
                # silent mp4 without audio stream exits non-zero here
                if "does not contain any stream" in res.stderr.lower():
                    return "NO_AUDIO", []
                return "CORRUPT", []
            if os.path.getsize(wav) <= 44:
                return "NO_AUDIO", []

            wm = whisper_model
            if isinstance(wm, str):
                wm = WhisperModel(wm, device="cpu", compute_type="int8")

            segs, _ = wm.transcribe(wav)
            out = []
            for s in segs:
                txt = s.text.strip()
                if txt:
                    out.append({
                        "text": txt,
                        "file": fn,
                        "page": None,
                        "start": float(s.start),
                        "end": float(s.end),
                    })
            return ("OK", out) if out else ("NO_AUDIO", [])
        finally:
            if os.path.exists(wav):
                os.remove(wav)
    except Exception:
        return "CORRUPT", []


def extract_file(path, whisper_model=None):
    """pick the right extractor from file extension"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_pdf(path)
    if ext == ".docx":
        return extract_docx(path)
    if ext == ".mp4":
        return extract_mp4(path, whisper_model)
    return "CORRUPT", []
