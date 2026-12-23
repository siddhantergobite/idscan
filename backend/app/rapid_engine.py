"""Fast classic OCR (RapidOCR / PP-OCR on ONNX, CPU) used next to Granite-Docling.

Granite-Docling reads clean, well-spelled text but often skips parts of a small ID photo.
This engine reads every text box on the card in a few seconds, so the two readings are
merged in id_docs.extract_merged().
"""
from __future__ import annotations

import re
import threading
from typing import Any

import numpy as np

_LABEL_TOKENS = r"DOB|EXP|ISS|DLN|DL|LIC|CLASS|SEX|HGT|EYES|HAIR|WGT|END|RSTR|DD|NO|LN|FN"


def repair_line(text: str) -> str:
    """OCR often drops spaces; put back the ones the field rules depend on."""
    text = re.sub(r"(?<=[A-Z])l(?=[A-Z]|\b)", "I", text)  # "DHABl" -> "DHABI"
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    text = re.sub(r"\b(DLN?)(?=[A-Z]\d{7})", r"\1 ", text)
    text = re.sub(rf"\b({_LABEL_TOKENS})(?=\d)", r"\1 ", text)
    text = re.sub(rf"(?<=\d)(?=(?:{_LABEL_TOKENS})\b)", " ", text)
    text = re.sub(rf"\b({_LABEL_TOKENS})(?=\d)", r"\1 ", text)  # second pass: "3DOB01/01/1974" -> "3 DOB 01/01/1974"
    text = re.sub(r"\b(SEX)(?=[MF]\b)", r"\1 ", text)
    text = re.sub(r"\b(CLASS|SEX|EYES|HAIR)(?=[A-Z0-9]{1,3}\b)", r"\1 ", text)
    text = re.sub(r"(?<![A-Z])(DLN)(?=\d)", r" \1 ", text)
    text = re.sub(r"(?<=\d)\.(?=\d{5,})", "", text)  # "0.123456789" -> "0123456789"
    text = re.sub(r"^(\d{2,6})(?=[A-Z]{3})", r"\1 ", text)  # "2206EASTVIEW..." -> "2206 EASTVIEW..."
    text = re.sub(r"(?<=[A-Z])(PARKWAY|STREET|AVENUE|ROAD|DRIVE|LANE|BOULEVARD|COURT|HIGHWAY)$", r" \1", text)
    text = re.sub(r",\s*([A-Z]{2})(?=\d{5})", r", \1 ", text)  # "CONYERS,GA30013" -> "CONYERS, GA 30013"
    return text.strip()


class RapidEngine:
    def __init__(self) -> None:
        self._engine: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def ready(self) -> bool:
        try:
            self._load()
            return True
        except Exception:
            return False

    def read(self, image: Any) -> list[str]:
        """Return text lines in reading order (top to bottom, left to right)."""
        with self._lock:
            result, _ = self._load()(np.array(image.convert("RGB"))[:, :, ::-1])
        boxes = []
        for box, text, _score in result or []:
            ys = [p[1] for p in box]
            xs = [p[0] for p in box]
            boxes.append((min(ys), min(xs), max(ys) - min(ys), text))
        if not boxes:
            return []
        median_h = sorted(b[2] for b in boxes)[len(boxes) // 2] or 1
        boxes.sort(key=lambda b: (round(b[0] / (median_h * 0.7)), b[1]))
        return [repair_line(b[3]) for b in boxes if b[3].strip()]
