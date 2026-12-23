"""Nuqta-Arabic-OCR-0.8B adapter (SalahALHaismawi/Nuqta-Arabic-OCR-0.8B).

A small vision-language model that transcribes a whole card, Arabic and Latin text together.
It returns one flowing string, so the text is cut back into label/value lines for id_docs.
"""
from __future__ import annotations

import os
import re
import threading
from typing import Any

from PIL import Image

REPO = os.getenv("NUQTA_MODEL_ID", "SalahALHaismawi/Nuqta-Arabic-OCR-0.8B")
PROMPT = ("Transcribe the Arabic text in this image exactly as written. "
          "Include only the diacritics (tashkeel) that are visible in the image.")
MAX_PIXELS = 2_400_000

_ARABIC = r"\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF"
_LABELS = (
    r"License\s+No\.?|Licen[cs]e\s+Number|Name|Nationality|Date\s+of\s+Birth|Issue\s+Date|Expiry\s+Date|Expiration\s+Date|"
    r"Place\s+of\s+Issue|Place\s+of\s+Birth|Licensing\s+Authority|Passport\s+No\.?|Surname|Given\s+names?|Sex|Class|"
    r"Date\s+of\s+Issue|Date\s+of\s+Expiry|ID\s+No\.?|DOB|EXP|ISS|DLN|Address|Authority|Code|Type"
)


def text_to_lines(text: str) -> list[str]:
    """Cut the flowing transcription into one line per Latin/Arabic run and per printed label."""
    text = re.sub(r"<img>.*?</img>|</?img\s*/?>|<[^>\n]{1,40}>", " ", text, flags=re.S | re.I)  # drop picture placeholders such as <img>image here</img>
    pieces: list[str] = []
    for chunk in text.splitlines():
        pieces += re.findall(rf"[{_ARABIC}][{_ARABIC}\s\d.,:/\-]*|[^{_ARABIC}]+", chunk)
    lines: list[str] = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        # a new line before every printed English label that follows other text
        piece = re.sub(rf"(?<=\S)\s+(?=(?:{_LABELS})\b)", "\n", piece, flags=re.I)
        lines += [p.strip() for p in piece.splitlines() if p.strip()]
    return lines


class NuqtaEngine:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        if os.getenv("NUQTA_DTYPE", "").lower() in {"bfloat16", "bf16"}:  # halves memory on small servers
            self._dtype = torch.bfloat16
        if self.device == "cpu":
            torch.set_num_threads(max(1, os.cpu_count() or 4))
        self._processor = AutoProcessor.from_pretrained(REPO)
        self._model = AutoModelForImageTextToText.from_pretrained(
            REPO, dtype=self._dtype, device_map="cuda" if self.device == "cuda" else None
        ).eval()

    def ready(self) -> bool:
        return True

    def read(self, image: Image.Image) -> str:
        """Raw transcription of one image."""
        import torch

        image = image.convert("RGB")
        w, h = image.size
        if (max(w, h) <= 2 * min(w, h) and min(w, h) >= 450) or w * h > MAX_PIXELS:
            k = (MAX_PIXELS / (w * h)) ** 0.5
            image = image.resize((max(32, int(w * k)), max(32, int(h * k))), Image.Resampling.LANCZOS)
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]
        with self._lock, torch.inference_mode():
            inputs = self._processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                return_tensors="pt", enable_thinking=False,
            ).to(self._model.device)
            out = self._model.generate(
                **inputs, max_new_tokens=int(os.getenv("NUQTA_MAX_NEW_TOKENS", "350")),
                max_time=float(os.getenv("GRANITE_MAX_SECONDS", "150")), do_sample=False,
            )
            return self._processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def read_lines(self, image: Image.Image) -> list[str]:
        return text_to_lines(self.read(image))
