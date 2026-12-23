"""IBM Granite-Docling adapter.

Runs ibm-granite/granite-docling-v2-500m in-process (needs the Granite virtualenv) or, when
GRANITE_REMOTE_URL is set, forwards the image to a GPU copy of ``scripts/granite_server.py``
(for example on Colab). Both return the model's raw DocLang string.
"""

from __future__ import annotations

import io
import os
import re
import threading
from typing import Any

from PIL import Image

MODEL_ID = os.getenv("GRANITE_MODEL_ID", "ibm-granite/granite-docling-v2-500m")
try:
    MAX_NEW_TOKENS = max(64, min(int(os.getenv("GRANITE_MAX_NEW_TOKENS", "700")), 16384))
except ValueError:
    MAX_NEW_TOKENS = 700


class GraniteEngine:
    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or MODEL_ID
        self.remote_url = os.getenv("GRANITE_REMOTE_URL", "").rstrip("/")
        self._lock = threading.Lock()  # one generation at a time; the model is not thread-safe
        self._ready = False
        self.device = "remote" if self.remote_url else "cpu"
        if self.remote_url:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        cuda = torch.cuda.is_available()
        self.device = "cuda" if cuda else "cpu"
        self._dtype = torch.bfloat16 if cuda else torch.float32  # CPUs lack fast bf16
        if os.getenv("GRANITE_DTYPE", "").lower() in {"bfloat16", "bf16"}:  # halves memory on small servers
            self._dtype = torch.bfloat16
        if not cuda:
            torch.set_num_threads(max(1, os.cpu_count() or 4))
        # Image splitting multiplies the image tokens; ID cards are small and need one tile.
        self._processor = AutoProcessor.from_pretrained(self.model_id, do_image_splitting=cuda)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, dtype=self._dtype, device_map="cuda" if cuda else None
        ).eval()
        self._ready = True

    def ready(self) -> bool:
        if self.remote_url:
            try:
                import httpx

                return httpx.get(f"{self.remote_url}/health", timeout=4).json().get("status") == "ok"
            except Exception:
                return False
        return self._ready

    def read(self, image: Image.Image) -> str:
        """Return the raw DocLang text for one image."""
        if self.remote_url:
            import httpx

            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, "JPEG", quality=92)
            response = httpx.post(
                f"{self.remote_url}/read", content=buffer.getvalue(),
                headers={"Content-Type": "image/jpeg"}, timeout=600,
            )
            response.raise_for_status()
            return str(response.json()["doclang"])

        import torch

        image = image.convert("RGB")
        # Normalize to ~1000 px on the long edge: small thumbnails are enlarged so text is
        # legible, large photos are reduced to cut image tokens.
        if abs(max(image.size) - 1000) > 100:
            scale = 1000 / max(image.size)
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "<doclang>"},
        ]}]
        with self._lock, torch.inference_mode():
            def prepare(fine_route: bool = False):
                return self._processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                    return_tensors="pt", processor_kwargs={"fine_route": fine_route},
                ).to(self._model.device, dtype=self._dtype)

            inputs = prepare()
            # The density router picks 64 or 256 tokens per tile; dense pages get the fine route.
            try:
                if self._model.model.predict_fine_route(inputs["pixel_values"], inputs["pixel_attention_mask"])[0]:
                    inputs = prepare(True)
            except (AttributeError, ValueError):  # the 2B model has no density router
                pass
            output = self._model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, max_time=float(os.getenv("GRANITE_MAX_SECONDS", "150")), do_sample=False)
            text = self._processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        return text.removesuffix(self._processor.tokenizer.eos_token)


def doclang_to_lines(doclang: str) -> list[str]:
    """Strip DocLang markup (location tokens, structure tags) and return text lines in order."""
    text = re.sub(r"<(?:loc|location)[_\w]*>|<\|[^>]*\|>", "", doclang)
    text = re.sub(r"</?(?:text|paragraph|section_header|title|caption|list_item|key_value|value|key|field|page_header|page_footer|table|row|cell|fcel|ecel|nl|br)[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return [line for line in lines if line]
