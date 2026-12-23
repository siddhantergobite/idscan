from __future__ import annotations

import asyncio
import html
import io
import logging
import os
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

try:
    import pillow_avif  # noqa: F401
except ImportError:
    pass

try:
    import pypdfium2 as pdfium
except ImportError:  # pragma: no cover - reported as an API error if missing
    pdfium = None


APP_TITLE = "Local Card Extraction Service"
REQUESTED_RECOGNIZER_DEVICE = os.getenv("INDIC_OCR_RECOGNIZER_DEVICE", "cpu").strip().lower()
RECOGNIZER_DEVICE = REQUESTED_RECOGNIZER_DEVICE if REQUESTED_RECOGNIZER_DEVICE in {"cpu", "gpu"} else "cpu"
LAYOUT_DEVICE = os.getenv("INDIC_OCR_LAYOUT_DEVICE", "cpu").strip() or "cpu"
USE_GRANITE = True
OCR_MODE = "granite-docling" if USE_GRANITE else f"indic-ocr-vllm-{RECOGNIZER_DEVICE}"
try:
    REQUESTED_CPU_THREADS = int(os.getenv("CARD_OCR_CPU_THREADS", "4"))
except ValueError:
    REQUESTED_CPU_THREADS = 4
CPU_THREADS = max(1, min(REQUESTED_CPU_THREADS, os.cpu_count() or 4))
try:
    REQUESTED_VLLM_WORKERS = int(os.getenv("CARD_OCR_VLLM_WORKERS", "2"))
except ValueError:
    REQUESTED_VLLM_WORKERS = 2
VLLM_WORKERS = max(1, min(REQUESTED_VLLM_WORKERS, 8))
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_PDF_PAGES = 20
PDF_RENDER_MAX_EDGE = 2200
ALLOWED_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff",
    ".heic", ".heif", ".avif",
}
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

app = FastAPI(title=APP_TITLE, docs_url=None, redoc_url=None)
logger = logging.getLogger(__name__)
# Let the local vLLM server combine crop requests from a couple of pages into
# continuous batches. Limit page-level concurrency to keep CPU and memory bounded.
_analysis_slots = asyncio.Semaphore(1 if os.getenv("OCR_ENGINE", "granite").strip().lower() != "indic" else 2)
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
_indic_engine: Any = None
_indic_engine_error: str | None = None
_indic_engine_initializing = False
_indic_engine_lock = threading.RLock()


TYPE_LABELS = {
    "aadhaar": "Aadhaar card",
    "pan": "PAN card",
    "voter_id": "Voter ID",
    "payment_card": "Payment card",
    "driving_license": "Driving licence",
}

NAME_LABELS = (
    r"\bCARDHOLDER(?:\s+NAME)?\b", r"\bNAME\s+ON\s+CARD\b", r"\bFULL\s+NAME\b",
    r"\bNAME\b", r"NOMBRE", r"नाम", r"नाव", r"নাম", r"ಹೆಸರು", r"નામ",
    r"பெயர்", r"పేరు", r"പേര്", r"ନାମ", r"ਨਾਮ",
)
FATHER_NAME_LABELS = (
    r"FATHER'?S\s+NAME", r"पिता\s*का\s*नाम", r"वडिलांचे\s*नाव", r"পিতার\s*নাম",
    r"ತಂದೆಯ\s*ಹೆಸರು", r"પિતાનું\s*નામ", r"தந்தையின்\s*பெயர்", r"తండ్రి\s*పేరు",
    r"അച്ഛന്റെ\s*പേര്", r"ପିତାଙ୍କ\s*ନାମ", r"ਪਿਤਾ\s*ਦਾ\s*ਨਾਮ",
)
HUSBAND_NAME_LABELS = (
    r"HUSBAND'?S\s+NAME", r"पतीचे\s*नाव", r"স্বামীর\s*নাম", r"ಗಂಡನ\s*ಹೆಸರು",
    r"પતિનું\s*નામ", r"கணவர்\s*பெயர்", r"భర్త\s*పేరు", r"ഭർത്താവിന്റെ\s*പേര്",
)
RELATIVE_NAME_LABELS = FATHER_NAME_LABELS + HUSBAND_NAME_LABELS + (
    r"MOTHER'?S\s+NAME", r"RELATIVE'?S\s+NAME",
)
DATE_LABELS = (
    r"\bDOB\b", r"DATE\s+OF\s+BIRTH", r"जन्म\s*(?:तिथि|तारीख)", r"জন্ম\s*তারিখ",
    r"ಜನ್ಮ\s*ದಿನಾಂಕ", r"જન્મ\s*તારીખ", r"பிறந்த\s*தேதி", r"పుట్టిన\s*తేదీ",
    r"ജനന\s*ത്തീയതി", r"ଜନ୍ମ\s*ତାରିଖ",
)
OTHER_FIELD_LABELS = NAME_LABELS + RELATIVE_NAME_LABELS + DATE_LABELS + (
    r"\bGENDER\b", r"\bSEX\b", r"\bADDRESS\b", r"पता", r"पत्ता", r"ঠিকানা",
    r"ವಿಳಾಸ", r"સરનામું", r"முகவரி", r"చిరునామా", r"വിലാസം", r"ଠିକଣା", r"ਪਤਾ",
)

OTHER_FIELD_LABELS += (
    r"\bDATE\s+OF\s+FIRST\s+ISSUE\b", r"\bISSUE\s+DATE\b", r"\bVALIDITY\b",
    r"\bBLOOD\s+GROUP\b", r"\bORGAN\s+DONOR\b", r"\bDONOR\b",
)

DRIVING_LICENSE_TITLE_RE = re.compile(r"\bDRIVING\s+LICEN[CS]E\b|\bMOTOR\s+VEHICLE\s+DRIVING\s+LICEN[CS]E\b", re.I)
DRIVING_LICENSE_RE = re.compile(
    r"(?<![A-Z0-9])[A-Z]{2}\s*[-/]?\s*\d{2,4}\s*[-/]?\s*(?:19|20)\d{2}\s*[-/]?\s*\d{4,8}(?![A-Z0-9])",
    re.I,
)
DRIVING_LICENSE_RELATIVE_LABELS = (
    r"\bSON\s*/?\s*DAUGHTER\s*/?\s*WIFE\s+OF\b", r"\bS\s*/\s*O\b", r"\bD\s*/\s*O\b", r"\bW\s*/\s*O\b",
)
DRIVING_LICENSE_FIRST_ISSUE_DATE_LABELS = (r"\bDATE\s+OF\s+FIRST\s+ISSUE\b",)
DRIVING_LICENSE_ISSUE_DATE_LABELS = (
    r"\bDATE\s+OF\s+ISSUE\b", r"\bISSUE\s+DATE\b",
)
DRIVING_LICENSE_VALIDITY_LABELS = (
    r"\bVALIDITY\b(?:\s*\(\s*(?:NT|TR)\s*\))?", r"\bVALID\s*(?:UNTIL|UPTO|TILL|THROUGH)\b",
)
DRIVING_LICENSE_VALIDITY_NT_LABELS = (r"\bVALIDITY\s*\(\s*NT\s*\)", r"\bVALIDITY\s+NT\b")
DRIVING_LICENSE_VALIDITY_TR_LABELS = (r"\bVALIDITY\s*\(\s*TR\s*\)", r"\bVALIDITY\s+TR\b")
ADDRESS_LABELS = (
    r"\b(?:RESIDENTIAL\s+)?ADDRESS\b", "\u092A\u0924\u093E", "\u092A\u0924\u094D\u0924\u093E",
    "\u09A0\u09BF\u0995\u09BE\u09A8\u09BE", "\u0CB5\u0CBF\u0CB3\u0CBE\u0CB8",
    "\u0AB8\u0AB0\u0AA8\u0ABE\u0AAE\u0AC1\u0A82", "\u0BAE\u0BC1\u0B95\u0BB5\u0BB0\u0BBF",
    "\u0C1A\u0C3F\u0C30\u0C41\u0C28\u0C3E\u0C2E\u0C3E", "\u0D35\u0D3F\u0D32\u0D3E\u0D38\u0D02",
    "\u0B20\u0B3F\u0B15\u0B23\u0B3E", "\u0A2A\u0A24\u0A3E",
)
ADDRESS_STOP_LABEL_RE = re.compile(
    r"\b(?:DATE\s+OF\s+FIRST\s+ISSUE|DATE\s+OF\s+ISSUE|ISSUE\s+DATE|DATE\s+OF\s+BIRTH|DOB|"
    r"YEAR\s+OF\s+BIRTH|VALIDITY|VALID\s+(?:FROM|UNTIL|UPTO|TILL|THROUGH)|BLOOD\s+GROUP|"
    r"ORGAN\s+DONOR|DONOR|SON\s*/?\s*DAUGHTER\s*/?\s*WIFE\s+OF|S\s*/\s*O|D\s*/\s*O|W\s*/\s*O|FATHER'?S\s+NAME|"
    r"HUSBAND'?S\s+NAME|MOTHER'?S\s+NAME|NAME|DL\s*(?:NO\.?|NUMBER)|SIGNATURE)\b",
    re.I,
)

EXCLUDED_NAME_WORDS = {
    "GOVT", "GOVERNMENT", "INDIA", "GOVERNMENTOFINDIA", "INCOME", "TAX",
    "DEPARTMENT", "PERMANENT", "ACCOUNT", "NUMBER", "CARD", "VISA",
    "MASTERCARD", "MASTER", "RUPAY", "AMEX", "CREDIT", "DEBIT", "GLOBAL",
    "CLASSIC", "SIGNATURE", "PLATINUM", "ELECTOR", "VOTER", "IDENTITY",
    "ELECTION", "COMMISSION", "AADHAAR", "UIDAI", "SBI", "BANK", "STATE",
    "THRU", "VALID", "THROUGH", "DOB", "DATE", "BIRTH", "FATHER", "MOTHER",
    "MALE", "FEMALE", "INDIAN", "REPUBLIC", "THE", "PAYPAL", "CUSTOMER", "PREPAID",
    "VALUED", "CARDHOLDER", "ONLY", "UNITED", "STATES", "WORLD", "WALLET", "ISSUED",
}

PAN_RE = re.compile(r"(?<![A-Z0-9])[A-Z]{5}\s*\d{4}\s*[A-Z](?![A-Z0-9])", re.I)
VOTER_RE = re.compile(r"(?<![A-Z0-9])[A-Z]{3}\s*[-/]?\s*\d{7}(?!\d)", re.I)
AADHAAR_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){11}\d(?!\d)")
CARD_RE = re.compile(r"(?<!\d)(?:\d[\t -]?){12,18}\d(?!\d)")
DATE_RE = re.compile(r"\b(0?[1-9]|1[0-2])\s*[/.-]\s*(\d{2}|\d{4})\b")
DOB_RE = re.compile(r"\b(\d{1,2})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(\d{2,4})\b")
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
VID_RE = re.compile(r"\bVID\b\s*[:#-]?\s*((?:\d[\s-]?){15}\d)\b", re.I)

# Local-script title anchors cover common Indian card headings that may not
# include an English translation in the OCR result. These labels improve type
# identification; the OCR transcript remains the source for extracted values.
AADHAAR_TITLE_ALIASES = (
    "आधार", "আধার", "આધાર", "ಆಧಾರ್", "ஆதார்", "ఆధార్", "ആധാർ", "ਆਧਾਰ", "ଆଧାର",
)
VOTER_TITLE_RE = re.compile(
    r"मतदाता\s*पहचान\s*पत्र|निर्वाचन\s*आयोग|"
    r"ভোটার\s*পরিচয়\s*পত্র|নির্বাচন\s*কমিশন|"
    r"મતદાર\s*ઓળખ\s*પત્ર|ચૂંટણી\s*પંચ|"
    r"ಮತದಾರರ\s*ಗುರುತಿನ\s*ಚೀಟಿ|ಚುನಾವಣಾ\s*ಆಯೋಗ|"
    r"வாக்காளர்\s*அடையாள\s*அட்டை|தேர்தல்\s*ஆணையம்|"
    r"ఓటరు\s*గుర్తింపు\s*కార్డు|ఎన్నికల\s*సంఘం|"
    r"വോട്ടർ\s*തിരിച്ചറിയൽ\s*കാർഡ്|തിരഞ്ഞെടുപ്പ്\s*കമ്മീഷൻ|"
    r"ਵੋਟਰ\s*ਸ਼ਨਾਖਤੀ\s*ਕਾਰਡ|ਚੋਣ\s*ਕਮਿਸ਼ਨ|"
    r"ଭୋଟର\s*ପରିଚୟ\s*ପତ୍ର|ନିର୍ବାଚନ\s*ଆୟୋଗ",
    re.I,
)
AADHAAR_TITLE_ALIASES = (*AADHAAR_TITLE_ALIASES, "आम आदमी का अधिकार")
DRIVING_LICENSE_TITLE_ALIASES = (
    "ड्राइविंग लाइसेंस", "चालक अनुज्ञप्ति", "ড্রাইভিং লাইসেন্স", "ડ્રાઇવિંગ લાઇસન્સ",
    "ಚಾಲನಾ ಪರವಾನಗಿ", "ஓட்டுநர் உரிமம்", "డ్రైవింగ్ లైసెన్స్", "ഡ്രൈവിംഗ് ലൈസൻസ്",
    "ਡਰਾਈਵਿੰਗ ਲਾਇਸੰਸ", "ଡ୍ରାଇଭିଂ ଲାଇସେନ୍ସ",
)


# The three selectable readers. The UI only shows "Model 1/2/3"; the names stay on the server.
MODEL_CHOICES = {
    "1": ("granite", "ibm-granite/granite-docling-v2-500m"),
    "2": ("nuqta", None),
}
_model_engines: dict[str, Any] = {}
_model_engines_lock = threading.Lock()


_default_unloaded = False  # True once Model 1 was dropped from memory to make room for Model 2


def _unload_other_models(keep: str) -> None:
    """With ONE_MODEL_AT_A_TIME=1 (small servers) free the other model before loading this one."""
    global _indic_engine, _default_unloaded
    import gc

    if keep != "1" and _indic_engine is not None:
        _indic_engine = None
        _default_unloaded = True
    for key in [k for k in _model_engines if k != keep]:
        del _model_engines[key]
    gc.collect()


def get_model_engine(choice: str) -> Any:
    """Return the engine for Model 1/2, loading it the first time it is chosen."""
    global _default_unloaded
    if choice not in MODEL_CHOICES:
        choice = "1"
    one_at_a_time = os.getenv("ONE_MODEL_AT_A_TIME", "0") == "1"
    if choice == "1":
        if one_at_a_time and _model_engines:
            with _model_engines_lock:
                _unload_other_models("1")
        _default_unloaded = False
        return get_indic_engine()  # the default model, also warmed up at startup
    with _model_engines_lock:
        if one_at_a_time:
            _unload_other_models(choice)
        if choice not in _model_engines:
            kind, model_id = MODEL_CHOICES[choice]
            if kind == "nuqta":
                from .nuqta_engine import NuqtaEngine

                _model_engines[choice] = NuqtaEngine()
            else:
                from .granite_engine import GraniteEngine

                _model_engines[choice] = GraniteEngine(model_id)
        return _model_engines[choice]


def get_indic_engine() -> Any:
    """Load the active OCR engine once (Granite-Docling by default, IndicOCR with OCR_ENGINE=indic). A failed gated/model setup is cached until restart."""
    global _indic_engine, _indic_engine_error
    if _indic_engine is not None:
        return _indic_engine
    with _indic_engine_lock:
        if _indic_engine is not None:
            return _indic_engine
        if _indic_engine_error:
            raise RuntimeError(_indic_engine_error)
        try:
            if USE_GRANITE:
                from .granite_engine import GraniteEngine

                _indic_engine = GraniteEngine()
                return _indic_engine
            from .indic_ocr_engine import IndicOCREngine

            _indic_engine = IndicOCREngine(
                cpu_threads=CPU_THREADS,
                recognizer_workers=VLLM_WORKERS,
                vllm_url=os.getenv("INDIC_OCR_VLLM_URL", "http://127.0.0.1:8000/v1"),
                vllm_model=os.getenv("INDIC_OCR_VLLM_MODEL", "indic_ocr"),
            )
        except Exception as exc:
            reason = str(exc).lower()
            if any(term in reason for term in ("gated", "401", "403", "unauthorized", "access denied")):
                _indic_engine_error = (
                    "Hugging Face requires access to bodhan-ai/indic-ocr. Sign in to Hugging Face, "
                    "accept that model's access terms, run `hf auth login` in this Python "
                    "environment, then restart the OCR service. No alternate OCR model is used."
                )
            elif isinstance(exc, ModuleNotFoundError) or "python 3.12" in reason or "dependencies are missing" in reason:
                _indic_engine_error = (
                    "IndicOCR needs the Python 3.12 CPU requirements. Create the backend "
                    "environment with Python 3.12 and install backend/requirements.txt."
                )
            else:
                detail = str(exc).strip().replace("\r", " ").replace("\n", " ")
                _indic_engine_error = (
                    "IndicOCR could not initialize on this computer. "
                    f"{type(exc).__name__}: {detail[:240]}"
                )
            logger.exception("IndicOCR initialization failed")
            raise RuntimeError(_indic_engine_error) from exc
    return _indic_engine


def luhn_valid(number: str) -> bool:
    digits = [int(character) for character in number]
    total = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def clean_line(value: str) -> str:
    value = re.sub(r"\s+", " ", str(value or "")).strip()
    value = value.replace("\u0928\u093F\u0930\u094D\u0935\u093E\u0902\u091A\u0928", "\u0928\u093F\u0930\u094D\u0935\u093E\u091A\u0928")
    value = value.replace("\u0928\u093F\u0935\u0930\u094D\u091A\u0928", "\u0928\u093F\u0930\u094D\u0935\u093E\u091A\u0928")
    return value.strip(" :;|??")


def get_line_texts(records: list[dict[str, Any]]) -> list[str]:
    return [clean_line(record["text"]) for record in records if clean_line(record.get("text", ""))]


def card_number_candidates(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for record in records:
        for match in CARD_RE.finditer(record["text"]):
            number = re.sub(r"\D", "", match.group())
            if 13 <= len(number) <= 19:
                candidate = {**record, "number": number, "luhn": luhn_valid(number)}
                found[number] = candidate
    return sorted(found.values(), key=lambda item: (item["luhn"], len(item["number"])), reverse=True)


def classify(records: list[dict[str, Any]]) -> tuple[list[str], dict[str, int], list[dict[str, Any]]]:
    text = "\n".join(get_line_texts(records))
    upper = text.upper()
    compact = re.sub(r"[^A-Z0-9]", "", upper)
    scores = {"aadhaar": 0, "pan": 0, "voter_id": 0, "payment_card": 0, "driving_license": 0}
    cards = card_number_candidates(records)

    has_aadhaar_label = any(token in upper for token in (
        "AADHAAR", "AADHAR", "ADHAR", "UIDAI", "UNIQUE IDENTIFICATION",
    )) or any(alias in text for alias in AADHAAR_TITLE_ALIASES)
    if has_aadhaar_label:
        scores["aadhaar"] += 7
    has_aadhaar_number = bool(AADHAAR_RE.search(text))
    if has_aadhaar_number:
        scores["aadhaar"] += 3
    has_india_issuer = bool(re.search(
        r"\bGOV(?:ERNMENT|T)?\s+OF\s+INDIA\b|भारत\s*सरकार|"
        r"ভারত\s*সরকার|ભારત\s*સરકાર|ಭಾರತ\s*ಸರ್ಕಾರ|"
        r"இந்திய\s*அரசு|భారత\s*ప్రభుత్వం|ഇന്ത്യാ\s*ഗവൺമെന്റ്|"
        r"ਭਾਰਤ\s*ਸਰਕਾਰ|ଭାରତ\s*ସରକାର",
        upper + " " + text,
        re.I,
    ))
    has_birth_year_label = bool(re.search(
        r"YEAR\s+OF\s+BIRTH|जन्म\s*वर्ष|জন্ম\s*সাল|જન્મ\s*વર્ષ|"
        r"ಜನ್ಮ\s*ವರ್ಷ|பிறந்த\s*ஆண்டு|పుట్టిన\s*సంవత్సరం|"
        r"ജനന\s*വർഷം|ਜਨਮ\s*ਸਾਲ|ଜନ୍ମ\s*ବର୍ଷ",
        upper + " " + text,
        re.I,
    ))
    if has_india_issuer and has_aadhaar_number:
        scores["aadhaar"] += 4
    if has_birth_year_label and has_aadhaar_number:
        scores["aadhaar"] += 2
    if has_india_issuer and has_birth_year_label:
        scores["aadhaar"] += 1

    if "PERMANENT ACCOUNT NUMBER" in upper:
        scores["pan"] += 8
    elif re.search(r"\bPAN\b", upper):
        scores["pan"] += 5
    if PAN_RE.search(upper) or PAN_RE.search(compact):
        scores["pan"] += 7

    if any(token in upper for token in ("VOTER ID", "VOTER IDENTITY", "ELECTOR", "ELECTION COMMISSION", "EPIC")):
        scores["voter_id"] += 7
    if VOTER_TITLE_RE.search(text):
        scores["voter_id"] += 7
    if VOTER_RE.search(upper) or VOTER_RE.search(compact):
        scores["voter_id"] += 4

    if DRIVING_LICENSE_TITLE_RE.search(upper) or any(alias in text for alias in DRIVING_LICENSE_TITLE_ALIASES):
        scores["driving_license"] += 10
    elif "DRIVING" in upper and re.search(r"\bLICEN[CS]", upper):
        scores["driving_license"] += 8
    if DRIVING_LICENSE_RE.search(upper) or DRIVING_LICENSE_RE.search(compact):
        scores["driving_license"] += 6

    if cards:
        scores["payment_card"] += 6 if any(item["luhn"] for item in cards) else 2
    if any(token in upper for token in ("VALID THRU", "VALID THROUGH", "GOOD THRU", "MASTERCARD", "MASTER CARD", "VISA", "RUPAY", "AMERICAN EXPRESS", "DEBIT", "CREDIT")):
        scores["payment_card"] += 4
    # Prepaid/gift cards can omit a network or debit/credit label, but their
    # printed "cardholder" line is still a strong payment-card clue.
    if re.search(r"\bCARD\s*HOLDER\b|\bCARDHOLDER\b", upper):
        scores["payment_card"] += 4

    thresholds = {"aadhaar": 6, "pan": 6, "voter_id": 6, "payment_card": 4, "driving_license": 6}
    identity_types = [name for name in ("aadhaar", "pan", "voter_id", "driving_license") if scores[name] >= thresholds[name]]
    # The uploaded file is treated as one card/document. Strong identity-card
    # anchors take precedence over incidental bank-card text in the background.
    detected = identity_types or (["payment_card"] if scores["payment_card"] >= thresholds["payment_card"] else [])
    return detected, scores, cards


def record_y(record: dict[str, Any]) -> float | None:
    if record.get("geometry_reliable") is False:
        return None
    value = record.get("center_y")
    return float(value) if isinstance(value, (int, float)) else None


def nearest_name(records: list[dict[str, Any]], anchor: dict[str, Any] | None) -> str | None:
    labeled_name = labelled_value(
        records,
        NAME_LABELS,
        exclude_labels=RELATIVE_NAME_LABELS,
        validator=is_name_candidate,
    )
    if labeled_name:
        return labeled_name

    candidates = []
    for record in records:
        value = clean_line(record["text"])
        if not is_name_candidate(value):
            continue
        if anchor and record.get("page_index") != anchor.get("page_index"):
            continue
        if any(
            re.search("|".join(RELATIVE_NAME_LABELS), other["text"], re.I)
            and other.get("page_index") == record.get("page_index")
            and record_y(other) is not None
            and record_y(record) is not None
            and abs(record_y(other) - record_y(record)) / (record.get("page_height") or 1) <= 0.12
            for other in records
        ):
            continue
        y = record_y(record)
        anchor_y = record_y(anchor) if anchor else None
        distance = abs(y - anchor_y) if y is not None and anchor_y is not None else 0.0
        page_height = record.get("page_height") or 1
        candidates.append((distance, value))
    if not candidates:
        return None
    local_candidates = [candidate for candidate in candidates if not anchor or candidate[0] / (anchor.get("page_height") or 1) <= 0.27]
    return min(local_candidates or candidates, key=lambda candidate: candidate[0])[1]


def is_name_candidate(value: str) -> bool:
    value = clean_line(value)
    if len(value) > 72:
        return False
    if not value or any(
        not (character.isspace() or character in " .'-’" or unicodedata.category(character)[0] in {"L", "M"})
        for character in value
    ):
        return False
    letters = [character for character in value if unicodedata.category(character).startswith("L")]
    if not letters:
        return False
    supported_scripts = (
        "LATIN", "DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL",
        "TELUGU", "KANNADA", "MALAYALAM", "ARABIC", "OL CHIKI", "MEETEI MAYEK",
    )
    if any(not unicodedata.name(character, "").startswith(supported_scripts) for character in letters):
        return False
    tokens = [token for token in re.split(r"[\s.'’\-]+", value) if token]
    if not tokens or len(tokens) > 6:
        return False
    latin_tokens = [token.upper() for token in tokens if any("LATIN" in unicodedata.name(char, "") for char in token)]
    if latin_tokens and all(any("LATIN" in unicodedata.name(char, "") for char in token) for token in letters):
        if not any(len(token) >= 3 for token in latin_tokens) or any(token in EXCLUDED_NAME_WORDS for token in latin_tokens):
            return False
    if any(re.fullmatch(pattern, value, re.I) for pattern in NAME_LABELS):
        return False
    return True


def normalize_person_name(value: str) -> str:
    """Undo common OCR punctuation splits without changing the source transcript."""
    value = clean_line(value)
    value = re.sub(r"(?<=[A-Za-z])\.(?=[A-Za-z])", " ", value)
    return re.sub(r"\s+", " ", value).strip(" .,:;|-")


def is_payment_name_candidate(value: str) -> bool:
    value = normalize_person_name(value)
    if not is_name_candidate(value):
        return False
    tokens = [token for token in re.split(r"[\s.'’\-]+", value) if any(char.isalpha() for char in token)]
    # Payment cards rarely print a one-token holder name; OCR fragments such as
    # "THMU" should not be promoted to a person name without a label.
    return len(tokens) >= 2 or (len(tokens) == 1 and len(tokens[0]) >= 5)


def labelled_date(records: list[dict[str, Any]], labels: tuple[str, ...], pattern: re.Pattern[str]) -> str | None:
    label_re = re.compile("|".join(labels), re.I)
    candidates: list[tuple[tuple[float, ...], str]] = []
    for index, anchor in enumerate(records):
        line = clean_line(anchor.get("text", ""))
        label_match = label_re.search(line)
        if not label_match:
            continue
        inline_date = pattern.search(line[label_match.end():]) or pattern.search(line)
        if inline_date:
            candidates.append(((0.0, 0.0, -float(anchor.get("score", 0.0) or 0.0)), re.sub(r"\s+", "", inline_date.group())))
            continue

        anchor_box = box_bounds(anchor)
        for candidate_index, record in enumerate(records):
            if candidate_index == index or record.get("page_index") != anchor.get("page_index"):
                continue
            date_match = pattern.search(clean_line(record.get("text", "")))
            if not date_match:
                continue
            value = re.sub(r"\s+", "", date_match.group())
            candidate_box = box_bounds(record)
            if not anchor_box or not candidate_box:
                continue
            ax1, ay1, ax2, ay2 = anchor_box
            cx1, cy1, cx2, cy2 = candidate_box
            page_height = anchor.get("page_height") or 1
            page_width = anchor.get("page_width") or page_height
            vertical_overlap = max(0.0, min(ay2, cy2) - max(ay1, cy1))
            vertical_gap = max(0.0, cy1 - ay2, ay1 - cy2) / page_height
            center_dx = abs((cx1 + cx2) / 2 - (ax1 + ax2) / 2) / page_width
            same_row = vertical_overlap > 0 or abs((cy1 + cy2 - ay1 - ay2) / 2) / page_height <= 0.018
            below_label = cy1 >= ay1 and vertical_gap <= 0.12 and center_dx <= 0.5
            right_of_label = cx1 >= ax2 - page_width * 0.02 and vertical_gap <= 0.025
            if same_row and center_dx <= 0.65:
                rank = (1.0, vertical_gap, center_dx)
            elif below_label:
                rank = (2.0, vertical_gap, center_dx)
            elif right_of_label:
                rank = (1.0, vertical_gap, center_dx)
            else:
                continue
            candidates.append((rank, value))

    if candidates:
        return min(candidates, key=lambda candidate: candidate[0])[1]

    # Text-only models may not return boxes, so keep a bounded sequential fallback.
    lines = get_line_texts(records)
    for index, line in enumerate(lines):
        if label_re.search(line):
            match = pattern.search(" ".join(lines[index:index + 4]))
            if match:
                return re.sub(r"\s+", "", match.group())
    return None


def box_bounds(record: dict[str, Any]) -> tuple[float, float, float, float] | None:
    if record.get("geometry_reliable") is False:
        return None
    try:
        points = np.asarray(record.get("box"), dtype=float).reshape(-1, 2)
        return float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())
    except (TypeError, ValueError, IndexError):
        return None


def labelled_value(
    records: list[dict[str, Any]],
    labels: tuple[str, ...],
    exclude_labels: tuple[str, ...] = (),
    validator: Any | None = None,
) -> str | None:
    label_re = re.compile("|".join(labels), re.I)
    other_label_re = re.compile(
        r"\b(?:DOB|YEAR\s+OF\s+BIRTH|VALID\s*(?:THRU|THROUGH)|DATE\s+OF\s+ISSUE|ISSUE\s+DATE|VID|AADHAAR|PAN)\b|"
        + "|".join(OTHER_FIELD_LABELS),
        re.I,
    )
    excluded_re = re.compile("|".join(exclude_labels), re.I) if exclude_labels else None

    def accepted(value: str) -> bool:
        value = clean_line(value)
        if validator in (is_name_candidate, is_payment_name_candidate):
            value = normalize_person_name(value)
        if not value or re.fullmatch(r"[\d/.-]+", value) or other_label_re.search(value):
            return False
        return validator(value) if validator else True

    candidates: list[tuple[tuple[float, ...], str]] = []

    def add_candidate(value: str, label: str, record: dict[str, Any], direct: bool) -> None:
        value = normalize_person_name(value) if validator in (is_name_candidate, is_payment_name_candidate) else clean_line(value)
        if not accepted(value):
            return
        english_label = bool(re.search(r"[A-Za-z]", label))
        latin_value = bool(re.search(r"[A-Za-z]", value))
        if english_label and latin_value:
            language_score = 8.0
        elif english_label:
            language_score = 5.0
        elif latin_value:
            language_score = 6.0
        else:
            language_score = 4.0
        try:
            confidence = max(0.0, min(1.0, float(record.get("score", 0.0))))
        except (TypeError, ValueError):
            confidence = 0.0
        words = [
            token for token in re.split(r"[\s.'’\-]+", value)
            if any(unicodedata.category(character).startswith("L") for character in token)
        ]
        quality = min(len(words), 4) * 0.2
        candidates.append(((language_score, 2.0 if direct else 0.0, confidence, quality), value))

    for index, record in enumerate(records):
        line = clean_line(record.get("text", ""))
        if excluded_re and excluded_re.search(line):
            continue
        match = label_re.search(line)
        if not match:
            continue
        label = match.group()
        value = clean_line(line[match.end() :].lstrip(" :#-/"))
        if accepted(value):
            add_candidate(value, label, record, True)
            continue
        anchor_box = box_bounds(record)
        nearby: list[tuple[tuple[int, float, float], str]] = []
        for candidate_index, candidate_record in enumerate(records):
            if candidate_index == index or candidate_record.get("page_index") != record.get("page_index"):
                continue
            candidate = clean_line(candidate_record.get("text", ""))
            if not accepted(candidate) or label_re.search(candidate):
                continue
            candidate_box = box_bounds(candidate_record)
            if anchor_box and candidate_box:
                ax1, ay1, ax2, ay2 = anchor_box
                cx1, cy1, cx2, cy2 = candidate_box
                page_height = record.get("page_height") or 1
                page_width = record.get("page_width") or page_height
                dx = max(0.0, cx1 - ax2) / page_width
                dy = max(0.0, cy1 - ay2) / page_height
                vertical_overlap = max(0.0, min(ay2, cy2) - max(ay1, cy1))
                if cx1 >= ax2 - page_width * 0.02 and vertical_overlap > 0:
                    rank = (0, abs((cy1 + cy2) / 2 - (ay1 + ay2) / 2) / page_height, dx)
                elif cy1 >= ay2 - page_height * 0.015 and dy <= 0.14 and abs((cx1 + cx2) / 2 - (ax1 + ax2) / 2) / page_width <= 0.4:
                    rank = (1, dy, abs((cx1 + cx2) / 2 - (ax1 + ax2) / 2) / page_width)
                else:
                    continue
                nearby.append((rank, candidate))
            elif candidate_index > index and candidate_index - index <= 2:
                nearby.append(((2, float(candidate_index - index), 0.0), candidate))
        if nearby:
            _, nearby_value = min(nearby, key=lambda entry: entry[0])
            add_candidate(nearby_value, label, record, False)
    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate[0])[1]


def payment_cardholder(records: list[dict[str, Any]], anchor: dict[str, Any] | None) -> str | None:
    explicit = labelled_value(
        records,
        (r"\bCARDHOLDER(?:\s+NAME)?\b", r"\bCARD\s+HOLDER\b", r"\bNAME\s+ON\s+CARD\b"),
        exclude_labels=(r"FATHER'?S\s+NAME", r"MOTHER'?S\s+NAME", r"\bVALID\b", r"\bPREPAID\b"),
        validator=is_payment_name_candidate,
    )
    if explicit:
        return explicit
    if not anchor:
        return None

    candidates: list[tuple[tuple[float, float], str]] = []
    anchor_y = record_y(anchor)
    page_height = anchor.get("page_height") or 1
    anchor_index = next((
        index for index, record in enumerate(records)
        if record.get("sequence_index") == anchor.get("sequence_index")
        and record.get("page_index") == anchor.get("page_index")
    ), None)
    for record_index, record in enumerate(records):
        if record.get("page_index") != anchor.get("page_index"):
            continue
        value = normalize_person_name(clean_line(record.get("text", "")))
        if not is_payment_name_candidate(value):
            continue
        y = record_y(record)
        if y is None or anchor_y is None:
            if anchor_index is None:
                continue
            if abs(record_index - anchor_index) > 8:
                continue
            # When the OCR blocks do not have line geometry, favor text after
            # the PAN/card number and keep the search bounded to the same card.
            direction = 0.0 if record_index >= anchor_index else 1.0
            distance = float(abs(record_index - anchor_index))
            candidates.append(((direction, distance), value))
            continue
        relative_y = (y - anchor_y) / page_height
        # Unlabelled cardholder text is usually printed below the number. Do not
        # select OCR noise from the number/expiry rows as a person's name.
        if relative_y < 0.015 or relative_y > 0.38:
            continue
        try:
            confidence = float(record.get("score", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        candidates.append(((relative_y, -confidence), value))
    return min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def payment_expiry(records: list[dict[str, Any]], anchor: dict[str, Any] | None) -> str | None:
    labeled = labelled_date(
        records,
        (r"\bVALID\b", r"GOOD\s*THRU", r"EXPIR(?:Y|ES|ATION)"),
        DATE_RE,
    )
    if labeled:
        return labeled

    candidates: list[tuple[tuple[float, float], str]] = []
    anchor_index = next((
        index for index, record in enumerate(records)
        if anchor
        and record.get("sequence_index") == anchor.get("sequence_index")
        and record.get("page_index") == anchor.get("page_index")
    ), None)
    for index, record in enumerate(records):
        if anchor and record.get("page_index") != anchor.get("page_index"):
            continue
        match = DATE_RE.search(clean_line(record.get("text", "")))
        if not match:
            continue
        value = re.sub(r"\s+", "", match.group())
        y = record_y(record)
        if anchor and y is not None and record_y(anchor) is not None:
            height = record.get("page_height") or 1
            relative_y = abs(y - record_y(anchor)) / height
            if relative_y > 0.4:
                continue
            x = record.get("center_x")
            anchor_x = anchor.get("center_x")
            width = record.get("page_width") or height
            relative_x = abs(x - anchor_x) / width if x is not None and anchor_x is not None else 0.0
            candidates.append(((relative_y + relative_x * 0.25, 0.0), value))
        else:
            distance = abs(index - anchor_index) if anchor_index is not None else index
            if anchor_index is not None and distance > 8:
                continue
            candidates.append(((0.0 if index >= (anchor_index or 0) else 1.0, float(distance)), value))
    return min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def labelled_year(records: list[dict[str, Any]]) -> str | None:
    lines = get_line_texts(records)
    for index, line in enumerate(lines):
        if re.search(r"YEAR\s+OF\s+BIRTH|\bYOB\b|\u091C\u0928\u094D\u092E\s*\u0935\u0930\u094D\u0937", line, re.I):
            match = YEAR_RE.search(" ".join(lines[index : index + 2]))
            if match:
                return match.group()
    return None


def labelled_address(records: list[dict[str, Any]]) -> str | None:
    label_re = re.compile("|".join(ADDRESS_LABELS), re.I)

    def address_part(value: str) -> str:
        value = clean_line(value)
        stop = ADDRESS_STOP_LABEL_RE.search(value)
        if stop:
            value = value[: stop.start()]
        return value.strip(" \t:;,.|-–—")

    def useful_geometry(record: dict[str, Any]) -> tuple[float, float, float, float] | None:
        bounds = box_bounds(record)
        if not bounds:
            return None
        x1, y1, x2, y2 = bounds
        page_width = float(record.get("page_width") or 1)
        page_height = float(record.get("page_height") or 1)
        # The IndicOCR parser uses a full-page placeholder when no box is returned.
        if (x2 - x1) >= page_width * 0.98 and (y2 - y1) >= page_height * 0.98:
            return None
        return bounds

    for anchor_index, anchor in enumerate(records):
        line = clean_line(anchor.get("text", ""))
        match = label_re.search(line)
        if not match:
            continue

        parts: list[str] = []
        inline = address_part(line[match.end() :])
        if inline:
            parts.append(inline)

        anchor_box = useful_geometry(anchor)
        for candidate_index in range(anchor_index + 1, min(len(records), anchor_index + 5)):
            candidate_record = records[candidate_index]
            if candidate_record.get("page_index") != anchor.get("page_index"):
                break
            candidate_line = clean_line(candidate_record.get("text", ""))
            if not candidate_line:
                continue
            if label_re.search(candidate_line):
                break

            candidate_box = useful_geometry(candidate_record)
            if anchor_box and candidate_box:
                ax1, ay1, ax2, ay2 = anchor_box
                cx1, cy1, cx2, cy2 = candidate_box
                page_width = float(anchor.get("page_width") or 1)
                page_height = float(anchor.get("page_height") or 1)
                center_dx = abs((cx1 + cx2 - ax1 - ax2) / 2) / page_width
                vertical_overlap = max(0.0, min(ay2, cy2) - max(ay1, cy1))
                vertical_gap = max(0.0, cy1 - ay2, ay1 - cy2) / page_height
                same_row = vertical_overlap > 0 or abs((cy1 + cy2 - ay1 - ay2) / 2) / page_height <= 0.025
                below_label = cy1 >= ay1 and vertical_gap <= 0.24 and center_dx <= 0.58
                right_of_label = cx1 >= ax2 - page_width * 0.02 and same_row and center_dx <= 0.68
                if not (below_label or right_of_label):
                    continue
            elif candidate_index - anchor_index > 3:
                break

            stop = ADDRESS_STOP_LABEL_RE.search(candidate_line)
            value = address_part(candidate_line)
            if value:
                parts.append(value)
            if stop:
                break

        address = clean_line(" ".join(parts)).strip(" ,;:-")
        if any(character.isalpha() for character in address):
            return address[:240]
    return None


def extract_gender(records: list[dict[str, Any]]) -> str | None:
    text = " ".join(get_line_texts(records))
    if re.search(r"\bFEMALE\b|महिला|स्त्री|মহিলা|ಮಹಿಳೆ|સ્ત્રી|பெண்|స్త్రీ|സ്ത്രീ|ମହିଳା", text, re.I):
        return "Female"
    if re.search(r"\bMALE\b|पुरुष|পুরুষ|ಪುರುಷ|પુરુષ|ஆண்|పురుషుడు|പുരுஷൻ|ପୁରୁଷ", text, re.I):
        return "Male"
    return None


def first_match(pattern: re.Pattern[str], records: list[dict[str, Any]], compact: bool = False) -> tuple[str, dict[str, Any]] | None:
    for record in records:
        source = re.sub(r"[^A-Z0-9]", "", record["text"].upper()) if compact else record["text"].upper()
        match = pattern.search(source)
        if match:
            value = re.sub(r"[^A-Z0-9]", "", match.group()).upper()
            return value, record
    return None


def add_field(fields: list[dict[str, str]], key: str, value: str | None) -> None:
    if value:
        fields.append({"key": key, "value": clean_line(value)})


def extract_fields(records: list[dict[str, Any]], detected: list[str], cards: list[dict[str, Any]]) -> list[dict[str, str]]:
    fields: list[dict[str, str]] = []
    multiple = len(detected) > 1
    prefix = {
        "aadhaar": "Aadhaar: ",
        "pan": "PAN: ",
        "voter_id": "Voter ID: ",
        "payment_card": "Payment card: ",
        "driving_license": "Driving licence: ",
    }

    def add(kind: str, key: str, value: str | None) -> None:
        add_field(fields, f"{prefix[kind]}{key}" if multiple else key, value)

    if "aadhaar" in detected:
        number = first_match(AADHAAR_RE, records)
        aadhaar_value = re.sub(r"\D", "", number[0]) if number else None
        anchor = number[1] if number else None
        if aadhaar_value and len(aadhaar_value) == 12:
            aadhaar_value = " ".join(aadhaar_value[index : index + 4] for index in (0, 4, 8))
        add("aadhaar", "Aadhaar number", aadhaar_value)
        add("aadhaar", "Name", nearest_name(records, anchor))
        dob = labelled_date(records, DATE_LABELS, DOB_RE)
        add("aadhaar", "Date of birth", dob)
        add("aadhaar", "Year of birth", None if dob else labelled_year(records))
        add("aadhaar", "Gender", extract_gender(records))
        vid = first_match(VID_RE, records, compact=True)
        add("aadhaar", "Virtual ID (VID)", vid[0] if vid else None)
        add("aadhaar", "Address", labelled_address(records))

    if "pan" in detected:
        pan = first_match(PAN_RE, records, compact=True)
        add("pan", "PAN number", pan[0] if pan else None)
        add("pan", "Name", nearest_name(records, pan[1] if pan else None))
        add("pan", "Father's name", labelled_value(records, FATHER_NAME_LABELS, validator=is_name_candidate))
        add("pan", "Date of birth", labelled_date(records, DATE_LABELS, DOB_RE))

    if "voter_id" in detected:
        voter = first_match(VOTER_RE, records, compact=True)
        add("voter_id", "Voter ID", voter[0] if voter else None)
        add("voter_id", "Name", nearest_name(records, voter[1] if voter else None))
        relative_name = labelled_value(records, RELATIVE_NAME_LABELS, validator=is_name_candidate)
        all_text = " ".join(get_line_texts(records))
        if any(re.search(pattern, all_text, re.I) for pattern in HUSBAND_NAME_LABELS):
            relative_label = "Husband's name"
        elif any(re.search(pattern, all_text, re.I) for pattern in FATHER_NAME_LABELS):
            relative_label = "Father's name"
        else:
            relative_label = "Relative's name"
        add("voter_id", relative_label, relative_name)
        add("voter_id", "Gender", extract_gender(records))
        add("voter_id", "Date of birth", labelled_date(records, DATE_LABELS, DOB_RE))
        add("voter_id", "Address", labelled_address(records))

    if "driving_license" in detected:
        license_number = first_match(DRIVING_LICENSE_RE, records) or first_match(DRIVING_LICENSE_RE, records, compact=True)
        add("driving_license", "Driving licence number", license_number[0] if license_number else None)
        name = labelled_value(
            records,
            NAME_LABELS,
            exclude_labels=DRIVING_LICENSE_RELATIVE_LABELS,
            validator=is_name_candidate,
        )
        if not name:
            name = nearest_name(records, license_number[1] if license_number else None)
        add("driving_license", "Name", name)
        add("driving_license", "Date of birth", labelled_date(records, DATE_LABELS, DOB_RE))
        relative_name = labelled_value(
            records,
            RELATIVE_NAME_LABELS + DRIVING_LICENSE_RELATIVE_LABELS,
            validator=is_name_candidate,
        )
        add("driving_license", "Relative's name", relative_name)
        first_issue_date = labelled_date(records, DRIVING_LICENSE_FIRST_ISSUE_DATE_LABELS, DOB_RE)
        if not first_issue_date:
            first_issue_date = labelled_date(records, DRIVING_LICENSE_ISSUE_DATE_LABELS, DOB_RE)
        add("driving_license", "Date of first issue", first_issue_date)
        validity_nt = labelled_date(records, DRIVING_LICENSE_VALIDITY_NT_LABELS, DOB_RE)
        validity_tr = labelled_date(records, DRIVING_LICENSE_VALIDITY_TR_LABELS, DOB_RE)
        if validity_nt or validity_tr:
            add("driving_license", "Validity (NT)", validity_nt)
            add("driving_license", "Validity (TR)", validity_tr)
        else:
            add("driving_license", "Validity", labelled_date(records, DRIVING_LICENSE_VALIDITY_LABELS, DOB_RE))
        add("driving_license", "Address", labelled_address(records))

    if "payment_card" in detected:
        payment = cards[0] if cards else None
        if payment:
            raw_number = payment["number"]
            formatted = " ".join(raw_number[index : index + 4] for index in range(0, len(raw_number), 4))
            add("payment_card", "Card number", formatted)
        add("payment_card", "Cardholder", payment_cardholder(records, payment))
        add("payment_card", "Valid through", payment_expiry(records, payment))
        upper = " ".join(get_line_texts(records)).upper()
        network = next((name for needle, name in (("MASTERCARD", "Mastercard"), ("MASTER CARD", "Mastercard"), ("VISA", "Visa"), ("RUPAY", "RuPay"), ("AMERICAN EXPRESS", "American Express"), ("AMEX", "American Express"), ("DISCOVER", "Discover")) if needle in upper), None)
        add("payment_card", "Network", network)
        payment_kind = next((kind.title() for kind in ("debit", "credit") if re.search(rf"\b{kind}\b", upper, re.I)), None)
        add("payment_card", "Card type", payment_kind)

    if not detected:
        add_field(fields, "Name", nearest_name(records, None))
        dob = labelled_date(records, DATE_LABELS, DOB_RE)
        add_field(fields, "Date of birth", dob)
        add_field(fields, "Year of birth", None if dob else labelled_year(records))
        add_field(fields, "Gender", extract_gender(records))
        add_field(fields, "Address", labelled_address(records))
    return fields


def classify_and_extract(records: list[dict[str, Any]]) -> dict[str, Any]:
    detected, scores, cards = classify(records)
    fields = extract_fields(records, detected, cards)
    if not detected:
        label = "Unknown document"
        document_type = "unknown"
    elif len(detected) == 1:
        document_type = detected[0]
        label = TYPE_LABELS[document_type]
    else:
        document_type = "multiple"
        label = " + ".join(TYPE_LABELS[item] for item in detected)
    return {
        "document_type": document_type,
        "document_types": detected,
        "document_label": label,
        "type_scores": scores,
        "fields": fields,
    }


def field_key_present(fields: list[dict[str, str]], key: str) -> bool:
    return any(field["key"] == key or field["key"].endswith(f" · {key}") or field["key"].endswith(f": {key}") for field in fields)


def _plain_ocr_lines(value: str) -> list[str]:
    """Remove output markup while keeping the OCR words and their emitted order."""
    content = html.unescape(str(value or ""))
    content = re.sub(r"<br\s*/?>", "\n", content, flags=re.I)
    content = re.sub(r"</(?:tr|p|div|li|h[1-6])\s*>", "\n", content, flags=re.I)
    content = re.sub(r"</t[dh]>\s*<t[dh][^>]*>", " | ", content, flags=re.I)
    content = re.sub(r"</t[dh]>", " | ", content, flags=re.I)
    content = re.sub(r"<[^>]+>", " ", content)

    output: list[str] = []
    for source_line in content.splitlines():
        line = re.sub(r"^\s{0,3}#{1,6}\s*", "", source_line)
        line = re.sub(r"^\s*[-*+]\s+", "", line)
        line = re.sub(r"\*\*(.*?)\*\*|__(.*?)__", lambda match: match.group(1) or match.group(2), line)
        line = re.sub(r"`([^`]*)`", r"\1", line)
        if re.fullmatch(r"\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?", line.strip()):
            continue
        if "|" in line:
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            cells = [cell for cell in cells if cell and not re.fullmatch(r":?-{2,}:?", cell)]
            if len(cells) >= 2:
                line = f"{cells[0]}: {' '.join(cells[1:])}"
            elif cells:
                line = cells[0]
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            output.append(line)
    return output


def parse_indic_engine_result(page: Any, page_index: int, page_height: int, page_width: int) -> list[dict[str, Any]]:
    """Convert IndicOCR's ordered blocks and boxes to the app's extraction records."""
    records: list[dict[str, Any]] = []
    sequence_index = 0
    blocks = getattr(page, "blocks", []) or []
    for block in sorted(blocks, key=lambda item: int(item.get("order", 0) if isinstance(item, dict) else getattr(item, "order", 0))):
        if isinstance(block, dict):
            content = str(block.get("text") or "")
            bounds = block.get("bbox_xyxy")
            score = block.get("conf", 0.0)
            order = block.get("order", sequence_index)
        else:
            content = str(getattr(block, "text", "") or "")
            bounds = getattr(block, "bbox_xyxy", None)
            score = getattr(block, "conf", 0.0)
            order = getattr(block, "order", sequence_index)
        lines = _plain_ocr_lines(content)
        if lines:
            x1, y1, x2, y2 = 0.0, 0.0, float(page_width), float(page_height)
            geometry_reliable = False
            try:
                x1, y1, x2, y2 = map(float, np.asarray(bounds, dtype=float).reshape(-1)[:4])
                geometry_reliable = x2 > x1 and y2 > y1
            except (TypeError, ValueError):
                pass
            # Bodhan returns block boxes, not per-line boxes. Dividing a block's
            # height evenly across its emitted lines fabricates coordinates and
            # caused labels to be paired with unrelated values. Trust geometry
            # only when one OCR line corresponds to the actual model box.
            geometry_reliable = geometry_reliable and len(lines) == 1
            for line in lines:
                box = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                try:
                    confidence = max(0.0, min(1.0, float(score)))
                except (TypeError, ValueError):
                    confidence = 0.0
                records.append({
                    # Keep the model's text intact for display. clean_line is only
                    # applied by the downstream field rules when they inspect it.
                    "text": line,
                    "score": confidence,
                    "box": box,
                    "center_x": (x1 + x2) / 2,
                    "center_y": (y1 + y2) / 2,
                    "geometry_reliable": geometry_reliable,
                    "page_index": page_index,
                    "page_height": page_height,
                    "page_width": page_width,
                    "source": "bodhan-ai/indic-ocr",
                    "sequence_index": sequence_index,
                    "block_order": order,
                })
                sequence_index += 1
    return records


def _primary_identifier_found(records: list[dict[str, Any]], detected: list[str], cards: list[dict[str, Any]]) -> bool:
    """Check whether the classified card's main identifier reached extraction."""
    if not detected:
        return False
    required_fields = {
        "aadhaar": "Aadhaar number",
        "pan": "PAN number",
        "voter_id": "Voter ID",
        "driving_license": "Driving licence number",
        "payment_card": "Card number",
    }
    extracted = extract_fields(records, detected, cards)
    required = [required_fields[kind] for kind in detected if kind in required_fields]
    return bool(required) and all(field_key_present(extracted, key) for key in required)


def _secondary_field_coverage(
    records: list[dict[str, Any]], detected: list[str], cards: list[dict[str, Any]],
) -> tuple[int, int]:
    """Count corroborating field groups, so an ID-only partial read triggers recovery."""
    groups = {
        "aadhaar": (("Name",), ("Date of birth", "Year of birth"), ("Gender",), ("Address",), ("Virtual ID (VID)",)),
        "pan": (("Name",), ("Father's name",), ("Date of birth",)),
        "voter_id": (("Name",), ("Father's name", "Husband's name", "Relative's name"), ("Date of birth",), ("Address",), ("Gender",)),
        "driving_license": (("Name",), ("Date of birth",), ("Relative's name",), ("Date of first issue", "Validity", "Validity (NT)", "Validity (TR)"), ("Address",)),
        "payment_card": (("Cardholder",), ("Valid through",), ("Network",), ("Card type",)),
    }
    minimums = {"aadhaar": 2, "pan": 2, "voter_id": 2, "driving_license": 2, "payment_card": 2}
    fields = extract_fields(records, detected, cards)
    matched_groups = 0
    missing_document_types = 0
    for kind in detected:
        matched = sum(
            any(field_key_present(fields, key) for key in group)
            for group in groups.get(kind, ())
        )
        matched_groups += matched
        if matched < minimums.get(kind, 1):
            missing_document_types += 1
    return matched_groups, missing_document_types


def _ocr_noise_lines(lines: list[str]) -> set[int]:
    """Return line indexes that look like common repeated or generated OCR noise."""
    noise: set[int] = set()
    normalized: dict[str, list[int]] = {}
    for index, line in enumerate(lines):
        key = re.sub(r"[^a-z0-9]+", "", line.casefold())
        if len(key) >= 3:
            normalized.setdefault(key, []).append(index)
    # Long repeated runs (for example one year hallucinated on every line) are
    # not useful evidence for preferring one OCR pass over another.
    for indexes in normalized.values():
        if len(indexes) >= 4:
            noise.update(indexes)

    # IndicOCR can occasionally emit a fabricated numbered sequence. Mark a
    # run only when at least six consecutive lines count upward without a gap.
    number_prefixes: list[tuple[int, int] | None] = []
    for index, line in enumerate(lines):
        match = re.match(r"^\s*[([{]?\s*(\d{1,2})\s*[)\].:]\s*(?:\S.*)?$", line)
        number_prefixes.append((index, int(match.group(1))) if match else None)
    run: list[tuple[int, int]] = []
    for item in [*number_prefixes, None]:
        if item is not None and (not run or item[1] == run[-1][1] + 1):
            run.append(item)
            continue
        if len(run) >= 6:
            noise.update(index for index, _ in run)
        run = [item] if item is not None else []
    return noise


def _ocr_quality(records: list[dict[str, Any]]) -> tuple[tuple[int, int, int, int, int], bool, dict[str, int]]:
    """Rank OCR attempts by identifiers, corroborating fields, and useful text."""
    detected, scores, cards = classify(records)
    identifier_found = _primary_identifier_found(records, detected, cards)
    secondary_fields, missing_secondary_types = _secondary_field_coverage(records, detected, cards)
    lines = get_line_texts(records)
    noise_lines = _ocr_noise_lines(lines)
    useful_chars = 0
    noise_chars = 0
    useful_lines = 0
    for line_index, line in enumerate(lines):
        chars = [character for character in line if character.isalnum()]
        if not chars:
            continue
        if line_index in noise_lines:
            noise_chars += len(chars)
            continue
        # Repeated vertical bars/ones are a common failure mode on card artwork.
        # Do not let a long run of one glyph outscore a short, readable result.
        if len(chars) >= 4 and len(set(chars)) <= 1:
            noise_chars += len(chars)
            continue
        useful_chars += len(chars)
        useful_lines += 1
    noise_ratio = round(noise_chars * 100 / max(1, useful_chars + noise_chars))
    best_score = max(scores.values(), default=0)
    weak = (
        not detected or not identifier_found or missing_secondary_types > 0
        or useful_chars < 28 or noise_ratio >= 35
    )
    # Preserve the most complete useful transcription. A crop that happens to
    # trigger a document label from one fragment must not outrank a clearer
    # full-page read that contains substantially more text.
    rank = (
        int(identifier_found),
        min(secondary_fields, 20),
        min(useful_chars, 2000),
        int(bool(detected)),
        best_score + min(useful_lines, 100),
    )
    return rank, weak, {
        "useful_characters": useful_chars,
        "noise_characters": noise_chars,
        "noise_lines": len(noise_lines),
        "noise_percent": noise_ratio,
        "document_type_score": best_score,
        "document_detected": int(bool(detected)),
        "primary_identifier_found": int(identifier_found),
        "primary_identifier_missing": int(bool(detected) and not identifier_found),
        "secondary_field_groups": secondary_fields,
        "secondary_fields_missing": missing_secondary_types,
    }


def _crop_records_to_page(
    records: list[dict[str, Any]],
    *,
    crop_box: tuple[int, int, int, int],
    source_size: tuple[int, int],
    view_size: tuple[int, int],
    angle: int,
    page_size: tuple[int, int],
    page_index: int,
) -> list[dict[str, Any]]:
    """Map OCR boxes from a resized/rotated crop back into original-page pixels."""
    x0, y0, x1, y1 = crop_box
    crop_width, crop_height = source_size
    view_width, view_height = view_size
    page_width, page_height = page_size
    if angle in {90, 270}:
        rotated_width, rotated_height = crop_height, crop_width
    else:
        rotated_width, rotated_height = crop_width, crop_height
    scale_x = crop_width / max(1, rotated_width)
    scale_y = crop_height / max(1, rotated_height)
    # For rotated inputs, the dimensions before inverse rotation are swapped.
    scale_rot_x = (crop_height if angle in {90, 270} else crop_width) / max(1, view_width)
    scale_rot_y = (crop_width if angle in {90, 270} else crop_height) / max(1, view_height)

    mapped: list[dict[str, Any]] = []
    for record in records:
        points: list[tuple[float, float]] = []
        for point in record.get("box", []):
            try:
                rx, ry = float(point[0]), float(point[1])
            except (TypeError, ValueError, IndexError):
                continue
            vx, vy = rx * scale_rot_x, ry * scale_rot_y
            if angle == 90:
                cx, cy = crop_width - vy, vx
            elif angle == 180:
                cx, cy = crop_width - vx, crop_height - vy
            elif angle == 270:
                cx, cy = vy, crop_height - vx
            else:
                cx, cy = vx, vy
            points.append((
                max(0.0, min(float(page_width), x0 + cx)),
                max(0.0, min(float(page_height), y0 + cy)),
            ))
        if not points:
            continue
        left = min(point[0] for point in points)
        top = min(point[1] for point in points)
        right = max(point[0] for point in points)
        bottom = max(point[1] for point in points)
        mapped.append({
            **record,
            "box": [[left, top], [right, top], [right, bottom], [left, bottom]],
            "center_x": (left + right) / 2,
            "center_y": (top + bottom) / 2,
            "page_index": page_index,
            "page_width": page_width,
            "page_height": page_height,
            "sequence_index": len(mapped),
        })
    return mapped


def _card_crop_boxes(image: Image.Image, visual_regions: Any) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Build a small set of padded card ROIs from layout, edges, and image center."""
    width, height = image.size
    boxes: list[tuple[str, tuple[int, int, int, int]]] = []
    regions = list(visual_regions or [])
    regions.sort(key=lambda region: (
        str(region.get("kind", "")).lower() == "table",
        -abs(float(region.get("area_ratio", 0.5)) - 0.38),
        float(region.get("confidence", 0.0)),
    ), reverse=True)
    for region in regions[:2]:
        try:
            rx0, ry0, rx1, ry1 = (float(value) for value in region["bbox"])
        except (KeyError, TypeError, ValueError):
            continue
        pad_x = max(12, (rx1 - rx0) * 0.08)
        pad_y = max(12, (ry1 - ry0) * 0.08)
        box = (
            max(0, int(rx0 - pad_x)), max(0, int(ry0 - pad_y)),
            min(width, int(rx1 + pad_x)), min(height, int(ry1 + pad_y)),
        )
        box_area_ratio = (
            max(0, box[2] - box[0]) * max(0, box[3] - box[1])
            / max(1, width * height)
        )
        if (
            box[2] - box[0] >= width * 0.14
            and box[3] - box[1] >= height * 0.10
            and 0.03 <= box_area_ratio <= 0.82
        ):
            boxes.append((f"layout_{region.get('kind', 'region')}", box))
    layout_boxes = boxes[:]
    contour_boxes: list[tuple[str, tuple[int, int, int, int]]] = []

    def overlap(left: tuple[int, int, int, int], right: tuple[int, int, int, int]) -> float:
        ix0, iy0 = max(left[0], right[0]), max(left[1], right[1])
        ix1, iy1 = min(left[2], right[2]), min(left[3], right[3])
        intersection = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        union = ((left[2] - left[0]) * (left[3] - left[1])
                 + (right[2] - right[0]) * (right[3] - right[1]) - intersection)
        return intersection / max(1, union)

    # Layout models sometimes label the whole photographed card as a picture
    # (therefore no text boxes). A lightweight contour proposal gives OCR a
    # magnified view of the physical card while keeping the original as backup.
    try:
        import cv2

        rgb = np.asarray(image.convert("RGB"))
        scale = min(1.0, 1200 / max(width, height))
        if scale < 1.0:
            detection = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            detection = rgb
        gray = cv2.cvtColor(detection, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 35, 110)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        det_h, det_w = gray.shape[:2]
        image_area = float(max(1, det_w * det_h))
        proposals: list[tuple[float, tuple[int, int, int, int]]] = []
        for contour in contours:
            contour_area = float(cv2.contourArea(contour))
            if contour_area < image_area * 0.006 or contour_area > image_area * 0.78:
                continue
            x, y, box_w, box_h = cv2.boundingRect(contour)
            if box_w < det_w * 0.10 or box_h < det_h * 0.06:
                continue
            ratio = max(box_w / max(1, box_h), box_h / max(1, box_w))
            # Perspective and rotation can make the axis-aligned box much
            # wider/taller than a standard card's 1.59 aspect ratio.
            if not 1.08 <= ratio <= 3.00:
                continue
            rectangularity = contour_area / max(1.0, float(box_w * box_h))
            if rectangularity < 0.30:
                continue
            area_ratio = contour_area / image_area
            aspect_score = max(0.0, 1.0 - abs(ratio - 1.586) / 1.586)
            # Area is a weak prior: large borders/backgrounds should not
            # outrank a smaller, cleaner card contour just because they cover
            # more pixels.
            score = rectangularity * (0.5 + aspect_score) * (min(area_ratio, 0.35) ** 0.5)
            x0 = max(0, int(x / scale))
            y0 = max(0, int(y / scale))
            x1 = min(width, int((x + box_w) / scale))
            y1 = min(height, int((y + box_h) / scale))
            pad_x = max(8, int((x1 - x0) * 0.08))
            pad_y = max(8, int((y1 - y0) * 0.08))
            candidate = (
                max(0, x0 - pad_x), max(0, y0 - pad_y),
                min(width, x1 + pad_x), min(height, y1 + pad_y),
            )
            candidate_area = (candidate[2] - candidate[0]) * (candidate[3] - candidate[1])
            # A frame/background contour is not a useful zoomed view. The
            # centered fallback already covers most of the page in that case.
            candidate_area_ratio = candidate_area / max(1, width * height)
            if candidate_area_ratio > 0.82:
                continue
            # A tiny rectangle is often the card chip, a logo, or a printed
            # frame rather than the card. Since OCR recovery intentionally
            # runs only its best candidate, keep these from stealing the one
            # retry from a useful center crop.
            if candidate_area_ratio < 0.03:
                continue
            proposals.append((score, candidate))
        proposals.sort(key=lambda item: item[0], reverse=True)

        accepted: list[tuple[int, int, int, int]] = []
        for _, candidate in proposals:
            if any(overlap(candidate, existing) >= 0.72 for existing in accepted):
                continue
            accepted.append(candidate)
            if len(accepted) == 2:
                break
        contour_boxes.extend((f"card_contour_{index}", box) for index, box in enumerate(accepted, start=1))
    except Exception:
        # Keep layout and center-crop recovery available if OpenCV is absent or
        # cannot process an unusual image format on a given installation.
        logger.debug("Card-contour proposal failed; retaining layout/center crops", exc_info=True)

    # Always retain a centered crop as a fallback: the card is commonly the
    # central object when the layout detector labels it only as a photograph.
    # A tighter center view magnifies small cards in phone photos while still
    # leaving a generous margin for cards that are slightly off-center.
    center = (
        int(width * 0.12), int(height * 0.14),
        int(width * 0.88), int(height * 0.86),
    )
    # Keep the best layout crop and a center crop as independent recovery views.
    # Previously, the center was appended only when every layout crop almost
    # duplicated it; with two distinct layout regions, [:2] then discarded it.
    # That made the advertised center fallback unavailable precisely when more
    # than one layout proposal existed.
    if layout_boxes:
        proposals = layout_boxes[:1] + contour_boxes[:1] + [("center", center)]
    else:
        proposals = contour_boxes[:2] + [("center", center)]
    unique: list[tuple[str, tuple[int, int, int, int]]] = []
    for name, box in proposals:
        if any(overlap(box, prior) >= 0.72 for _, prior in unique):
            continue
        unique.append((name, box))
    return unique[:3]


def ocr_page(image: Image.Image, page_index: int) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Run OCR and bounded ROI/rotation recovery when text is sparse or noisy."""
    try:
        engine_started = time.perf_counter()
        engine = get_indic_engine()
        engine_init_ms = round((time.perf_counter() - engine_started) * 1000)
        result, timings = engine.parse_with_timing(image)
        records = parse_indic_engine_result(result, page_index, image.height, image.width)
        best_records = records
        best_rank, weak, best_quality = _ocr_quality(records)
        selected_rotation = 0
        crop_retries = 0
        orientation_retries = 0
        selected_crop = "full_page"
        selected_crop_box = (0, 0, image.width, image.height)
        selected_source_size = image.size
        selected_view_size = image.size

        def accumulate_retry(retry_timings: dict[str, Any]) -> None:
            for key in (
                "layout_ms", "recognition_ms", "layout_blocks", "recognition_crops",
                "advertisement_blocks_ocrd",
            ):
                timings[key] = int(timings.get(key, 0)) + int(retry_timings.get(key, 0))
            for key in ("full_page_fallback", "merged_card_crop", "visual_region_crop"):
                timings[key] = bool(timings.get(key, False) or retry_timings.get(key, False))

        if weak:
            crop_candidates = _card_crop_boxes(image, timings.get("visual_regions", []))
            crop_attempts = crop_candidates[:1]
            if crop_candidates:
                first_box = crop_candidates[0][1]
                first_area_ratio = (
                    max(0, first_box[2] - first_box[0])
                    * max(0, first_box[3] - first_box[1])
                    / max(1, image.width * image.height)
                )
                # If the detector found only a small card detail, allow one
                # centered fallback after that read is checked. This is capped
                # at one extra call and avoids retrying every contour proposal.
                if first_area_ratio < 0.08:
                    center_fallback = next(
                        (candidate for candidate in crop_candidates if candidate[0] == "center"),
                        None,
                    )
                    if center_fallback and center_fallback not in crop_attempts:
                        crop_attempts.append(center_fallback)
            for crop_name, crop_box in crop_attempts:
                cropped = image.crop(crop_box)
                original_crop_size = cropped.size
                # A small physical card in a phone photo needs magnification
                # before layout detection. Keep images bounded to the model's
                # configured visual pixel budget.
                target_pixels = 900_000
                scale = min(
                    3.0,
                    1600 / max(cropped.size),
                    (target_pixels / max(1, cropped.width * cropped.height)) ** 0.5,
                )
                if scale > 1.08:
                    resized = cropped.resize(
                        (max(1, round(cropped.width * scale)), max(1, round(cropped.height * scale))),
                        Image.Resampling.LANCZOS,
                    )
                    cropped.close()
                    cropped = resized
                try:
                    retry_result, retry_timings = engine.parse_with_timing(cropped)
                    crop_retries += 1
                    accumulate_retry(retry_timings)
                    retry_records = parse_indic_engine_result(
                        retry_result, page_index, cropped.height, cropped.width
                    )
                    mapped = _crop_records_to_page(
                        retry_records,
                        crop_box=crop_box,
                        source_size=original_crop_size,
                        view_size=cropped.size,
                        angle=0,
                        page_size=image.size,
                        page_index=page_index,
                    )
                    retry_rank, still_weak, quality = _ocr_quality(mapped)
                    if retry_rank > best_rank:
                        best_records, best_rank, best_quality = mapped, retry_rank, quality
                        selected_crop = crop_name
                        selected_crop_box = crop_box
                        selected_source_size = original_crop_size
                        selected_view_size = cropped.size
                        selected_rotation = 0
                    if not still_weak:
                        break
                except Exception:
                    logger.exception("IndicOCR card-region recovery failed (%s)", crop_name)
                finally:
                    cropped.close()

        # A portrait ROI around a standard landscape card is a useful signal
        # that the card itself is sideways. Retry both directions only when the
        # original and ROI recognition remain weak.
        selected_width = selected_crop_box[2] - selected_crop_box[0]
        selected_height = selected_crop_box[3] - selected_crop_box[1]
        selected_still_weak = (
            best_quality["useful_characters"] < 28
            or not best_quality["document_detected"]
            or not best_quality["primary_identifier_found"]
            or best_quality["secondary_fields_missing"] > 0
            or best_quality["noise_percent"] >= 35
        )
        if (
            selected_still_weak
        and selected_height > selected_width * 1.15
        ):
            source_crop = image.crop(selected_crop_box)
            try:
                for angle in (90, 270):
                    rotated = source_crop.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
                    original_rotated_size = rotated.size
                    scale = min(
                        3.0,
                        1600 / max(rotated.size),
                        (900_000 / max(1, rotated.width * rotated.height)) ** 0.5,
                    )
                    if scale > 1.08:
                        enlarged = rotated.resize(
                            (max(1, round(rotated.width * scale)), max(1, round(rotated.height * scale))),
                            Image.Resampling.LANCZOS,
                        )
                        rotated.close()
                        rotated = enlarged
                    try:
                        retry_result, retry_timings = engine.parse_with_timing(rotated)
                        orientation_retries += 1
                        accumulate_retry(retry_timings)
                        retry_records = parse_indic_engine_result(
                            retry_result, page_index, rotated.height, rotated.width
                        )
                        mapped = _crop_records_to_page(
                            retry_records,
                            crop_box=selected_crop_box,
                            source_size=source_crop.size,
                            view_size=rotated.size,
                            angle=angle,
                            page_size=image.size,
                            page_index=page_index,
                        )
                        retry_rank, _, quality = _ocr_quality(mapped)
                        if retry_rank > best_rank:
                            best_records, best_rank, best_quality = mapped, retry_rank, quality
                            selected_crop = f"{selected_crop}_rotated_{angle}"
                            selected_rotation = angle
                    except Exception:
                        logger.exception("IndicOCR orientation recovery failed at %d degrees", angle)
                    finally:
                        rotated.close()
                    if (
                        best_quality["document_detected"]
                        and best_quality["primary_identifier_found"]
                        and best_quality["useful_characters"] >= 28
                        and best_quality["noise_percent"] < 35
                    ):
                        break
            finally:
                source_crop.close()

        timings["engine_init_ms"] = engine_init_ms
        timings["crop_retries"] = crop_retries
        timings["orientation_retries"] = orientation_retries
        timings["selected_rotation"] = selected_rotation
        timings["selected_crop"] = selected_crop
        timings["recovery_type_score"] = best_quality["document_type_score"]
        timings["useful_text_characters"] = best_quality["useful_characters"]
        timings["noise_percent"] = best_quality["noise_percent"]
        timings["primary_identifier_found"] = bool(best_quality["primary_identifier_found"])
        timings["primary_identifier_missing"] = bool(best_quality["primary_identifier_missing"])
        timings["low_quality_result"] = bool(
            best_quality["useful_characters"] < 28
            or not best_quality["document_detected"]
            or not best_quality["primary_identifier_found"]
            or best_quality["secondary_fields_missing"] > 0
            or best_quality["noise_percent"] >= 35
        )
        timings["secondary_field_groups"] = best_quality["secondary_field_groups"]
        timings["secondary_fields_missing"] = best_quality["secondary_fields_missing"]
        return best_records, timings, "bodhan-ai/indic-ocr"
    except Exception as exc:
        detail = str(exc).strip().replace("\r", " ").replace("\n", " ")
        reason = f"{type(exc).__name__}: {detail[:240]}" if detail else type(exc).__name__
        raise RuntimeError(f"IndicOCR failed: {reason}") from exc


def load_image_pages(data: bytes, extension: str) -> tuple[Iterable[tuple[Image.Image, int]], int, bool]:
    if extension == ".pdf":
        if pdfium is None:
            raise HTTPException(status_code=503, detail="PDF rendering is unavailable. Install pypdfium2 in the backend environment.")
        try:
            document = pdfium.PdfDocument(data)
            page_count = len(document)
            pages_to_read = min(page_count, MAX_PDF_PAGES)

            def render_pages() -> Iterable[tuple[Image.Image, int]]:
                try:
                    for index in range(pages_to_read):
                        page = document[index]
                        bitmap = None
                        try:
                            width, height = page.get_size()
                            scale = min(2.5, PDF_RENDER_MAX_EDGE / max(width, height))
                            bitmap = page.render(scale=max(0.15, scale))
                            image = bitmap.to_pil().convert("RGB")
                            if image.width * image.height > MAX_IMAGE_PIXELS:
                                image.close()
                                raise HTTPException(status_code=413, detail="A PDF page is too large to process safely.")
                            yield image, index
                        except HTTPException:
                            raise
                        except Exception as exc:
                            raise HTTPException(status_code=400, detail="A page in this PDF could not be rendered.") from exc
                        finally:
                            if bitmap is not None:
                                bitmap.close()
                            page.close()
                finally:
                    document.close()

            return render_pages(), page_count, page_count > MAX_PDF_PAGES
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail="This PDF could not be opened. Try exporting it as an image or a new PDF.") from exc

    try:
        image = Image.open(io.BytesIO(data))
        image.seek(0)
        image = ImageOps.exif_transpose(image)
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise HTTPException(status_code=413, detail="This image is too large to process safely. Resize it and try again.")
        converted = image.convert("RGB")
        image.close()
        return iter([(converted, 0)]), 1, False
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(status_code=400, detail="This image format could not be decoded. Use JPEG, PNG, WebP, TIFF, BMP, GIF, HEIC or AVIF.") from exc


def sanitized_raw_text(records: list[dict[str, Any]]) -> str:
    """Keep IndicOCR's emitted order and wording, hiding payment security codes."""
    page_records: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        page_records.setdefault(int(record.get("page_index", 0)), []).append(record)

    lines: list[str] = []
    for page_index in sorted(page_records):
        page_records_for_text = sorted(
            page_records[page_index],
            key=lambda record: record.get("sequence_index", 0),
        )
        lines.extend(
            str(record.get("text", "")).strip()
            for record in page_records_for_text
            if str(record.get("text", "")).strip()
        )

    output: list[str] = []
    redact_next_numeric = False
    for line in lines:
        if re.search(r"\b(?:CVV2?|CVC2?|CSC|CID)\b", line, re.I):
            safe = re.sub(r"\b(?:CVV2?|CVC2?|CSC|CID)\b\s*[:#-]?\s*\d{3,4}", "Security code hidden", line, flags=re.I)
            safe = re.sub(r"\b(?:CVV2?|CVC2?|CSC|CID)\b.*$", "Security code hidden", safe, flags=re.I)
            output.append(safe)
            redact_next_numeric = True
        elif redact_next_numeric and re.fullmatch(r"[\s-]*\d{3,4}[\s-]*", line):
            redact_next_numeric = False
        else:
            output.append(line)
            redact_next_numeric = False
    return "\n".join(output)


def detect_ocr_scripts(text: str) -> list[str]:
    """Report scripts actually present in OCR text; a script is not a language label."""
    counts: dict[str, int] = {}
    script_markers = (
        "LATIN", "DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA",
        "TAMIL", "TELUGU", "KANNADA", "MALAYALAM", "ARABIC", "MEETEI MAYEK", "OL CHIKI",
    )
    for character in text:
        if not character.isalpha():
            continue
        name = unicodedata.name(character, "")
        for script in script_markers:
            if script in name:
                counts[script] = counts.get(script, 0) + 1
                break
    return [script for script in script_markers if counts.get(script, 0) >= 2]


_rapid_engine = None


def analyze_bytes_granite(data: bytes, filename: str, model: str = "1") -> dict[str, Any]:
    """Read each page with Granite-Docling, then extract fields for the supported ID documents."""
    from .granite_engine import doclang_to_lines
    from .id_docs import extract_merged
    from .rapid_engine import RapidEngine

    started = time.perf_counter()
    extension = Path(filename or "").suffix.lower()
    pages, total_pages, truncated = load_image_pages(data, extension)
    model = model if model in MODEL_CHOICES else "1"
    engine = get_model_engine(model)
    logger.info("analyze: UI model %s -> %s", model, getattr(engine, "model_id", None) or "Nuqta-Arabic-OCR-0.8B")
    global _rapid_engine
    if _rapid_engine is None:
        _rapid_engine = RapidEngine()
    all_lines: list[str] = []
    results: list[dict[str, Any]] = []
    read_ms = 0
    scanned = 0
    for page, index in pages:
        try:
            page_started = time.perf_counter()
            try:
                # GRANITE_ENABLED=0 skips Granite and uses only the fast RapidOCR reader (seconds per card)
                if MODEL_CHOICES[model][0] == "nuqta":
                    doclang = ""
                    lines = engine.read_lines(page)
                else:
                    doclang = engine.read(page) if os.getenv("GRANITE_ENABLED", "1") != "0" else ""
            except Exception as exc:
                raise RuntimeError(f"Granite-Docling failed: {type(exc).__name__}: {str(exc)[:240]}") from exc
            read_ms += round((time.perf_counter() - page_started) * 1000)
            if MODEL_CHOICES[model][0] != "nuqta":
                lines = doclang_to_lines(doclang)
            try:  # a second, fast reading fills in whatever Granite skipped
                rapid_lines = _rapid_engine.read(page)
            except Exception:
                rapid_lines = []
            seen = re.sub(r"[^A-Z0-9]", "", " ".join(lines).upper())
            extra = [l for l in rapid_lines if len(re.sub(r"[^A-Z0-9]", "", l.upper())) >= 3 and re.sub(r"[^A-Z0-9]", "", l.upper()) not in seen]
            all_lines.extend(lines + extra)
            results.append(extract_merged(lines, rapid_lines))
            scanned += 1
        finally:
            page.close()
    # Prefer the page that produced a recognized document with the most fields.
    best = max(results, key=lambda r: (r["document_type"] != "unknown", len(r["fields"])), default=None) or extract([])
    warnings: list[str] = []
    if truncated:
        warnings.append(f"Only the first {MAX_PDF_PAGES} of {total_pages} PDF pages were read to keep processing bounded.")
    if not all_lines:
        warnings.append("No text was detected. Make sure the document is fully visible, upright and free of glare.")
    elif best["document_type"] == "unknown":
        warnings.append("Text was detected, but it is not one of the supported documents (Aadhaar, Emirates ID, passport or driving licence).")
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    return {
        **best,
        "raw_text": "\n".join(all_lines),
        "ocr_engine": f"Model {model} ({getattr(engine, 'device', 'cpu')})",
        "ocr_mode": OCR_MODE,
        "ocr_model": f"model-{model}",
        "supported_languages": [],
        "detected_scripts": detect_ocr_scripts("\n".join(all_lines)),
        "ocr_confidence": None,
        "elapsed_ms": elapsed_ms,
        "timings_ms": {"recognition": read_ms, "total": elapsed_ms},
        "pages_scanned": scanned,
        "warnings": warnings,
    }


def analyze_bytes(data: bytes, filename: str, model: str = "1") -> dict[str, Any]:
    if USE_GRANITE:
        return analyze_bytes_granite(data, filename, model)
    started = time.perf_counter()
    extension = Path(filename or "").suffix.lower()
    pages, total_pages, truncated = load_image_pages(data, extension)
    all_records: list[dict[str, Any]] = []
    pages_scanned = 0
    layout_ms = 0
    recognition_ms = 0
    engine_init_ms = 0
    recognition_crops = 0
    merged_card_crops = 0
    full_page_fallback_pages = 0
    orientation_retries = 0
    crop_retries = 0
    visual_roi_pages = 0
    low_quality_pages = 0
    identifier_missing_pages = 0
    advertisement_blocks_ocrd = 0
    rotated_pages: list[dict[str, int]] = []
    for page, index in pages:
        try:
            records, timings, _ = ocr_page(page, index)
            all_records.extend(records)
            layout_ms += int(timings.get("layout_ms", 0))
            recognition_ms += int(timings.get("recognition_ms", 0))
            engine_init_ms += int(timings.get("engine_init_ms", 0))
            recognition_crops += int(timings.get("recognition_crops", 0))
            merged_card_crops += int(bool(timings.get("merged_card_crop", False)))
            full_page_fallback_pages += int(bool(timings.get("full_page_fallback", False)))
            orientation_retries += int(timings.get("orientation_retries", 0))
            crop_retries += int(timings.get("crop_retries", 0))
            visual_roi_pages += int(bool(timings.get("visual_region_crop", False)))
            low_quality_pages += int(bool(timings.get("low_quality_result", False)))
            identifier_missing_pages += int(bool(timings.get("primary_identifier_missing", False)))
            advertisement_blocks_ocrd += int(timings.get("advertisement_blocks_ocrd", 0))
            selected_rotation = int(timings.get("selected_rotation", 0))
            if selected_rotation:
                rotated_pages.append({"page": index + 1, "degrees": selected_rotation})
            pages_scanned += 1
        finally:
            page.close()

    extraction_started = time.perf_counter()
    extracted = classify_and_extract(all_records)
    extraction_ms = round((time.perf_counter() - extraction_started) * 1000)
    warnings = []
    if truncated:
        warnings.append(f"Only the first {MAX_PDF_PAGES} of {total_pages} PDF pages were read to keep processing bounded.")
    if extracted["document_type"] == "multiple":
        warnings.append("More than one supported card type appears in this file; fields are grouped by the detected type where possible.")
    if not all_records:
        warnings.append(
            "No text was detected after trying the page and card-region views. Make sure the card is fully visible, "
            "upright, close to the camera, and free of glare or reflections."
        )
    if low_quality_pages:
        warnings.append(
            f"OCR text was sparse/noisy or lacked enough confirming fields on {low_quality_pages} page(s). "
            "Check the full transcription and every extracted field against the original image."
        )
    elif extracted["document_type"] == "unknown":
        warnings.append(
            "Text was detected, but the document type could not be classified confidently. "
            "Review the recognized text and confirm the document type before using extracted fields."
        )
    if identifier_missing_pages:
        warnings.append(
            f"The main document identifier was not read confidently on {identifier_missing_pages} page(s). "
            "Review those identifiers against the original image before using the extracted result."
        )
    if extracted["document_type"] == "aadhaar" and not field_key_present(extracted["fields"], "Aadhaar number"):
        warnings.append("The Aadhaar card was identified, but its number was not confidently read. Check the original image before using any extracted value.")

    elapsed_ms = round((time.perf_counter() - started) * 1000)
    logger.info(
        "OCR timings pages=%d init_ms=%d layout_ms=%d recognition_ms=%d extraction_ms=%d total_ms=%d crops=%d merged_pages=%d",
        pages_scanned, engine_init_ms, layout_ms, recognition_ms, extraction_ms, elapsed_ms,
        recognition_crops, merged_card_crops,
    )
    return {
        **extracted,
        "raw_text": sanitized_raw_text(all_records),
        "ocr_engine": f"IndicOCR only (IndicDocLayout + vLLM {RECOGNIZER_DEVICE.upper()} recognizer)",
        "ocr_mode": OCR_MODE,
        "ocr_model": "bodhan-ai/indic-ocr (IndicDocLayout + Qwen3.5-0.8B)",
        "supported_languages": [
            "English", "Assamese", "Bengali", "Bodo", "Dogri", "Gujarati", "Hindi",
            "Kannada", "Kashmiri", "Konkani", "Maithili", "Malayalam", "Manipuri",
            "Marathi", "Nepali", "Odia", "Punjabi", "Sanskrit", "Santali", "Sindhi",
            "Tamil", "Telugu", "Urdu",
        ],
        "detected_scripts": detect_ocr_scripts(sanitized_raw_text(all_records)),
        "language_identification": "Script presence only; no language-level classifier is run.",
        "supplemental_ocr": "No secondary OCR model is invoked.",
        "ocr_confidence_source": "IndicDocLayout block confidence only; this is not character-level transcription confidence",
        "ocr_confidence": None,
        "elapsed_ms": elapsed_ms,
        "timings_ms": {
            "engine_init": engine_init_ms,
            "layout": layout_ms,
            "recognition": recognition_ms,
            "field_extraction": extraction_ms,
            "total": elapsed_ms,
        },
        "recognition_crops": recognition_crops,
        "merged_card_pages": merged_card_crops,
        "ocr_recovery": {
            "full_page_fallback_pages": full_page_fallback_pages,
            "orientation_retries": orientation_retries,
            "crop_retries": crop_retries,
            "visual_roi_pages": visual_roi_pages,
            "low_quality_pages": low_quality_pages,
            "primary_identifier_missing_pages": identifier_missing_pages,
            "advertisement_blocks_ocrd": advertisement_blocks_ocrd,
            "rotated_pages": rotated_pages,
        },
        "pages_scanned": pages_scanned,
        "warnings": warnings,
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    """Return readiness without making the browser wait for cold model loading."""
    global _indic_engine_initializing
    with _indic_engine_lock:
        engine = _indic_engine
        error = _indic_engine_error
        should_initialize = engine is None and error is None and not _indic_engine_initializing and not _default_unloaded
        if should_initialize:
            _indic_engine_initializing = True

    if should_initialize:
        def initialize() -> None:
            global _indic_engine_initializing
            try:
                get_indic_engine()
            except RuntimeError:
                # The initializer caches a useful failure reason for the health response.
                pass
            finally:
                with _indic_engine_lock:
                    _indic_engine_initializing = False

        threading.Thread(target=initialize, name="indic-ocr-init", daemon=True).start()

    if error:
        status = "error"
    elif engine is None and _default_unloaded:
        status = "ok"  # Model 2 is loaded; Model 1 loads again when chosen
    elif engine is None:
        status = "starting"
    else:
        try:
            status = "ok" if engine.ready() else "starting"
        except Exception:
            status = "starting"
    return {
        "status": status,
        "engine": "local",
        "mode": OCR_MODE,
        "runtime": (f"Granite-Docling on {getattr(engine, 'device', 'cpu')}" if USE_GRANITE
                    else f"local vLLM {RECOGNIZER_DEVICE.upper()} server with {LAYOUT_DEVICE.upper()} layout detection"),
        "processing": "local",
    }


@app.middleware("http")
async def reject_non_local_origins(request: Request, call_next: Any) -> Any:
    origin = request.headers.get("origin")
    if origin:
        parsed = urlparse(origin)
        local_host = parsed.hostname in {"127.0.0.1", "localhost"}
        local_port = parsed.port in {5173, 5174, 4173}
        # Production: hosts listed in ALLOWED_ORIGIN_HOSTS (comma separated, e.g. demo3.ergobite.com) are accepted.
        extra_hosts = {h.strip().lower() for h in os.getenv("ALLOWED_ORIGIN_HOSTS", "").split(",") if h.strip()}
        if parsed.hostname and parsed.hostname.lower() in extra_hosts:
            return await call_next(request)
        if not local_host or not local_port:
            return JSONResponse(status_code=403, content={"detail": "This OCR service accepts requests from its local app only."})
    return await call_next(request)


@app.post("/api/analyze")
async def analyze(request: Request, filename: str, model: str = "1") -> dict[str, Any]:
    extension = Path(filename).suffix.lower()
    if extension != ".pdf" and extension not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Use a supported image or PDF file.")
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Files must be 25 MB or smaller.")
        content.extend(chunk)
    data = bytes(content)
    if not data:
        raise HTTPException(status_code=400, detail="This file is empty.")
    try:
        async with _analysis_slots:
            return await run_in_threadpool(analyze_bytes, data, filename, model)
    except RuntimeError as exc:
        logger.exception("Local OCR inference failed for an uploaded %s file", extension)
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
