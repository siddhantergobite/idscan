# Local Card Extractor Architecture

## Purpose

The app accepts multiple card images or PDFs, classifies Aadhaar, PAN, voter ID, and payment cards, and extracts fields plus a reading-ordered OCR transcript. OCR runs locally and uses one model family: Bodhan AI IndicOCR.

## Project layout

```text
frontend/
  src/App.jsx            Upload queue, original previews, extracted fields, OCR text
  src/main.jsx           React entry point
  src/styles.css         Responsive upload and result cards
  vite.config.js         Local React dev server and /api proxy

backend/
  app/main.py            FastAPI routes, document rules, field extraction
  app/indic_ocr_engine.py IndicOCR layout + vLLM adapter and per-page parsing
  requirements.txt       Combined local service + IndicOCR requirements
  requirements-common.txt API, image decoders, and PDF rendering
  requirements-indic-ocr-cpu.txt Pinned IndicOCR helper and CPU model runtime

README.md                Setup and local run instructions
ARCHITECTURE.md          This architecture guide
```

## Components

### Frontend

- React holds the multi-file queue and result state. **Add more files** appends to the current queue, keeping finished previews and results.
- Vite serves the frontend during development and proxies `/api` to the local service.
- Image previews are object URLs made from the original selected files. They show the whole source without cropping. PDFs use the browser's PDF viewer.
- Each file card displays its own original preview, extracted fields, and recognized text.

### Backend

- FastAPI receives the original file bytes and routes them to image decoding or PDF rendering.
- Uvicorn listens on `127.0.0.1:4173`. The API rejects non-local browser origins.
- Pillow reads JPEG, PNG, WebP, BMP, GIF, TIFF, HEIC/HEIF, and AVIF. `pypdfium2` renders PDF pages.
- Inputs are limited to 25 MB and 40 megapixels; PDF scanning is capped at 20 pages.
- OCR inference is serialized so concurrent uploads do not multiply CPU memory use.

## OCR and extraction flow

```mermaid
flowchart TD
    A[Select or drop multiple files] --> B[Original preview card per file]
    B --> C[Analyze queued files]
    C --> D[POST file bytes to local FastAPI]
    D --> E{Image or PDF?}
    E -->|Image| F[Decode and orient with Pillow]
    E -->|PDF| G[Render pages with PDFium]
    F --> H[IndicDocLayout on CPU]
    G --> H
    H --> I[IndicBlockOCR with Qwen3.5-0.8B Transformers backend]
    I --> J[Map text blocks, boxes, and reading order]
    J --> K[Classify document and extract labeled fields]
    K --> L[Return JSON and OCR transcript]
    L --> M[Show results inside the matching file card]
```

## IndicOCR runtime

The app uses the [bodhan-ai/indic-ocr checkpoint](https://huggingface.co/bodhan-ai/indic-ocr), with source integration pinned to a Bodhan GenAI commit. It is a two-stage pipeline:

1. **IndicDocLayout** detects and orders page regions (PP-DocLayoutV3 / RT-DETR, 33M parameters).
2. **IndicBlockOCR** recognizes text in those regions (Qwen3.5, 0.8B parameters).

The app runs IndicDocLayout on the configured layout device and sends text crops to the local vLLM recognizer. The recognizer can use CPU or GPU according to `INDIC_OCR_RECOGNIZER_DEVICE`; the Colab benchmark uses CUDA. The service initializes models lazily on the first page and reuses them for later pages. CPU thread count defaults to four (`CARD_OCR_CPU_THREADS`) and recognizer workers default to two (`CARD_OCR_VLLM_WORKERS`).

The upstream layout contract skips regions labelled `Advertisement`. Card photos can receive that label even when the region is the card itself, so the adapter explicitly sends `Advertisement` blocks typed as text to IndicOCR. If layout yields no usable text, or recognition returns too little text, it retries with a full-page crop. If the document still cannot be classified, it tries rotated page views and keeps the strongest OCR/classification result. These recovery passes use the same IndicOCR model; they do not call a second OCR service.

IndicOCR emits blocks with `order`, `bbox_xyxy`, `conf`, and `text`. The adapter sorts by the model's `order` and passes text and geometry to the existing field rules. It removes Markdown/HTML wrapper syntax while retaining the recognized words and script order. It does not synthesize a missing issuer phrase or deduplicate repeated document text. CVV/CVC security-code text is still hidden in the user-facing transcript.

The uploaded page is written to a random PNG in a temporary OS directory because the upstream page API accepts a file path; the temporary directory is removed immediately after the page has been parsed. Original filenames are not used for temporary paths. The original uploaded bytes and extracted results are not written to application storage or sent to a cloud OCR endpoint.

Printed text recognition supports English and 22 Indian languages, including Bengali, Gujarati, Hindi, Kannada, Marathi, Tamil, and Telugu. The checkpoint download is about 1.8 GB and Hugging Face gates it behind account access and agreement to its model conditions. The first download requires network access. If access or model loading fails, the API returns an actionable error; it never switches to PaddleOCR or a second OCR model.

## Document identification and field extraction

There is no separate document-classification model. Python rules score OCR text based on document labels, known Aadhaar/PAN/voter ID number patterns, payment-card number candidates, network and expiry text, and a Luhn check. Strong identity-card evidence takes precedence over payment-card text elsewhere in one image.

The supported labels are Aadhaar, PAN card, Voter ID, payment card, multiple supported types, and unknown document. Debit/credit is returned only when the card explicitly labels it. The existing field rules use labels and nearby text to find ID/card numbers, names, relative names, dates, gender, address, expiry, network, and VID.

The classifier is separate from OCR. IndicOCR supplies recognized text and layout; Python rules assign document type and map supported labels to structured fields. A field may be missing when its label is not recognized or does not match the rules. The full recognized transcript remains available for review.

## Local API

### `GET /api/health`

Returns the service status and configured engine. It does not load the model.

### `POST /api/analyze?filename=<original filename>`

The request body is the original file bytes. The filename extension selects the decoder; the backend does not store a copy under that name. The JSON response includes document type, fields, recognized text, model name, page count, elapsed time, warnings, and recovery diagnostics (`full_page_fallback_pages`, `orientation_retries`, and `rotated_pages`).

## Setup, licensing, and performance limits

- The current upstream helper package requires CPython 3.12. This workspace previously used Python 3.11, so use the new `.venv-indic` environment in `README.md`.
- Hugging Face access to the checkpoint must be accepted in the user's account and authenticated with `hf auth login` before the first download.
- The model card reports printed text accuracy on its IndicOCR-PR benchmark and H100 throughput figures. Those are not measurements for identity cards or this runtime. The model card also notes challenges with complex reading order and handwriting, and that layout can omit figures, charts, headers, and footers.
- Recovery passes improve coverage when layout misses card text, but may increase latency for difficult images. A representative run on the target GPU and reviewed ground-truth fields are required before claiming production latency or OCR accuracy.
- The model is distributed under the Indic Open Model License. The license calls for written approval when hosting inference for third parties, subject to its stated exceptions. This app binds its API to loopback for local use.
- PaddleOCR/PaddleOCR-VL packages and their model caches were removed when the service switched to IndicOCR. The existing `.venv` remains a Python 3.11 environment; run the service from `.venv-indic` as described in `README.md`.

