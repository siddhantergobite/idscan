# Local Card Extractor

A local React frontend and Python service for identifying and extracting fields from Aadhaar, PAN, voter ID, Indian driving licences, and payment cards. Images and PDFs are processed on this computer; the app does not send documents to an OCR API.

## OCR model

The only OCR pipeline is [Bodhan AI IndicOCR](https://huggingface.co/bodhan-ai/indic-ocr): IndicDocLayout finds text regions and reading order, then the Qwen3.5 0.8B recognizer reads them. Printed-text recognition covers English and 22 Indian languages, including Bengali, Gujarati, Hindi, Kannada, Marathi, Tamil, and Telugu. Layout detection runs on the Windows CPU; the same IndicOCR recognizer runs in the official vLLM CPU container. The app keeps the model's block order and does not synthesize or deduplicate OCR lines. CVV/CVC security codes remain hidden in displayed text.

IndicOCR is gated on Hugging Face. Before downloading its weights, sign in to Hugging Face and accept the model's access terms on the model page. The repository also uses the Indic Open Model License; review its conditions before using or distributing a service based on the model. The weights are about 1.8 GB and download on first use.

## Run locally on Windows

Use Node.js 20.19+, Git, and uv. uv installs the CPython 3.12 runtime needed by Bodhan AI's OCR helper.

Create a new environment so the old Python 3.11 environment can remain available during setup:

```powershell
uv python install 3.12
uv venv --python 3.12 .venv-indic
uv pip install --python .venv-indic\Scripts\python.exe -r backend\requirements.txt
```

After accepting model access, log in from that environment with a Hugging Face access token:

```powershell
.\.venv-indic\Scripts\hf.exe auth login
```

Install frontend dependencies:

```powershell
npm install
```

Start the local IndicOCR vLLM service first. Docker Desktop must be running. The script uses the model already in Hugging Face's cache and binds the service to loopback:

```powershell
.\scripts\start-indic-ocr.ps1
```

On first use Docker downloads the vLLM CPU image; model weights are not downloaded again. Next, start the backend API in another PowerShell terminal:

```powershell
.\scripts\start-backend.ps1
```

If the backend already owns port 4173, this command reuses it and prints its OCR status instead of starting a duplicate server.

In a third terminal, start the React app:

```powershell
npm run dev
```

Open the local URL Vite prints, normally `http://127.0.0.1:5173`. Wait for the header to say **Local OCR ready**, then analyze files. If it says **Backend offline**, start the backend command above. If it says **OCR starting**, wait for the model or start `scripts\start-indic-ocr.ps1`. The old PaddleOCR packages and model caches have been removed. The existing `.venv` is Python 3.11; use `.venv-indic` for this service.

For a single local app process, build the frontend and start the backend:

```powershell
npm run build
.\scripts\start-backend.ps1
```

Open `http://127.0.0.1:4173`.

## Extraction behavior

- Reads JPEG, PNG, WebP, BMP, GIF, TIFF, HEIC, and AVIF images and PDF files.
- Scans up to 20 PDF pages and accepts files up to 25 MB.
- Uses IndicOCR's reading-ordered blocks for the full OCR transcript; extraction rules identify Aadhaar, PAN, voter ID, Indian driving licences, payment cards, and common labeled fields. Driving licences include licence number, name, date of birth, first issue date, validity, relative's name, and address when legible.
- Retries card regions that IndicDocLayout labels as advertisements, uses a full-page crop if layout misses text, and tries rotated views only when document classification still fails.
- Address extraction reads the value beside or immediately below its label, joins nearby address lines, and stops at the next recognized field label such as first issue date or validity.
- Keeps debit/credit type only when the card explicitly labels it. CVV/CVC values are removed from the transcript.
- Shows the source preview, extracted fields, and recognized text on the same file card.
- The service uses IndicOCR only. If the model cannot load, it reports the setup problem instead of switching to PaddleOCR or another OCR engine.

## Runtime and limitations

The previous Transformers reference backend was extremely slow on this Intel CPU. The app sends crops to Bodhan's vLLM CPU service and analyzes two files at a time. The CPU GDN attention kernel requires `bfloat16`, which also matches the model checkpoint's dtype. The launcher keeps an 8,192-token context and caps each image at 1.31 megapixels to reduce image-encoder startup and processing time; larger crops are resized. This is still CPU inference, so a GPU machine will be faster. To stop the recognizer container, run `scripts\\stop-indic-ocr.ps1`.

The first vLLM startup uses CPU graph compilation and may take several minutes; its compile caches are kept in Docker volumes for later starts. Warm OCR requests still depend on the laptop CPU and image complexity. On this 4-core Intel i7-1185G7, warm HTTP measurements on synthetic driving licences were 13.0 seconds for a simple five-line card (11.8 seconds in recognition) and 22.6 seconds for a denser eight-line card (21.9 seconds in recognition). A first run took 21.3 seconds for the simple card. This CPU/model combination cannot promise a 10-second OCR response for every card.

The model's documented limitations include complex reading order, handwriting, and omission of some figures, charts, headers, and footers. ID-card layouts are not guaranteed by the published benchmarks. Recovery retries improve coverage but can add latency; evaluate a representative set against reviewed field labels before treating results as production-accurate. Compare extracted values with the original document.

The model repository requires Hugging Face access approval. Its license also requires written approval for third-party hosted inference, subject to the listed exceptions. This project binds the OCR service to loopback (`127.0.0.1`) for local use.

