import { useEffect, useRef, useState } from 'react';

const API_BASE = (import.meta.env.BASE_URL || '/').replace(/\/$/, '');
const MAX_FILE_SIZE = 25 * 1024 * 1024;
const SUPPORTED_FILES = /\.(jpe?g|png|webp|bmp|gif|tiff?|heic|heif|avif|pdf)$/i;

function ShieldIcon({ className = '' }) {
  return <svg className={className} viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 3 19 6v5.5c0 4.7-2.9 7.8-7 9.5-4.1-1.7-7-4.8-7-9.5V6l7-3Z" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" /><path d="m9 12 2 2 4-4" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>;
}

function UploadIcon() {
  return <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 15V3m0 0L7.5 7.5M12 3l4.5 4.5M5 14v5a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>;
}

function LockIcon() {
  return <svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><rect x="4" y="8" width="12" height="9" rx="2" stroke="currentColor" strokeWidth="1.5" /><path d="M6.5 8V5.75a3.5 3.5 0 0 1 7 0V8" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></svg>;
}

function FileIcon() {
  return <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M7 3.75h6.2L19 9.6v10.65H7a2 2 0 0 1-2-2V5.75a2 2 0 0 1 2-2Z" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" /><path d="M13 4v6h5.8M8.5 14h7M8.5 17h7" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>;
}

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDuration(ms) {
  if (!Number.isFinite(ms)) return '';
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} sec`;
}

function FileCard({ item, index, onRemove, disabled }) {
  const [copied, setCopied] = useState(false);
  const [copyFailed, setCopyFailed] = useState(false);
  const [previewFailed, setPreviewFailed] = useState(false);
  const { result } = item;
  const visibleWarnings = result?.warnings || [];
  const hasRecognizedText = Boolean(result?.raw_text?.trim());
  const needsReview = item.status === 'done' && (
    !hasRecognizedText || visibleWarnings.length > 0 || result?.document_type === 'unknown'
  );
  const isImage = /\.(jpe?g|png|webp|bmp|gif|tiff?|heic|heif|avif)$/i.test(item.file.name);
  const isPdf = /\.pdf$/i.test(item.file.name);

  const copyFields = async () => {
    const fields = Object.fromEntries((result?.fields || []).map((field) => [field.key, field.value]));
    try {
      await navigator.clipboard.writeText(JSON.stringify({ document_type: result.document_type, document_types: result.document_types, fields, recognized_text: result.raw_text || '' }, null, 2));
      setCopied(true);
      setCopyFailed(false);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopyFailed(true);
      window.setTimeout(() => setCopyFailed(false), 2200);
    }
  };

  return (
    <article className={`file-card file-card-${item.status}`}>
      <header className="file-card-header">
        <span className="file-index">{String(index).padStart(2, '0')}</span>
        <div className="file-card-title">
          <span className="file-name" title={item.file.name}>{item.file.name}</span>
          <span className="file-size">{isImage ? 'IMAGE' : 'PDF'} · {formatBytes(item.file.size)}</span>
        </div>
        <a className="original-file-link" href={item.url} target="_blank" rel="noreferrer">View original</a>
        <button className="remove-file" onClick={onRemove} disabled={disabled} aria-label={`Remove ${item.file.name}`}><span aria-hidden="true">×</span></button>
      </header>

      <div className={`card-preview${(!isImage || previewFailed) ? ' card-preview-document' : ''}`}>
        {isImage && !previewFailed ? <img src={item.url} alt={`Original preview of ${item.file.name}`} onError={() => setPreviewFailed(true)} /> : isPdf && !previewFailed ? <iframe className="pdf-preview-frame" src={`${item.url}#toolbar=0&navpanes=0&scrollbar=0&view=FitH`} title={`Original PDF preview of ${item.file.name}`} loading="lazy" onError={() => setPreviewFailed(true)} /> : <div className="document-placeholder"><FileIcon /><span>{isImage ? 'Preview unavailable' : 'PDF preview unavailable'}</span></div>}
      </div>

      <div className={`card-processing processing-${item.status}${needsReview ? ' processing-review' : ''}`}>
        <span className="processing-dot" />
        <span>{item.status === 'queued' ? 'Queued for analysis' : item.status === 'processing' ? 'Reading and extracting locally…' : item.status === 'done' ? (!hasRecognizedText ? 'No text detected - review image' : needsReview ? 'Document not recognized' : 'Processed') : 'Could not analyze this file'}</span>
        {item.error && <p className="card-error">{item.error}</p>}
      </div>

      {result && <section className="extraction-panel" aria-label={`Extracted fields from ${item.file.name}`}>
        <hr className="card-divider" />
        <div className="extraction-heading">
          <div>
            <p className="eyebrow">OCR &amp; EXTRACTED FIELDS</p>
            <h3>{result.document_label}</h3>
            <p className="extraction-meta">{result.pages_scanned} {result.pages_scanned === 1 ? 'page' : 'pages'} · {formatDuration(result.elapsed_ms)}</p>
          </div>
          <button className="copy-button" onClick={copyFields}>{copied ? 'Copied' : copyFailed ? 'Copy failed' : 'Copy fields'}</button>
        </div>
        {result.fields?.length > 0 ? (
          <dl className="extracted-fields">
            {result.fields.map((field) => <div className="extracted-field" key={field.key}><dt>{field.key}</dt><dd title={field.value}>{field.value}</dd></div>)}
          </dl>
        ) : <p className="no-fields">No structured fields were identified. All recognized text is shown below; verify it against the original card.</p>}
        {visibleWarnings.length > 0 && <p className="result-warning">{visibleWarnings.join(' ')}</p>}
        <details className="raw-text" open>
          <summary>All recognized text</summary>
          <pre>{result.raw_text || 'No text detected.'}</pre>
        </details>
      </section>}
    </article>
  );
}

export default function App() {
  const inputRef = useRef(null);
  const [files, setFiles] = useState([]);
  const [isDragging, setIsDragging] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [model, setModel] = useState('1');
  const [serviceStatus, setServiceStatus] = useState('checking');
  const serviceOnline = serviceStatus === 'ready';
  const [toast, setToast] = useState('');
  const toastTimer = useRef(null);

  useEffect(() => {
    let mounted = true;
    let checking = false;
    const checkService = async () => {
      if (checking) return;
      checking = true;
      const controller = new AbortController();
      const timeoutId = window.setTimeout(() => controller.abort(), 5000);
      try {
        const response = await fetch(`${API_BASE}/api/health`, { signal: controller.signal });
        const health = response.ok ? await response.json() : null;
        if (mounted) setServiceStatus(response.ok
          ? (health?.status === 'ok' ? 'ready' : health?.status === 'error' ? 'failed' : 'starting')
          : 'offline');
      } catch {
        if (mounted) setServiceStatus('offline');
      } finally {
        window.clearTimeout(timeoutId);
        checking = false;
      }
    };
    checkService();
    const healthTimer = window.setInterval(checkService, 3000);
    return () => {
      mounted = false;
      window.clearInterval(healthTimer);
      window.clearTimeout(toastTimer.current);
    };
  }, []);

  const notify = (message) => {
    setToast(message);
    window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(''), 4200);
  };

  const addFiles = (incoming) => {
    const chosen = Array.from(incoming || []);
    const allowed = chosen.filter((file) => SUPPORTED_FILES.test(file.name));
    const tooLarge = allowed.filter((file) => file.size > MAX_FILE_SIZE).length;
    const valid = allowed.filter((file) => file.size <= MAX_FILE_SIZE);
    const unsupported = chosen.length - allowed.length;
    setFiles((current) => {
      const seen = new Set(current.map((item) => `${item.file.name}-${item.file.size}-${item.file.lastModified}`));
      const fresh = valid.filter((file) => !seen.has(`${file.name}-${file.size}-${file.lastModified}`));
      return [...current, ...fresh.map((file) => ({ file, id: `${file.name}-${file.size}-${file.lastModified}`, url: URL.createObjectURL(file), status: 'queued', result: null, error: '' }))];
    });
    if (unsupported) notify(`${unsupported} unsupported file${unsupported === 1 ? '' : 's'} skipped. Choose an image or PDF.`);
    else if (tooLarge) notify(`${tooLarge} file${tooLarge === 1 ? '' : 's'} exceeded the 25 MB per-file limit.`);
  };

  const removeFile = (id) => setFiles((current) => {
    const removed = current.find((item) => item.id === id);
    if (removed) URL.revokeObjectURL(removed.url);
    return current.filter((item) => item.id !== id);
  });

  const clearFiles = () => {
    files.forEach((item) => URL.revokeObjectURL(item.url));
    setFiles([]);
  };

  const analyzeAll = async () => {
    if (!serviceOnline) {
      notify(serviceStatus === 'starting'
        ? 'The backend is running, but the OCR model is not ready yet. Wait for startup; if the container is stopped, run scripts\\start-indic-ocr.ps1.'
        : serviceStatus === 'checking'
          ? 'Checking the local backend and OCR model. Wait for the status in the header to update.'
          : 'The backend API is offline. Start it with scripts\\start-backend.ps1.');
      return;
    }
    setIsAnalyzing(true);
    const pending = files.filter((item) => item.status !== 'done');
    let nextIndex = 0;
    const worker = async () => {
      while (nextIndex < pending.length) {
        const item = pending[nextIndex];
        nextIndex += 1;
        setFiles((current) => current.map((entry) => entry.id === item.id ? { ...entry, status: 'processing', error: '' } : entry));
        try {
          const endpoint = `${API_BASE}/api/analyze?filename=${encodeURIComponent(item.file.name)}&model=${model}`;
          const response = await fetch(endpoint, { method: 'POST', headers: { 'Content-Type': item.file.type || 'application/octet-stream' }, body: item.file });
          const payload = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error(payload.detail || 'OCR could not process this file.');
          setFiles((current) => current.map((entry) => entry.id === item.id ? { ...entry, status: 'done', result: payload, error: '' } : entry));
        } catch (error) {
          setFiles((current) => current.map((entry) => entry.id === item.id ? { ...entry, status: 'error', error: error.message || 'Local OCR service could not be reached.' } : entry));
        }
      }
    };
    await Promise.all(Array.from({ length: Math.min(2, pending.length) }, worker));
    setIsAnalyzing(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    addFiles(event.dataTransfer.files);
  };

  const completeCount = files.filter((item) => item.status === 'done').length;
  const processingCount = files.filter((item) => item.status === 'processing').length;
  const waitingCount = files.filter((item) => item.status === 'queued').length;
  const failedCount = files.filter((item) => item.status === 'error').length;
  const queuedCount = files.length - completeCount;
  const serviceMessage = serviceOnline
    ? 'Files are sent only to local Granite-Docling model on this machine; files are analyzed one at a time.'
    : serviceStatus === 'starting'
      ? 'Backend is running, but the OCR model is not ready yet. Wait for startup; if the container is stopped, run scripts\\start-indic-ocr.ps1.'
      : serviceStatus === 'checking'
        ? 'Checking the local backend and OCR model…'
        : serviceStatus === 'failed'
          ? 'OCR startup failed. Check the backend terminal for the error, then restart it after fixing the setup.'
        : 'Backend API is offline. Start scripts\\start-backend.ps1.';
  const statusLabel = serviceStatus === 'ready'
    ? 'Local OCR ready'
    : serviceStatus === 'starting'
      ? 'OCR starting'
      : serviceStatus === 'checking'
        ? 'Checking local OCR…'
        : serviceStatus === 'failed'
          ? 'OCR startup failed'
        : 'Backend offline';

  return (
    <div className="page-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="TextExtraction home">
          <span className="brand-mark"><ShieldIcon /></span>
          <span className="brand-word">Text<span>Extraction.</span></span>
        </a>
        <div className={`local-status ${serviceOnline ? 'online' : 'offline'}`}><span className="status-dot" /><LockIcon /><span>{statusLabel}</span></div>
      </header>

      <main id="top" className="main-content">
        <div className="heading-row">
          <div>
            <p className="eyebrow">THE CARD DESK</p>
            <h1>Upload multiple cards. Extract the fields.</h1>
            <p className="intro">Select or drop several Aadhaar, Emirates ID, passport or driving licence images and PDFs in one action. Each file gets its own type detection and extracted fields.</p>
          </div>
          <div className="heading-side">
            <label className="model-select">
              <span className="model-select-label">Select the model</span>
              <span className="model-select-box">
                <select value={model} onChange={(event) => setModel(event.target.value)} disabled={isAnalyzing} aria-label="Select the model">
                  <option value="1">Model 1</option>
                  <option value="2">Model 2</option>
                </select>
              </span>
            </label>
<div className="steps" aria-label="Upload, detect, review"><span className="step active">01 <small>UPLOAD</small></span><i /><span className="step">02 <small>DETECT</small></span><i /><span className="step">03 <small>REVIEW</small></span></div>
          </div>
        </div>

        <section
          className={`dropzone${isDragging ? ' dragging' : ''}${files.length ? ' compact' : ''}`}
          onDragEnter={(event) => { event.preventDefault(); setIsDragging(true); }}
          onDragOver={(event) => event.preventDefault()}
          onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setIsDragging(false); }}
          onDrop={handleDrop}
          aria-label="Upload multiple card images or PDFs"
        >
          <input ref={inputRef} className="file-input" type="file" multiple accept=".jpg,.jpeg,.png,.webp,.bmp,.gif,.tif,.tiff,.heic,.heif,.avif,.pdf,application/pdf" onChange={(event) => { addFiles(event.target.files); event.target.value = ''; }} />
          <div className="empty-upload">
            <div className="upload-icon"><UploadIcon /></div>
            <h2>{isDragging ? 'Drop files to add them to your batch' : 'Drop multiple card files here'}</h2>
            <p className="browse-line">or <button className="text-button" onClick={() => inputRef.current?.click()}>browse multiple files</button> from your device</p>
            <div className="file-types"><span>JPG</span><span>PNG</span><span>WEBP</span><span>TIFF</span><span>HEIC</span><span>PDF</span><b>· Select several at once · 25 MB max per file</b></div>
          </div>
        </section>

        {files.length > 0 && <section className="queue-section" aria-label="Files to analyze">
          <div className="section-heading">
            <div>
              <p className="eyebrow">YOUR UPLOADS</p>
              <h2>{files.length} {files.length === 1 ? 'file' : 'files'} selected</h2>
              <p className="queue-summary">{[
                `${completeCount} complete`,
                processingCount ? `${processingCount} processing` : '',
                waitingCount ? `${waitingCount} waiting` : '',
                failedCount ? `${failedCount} failed` : '',
                'each file keeps its own preview and results',
              ].filter(Boolean).join(' · ')}</p>
            </div>
            <div className="queue-heading-actions">
              <button className="button button-primary add-more-button" onClick={() => inputRef.current?.click()}><UploadIcon />Add more files</button>
              <button className="button button-secondary clear-all-button" onClick={clearFiles} disabled={isAnalyzing}>Clear all</button>
            </div>
          </div>
          <div className="file-card-grid">
            {files.map((item, index) => <FileCard key={item.id} item={item} index={index + 1} onRemove={() => removeFile(item.id)} disabled={isAnalyzing} />)}
          </div>
          <div className="queue-actions">
            <p>{serviceMessage}</p>
              <button className="button button-primary" onClick={analyzeAll} disabled={isAnalyzing || queuedCount === 0 || !serviceOnline}>{isAnalyzing ? <><span className="spinner" /> Analyzing batch…</> : !serviceOnline ? (serviceStatus === 'checking' ? 'Checking local OCR…' : serviceStatus === 'starting' ? 'Waiting for OCR model…' : serviceStatus === 'failed' ? 'OCR startup failed' : 'OCR backend offline') : `Analyze all ${queuedCount} ${queuedCount === 1 ? 'file' : 'files'}`}</button>
          </div>
        </section>}
      </main>

      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}
