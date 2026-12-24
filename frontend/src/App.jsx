import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

const API_BASE = (import.meta.env.BASE_URL || '/').replace(/\/$/, '');
const MAX_FILE_SIZE = 25 * 1024 * 1024;
const SUPPORTED_FILES = /\.(jpe?g|png|webp|bmp|gif|tiff?|heic|heif|avif|pdf)$/i;

function UploadIcon() {
  return <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 15V3m0 0L7.5 7.5M12 3l4.5 4.5M5 14v5a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>;
}

const MODELS = [{ value: '1', label: 'Model 1' }, { value: '2', label: 'Model 2' }];

/** One dropdown that carries its own name: "Select the model" is inside the control and at the top of the list. */
function ModelPicker({ value, onChange, disabled }) {
  const [open, setOpen] = useState(false);
  const root = useRef(null);
  const current = MODELS.find((m) => m.value === value) || MODELS[0];

  useEffect(() => {
    if (!open) return undefined;
    const away = (event) => { if (!root.current?.contains(event.target)) setOpen(false); };
    document.addEventListener('mousedown', away);
    return () => document.removeEventListener('mousedown', away);
  }, [open]);
  useEffect(() => { if (disabled) setOpen(false); }, [disabled]);

  const pick = (next) => { onChange(next); setOpen(false); root.current?.querySelector('button')?.focus(); };
  const move = (step) => pick(MODELS[(MODELS.indexOf(current) + step + MODELS.length) % MODELS.length].value);
  const onKeyDown = (event) => {
    if (event.key === 'Escape') setOpen(false);
    else if (event.key === 'ArrowDown') { event.preventDefault(); if (open) move(1); else setOpen(true); }
    else if (event.key === 'ArrowUp') { event.preventDefault(); if (open) move(-1); else setOpen(true); }
  };

  return (
    <div className="dropdown" ref={root} onKeyDown={onKeyDown}>
      <button type="button" className="dropdown-button" aria-haspopup="listbox" aria-expanded={open} disabled={disabled} onClick={() => setOpen(!open)}>
        <span className="dropdown-caption">Select the model</span>
        <span className="dropdown-value">{current.label}</span>
        <svg viewBox="0 0 12 8" width="12" height="8" fill="none" aria-hidden="true"><path d="M1 1.5 6 6.5l5-5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" /></svg>
      </button>
      {open && (
        <div className="dropdown-menu">
          <div className="dropdown-heading" id="model-menu-heading">Select the model</div>
          <ul role="listbox" aria-labelledby="model-menu-heading">
            {MODELS.map((m) => (
              <li key={m.value} role="option" aria-selected={m.value === value} className={m.value === value ? 'selected' : ''} onClick={() => pick(m.value)}>
                {m.label}
                {m.value === value && <svg viewBox="0 0 16 12" width="14" height="10" fill="none" aria-hidden="true"><path d="m1.5 6 4 4 9-9" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" /></svg>}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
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

function FileCard({ item, onRemove, disabled }) {
  const [copied, setCopied] = useState(false);
  const [copyFailed, setCopyFailed] = useState(false);
  const [previewFailed, setPreviewFailed] = useState(false);
  const [viewing, setViewing] = useState(false);
  const { result } = item;
  const visibleWarnings = result?.warnings || [];
  const hasRecognizedText = Boolean(result?.raw_text?.trim());
  const needsReview = item.status === 'done' && (
    !hasRecognizedText || visibleWarnings.length > 0 || result?.document_type === 'unknown'
  );
  const isImage = /\.(jpe?g|png|webp|bmp|gif|tiff?|heic|heif|avif)$/i.test(item.file.name);
  const isPdf = /\.pdf$/i.test(item.file.name);

  useEffect(() => {
    if (!viewing) return undefined;
    const onKey = (event) => { if (event.key === 'Escape') setViewing(false); };
    document.addEventListener('keydown', onKey);
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.removeEventListener('keydown', onKey);
      document.body.style.overflow = previousOverflow;
    };
  }, [viewing]);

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
        <div className="file-card-title">
          <span className="file-name" title={item.file.name}>{item.file.name}</span>
          <span className="file-size">{isImage ? 'IMAGE' : 'PDF'} · {formatBytes(item.file.size)}</span>
        </div>
        <button type="button" className="original-file-link" onClick={() => setViewing(true)}>View original</button>
        <button className="remove-file" onClick={onRemove} disabled={disabled} aria-label={`Remove ${item.file.name}`}><span aria-hidden="true">×</span></button>
      </header>

      <div className={`card-preview${(!isImage || previewFailed) ? ' card-preview-document' : ''}`}>
        {isImage && !previewFailed ? <img src={item.url} alt={`Original preview of ${item.file.name}`} onError={() => setPreviewFailed(true)} /> : isPdf && !previewFailed ? <iframe className="pdf-preview-frame" src={`${item.url}#toolbar=0&navpanes=0&scrollbar=0&view=FitH`} title={`Original PDF preview of ${item.file.name}`} loading="lazy" onError={() => setPreviewFailed(true)} /> : <div className="document-placeholder"><FileIcon /><span>{isImage ? 'Preview unavailable' : 'PDF preview unavailable'}</span></div>}
      </div>

      <div className={`card-processing processing-${item.status}${needsReview ? ' processing-review' : ''}`}>
        <span className="processing-dot" />
        <span>{item.status === 'queued' ? 'Queued for analysis' : item.status === 'processing' ? 'Extracting text…' : item.status === 'done' ? (!hasRecognizedText ? 'No text detected - review image' : needsReview ? 'Document not recognized' : 'Processed') : 'Could not analyze this file'}</span>
        {item.error && <p className="card-error">{item.error}</p>}
      </div>

      {result && <section className="extraction-panel" aria-label={`Extracted fields from ${item.file.name}`}>
        <hr className="card-divider" />
        <div className="extraction-heading">
          <div>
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

      {viewing && createPortal(
        <div className="viewer-backdrop" onClick={() => setViewing(false)}>
          <div className="viewer" role="dialog" aria-modal="true" aria-label={`Original file ${item.file.name}`} onClick={(event) => event.stopPropagation()}>
            <div className="viewer-header">
              <span className="viewer-title">{item.file.name}</span>
              <button type="button" className="viewer-close" onClick={() => setViewing(false)} aria-label="Close" autoFocus>×</button>
            </div>
            <div className="viewer-body">
              {isImage && !previewFailed
                ? <img src={item.url} alt={`Original ${item.file.name}`} />
                : isPdf
                  ? <iframe src={item.url} title={`Original ${item.file.name}`} />
                  : <p className="viewer-empty">Preview is not available for this file type.</p>}
            </div>
          </div>
        </div>,
        document.body,
      )}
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
    if (isAnalyzing) return;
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
      notify(serviceStatus === 'starting' || serviceStatus === 'checking'
        ? 'The service is still starting. Please try again in a moment.'
        : 'The service is not reachable right now. Please try again shortly.');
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
          if (!response.ok) throw new Error(payload.detail || 'This file could not be processed.');
          setFiles((current) => current.map((entry) => entry.id === item.id ? { ...entry, status: 'done', result: payload, error: '' } : entry));
        } catch (error) {
          setFiles((current) => current.map((entry) => entry.id === item.id ? { ...entry, status: 'error', error: error.message || 'The service could not be reached.' } : entry));
        }
      }
    };
    await Promise.all(Array.from({ length: Math.min(2, pending.length) }, worker));
    setIsAnalyzing(false);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    if (isAnalyzing) return;
    addFiles(event.dataTransfer.files);
  };

  const completeCount = files.filter((item) => item.status === 'done').length;
  const processingCount = files.filter((item) => item.status === 'processing').length;
  const waitingCount = files.filter((item) => item.status === 'queued').length;
  const failedCount = files.filter((item) => item.status === 'error').length;
  const queuedCount = files.length - completeCount;
  const serviceMessage = serviceOnline
    ? ''
    : serviceStatus === 'failed'
      ? 'The service failed to start. Please contact the administrator.'
      : serviceStatus === 'offline'
        ? 'The service is not reachable right now.'
        : 'The service is starting…';

  return (
    <div className="page-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="https://ergobite.com" target="_blank" rel="noreferrer"><img src={`${import.meta.env.BASE_URL}ergobite-logo.png`} alt="Ergobite" width="144" height="36" /></a>
        </div>
      </header>

      <section className="hero">
        <div className="hero-inner">
          <h1>Document Text Extraction</h1>
          <p className="hero-sub">Extract details from Aadhaar, Emirates ID, passports and driving licences.</p>
          <ul className="doc-chips" aria-label="Supported documents">
            <li>Aadhaar</li>
            <li>Emirates ID</li>
            <li>Passport</li>
            <li>Driving licence</li>
          </ul>
        </div>
        <span className="hero-art" aria-hidden="true"><i /><i /><i /><i /><i /></span>
      </section>

      <main id="top" className="main-content">
        <div className="panel">
          <div className="panel-head">
            <div>
              <h2>Upload documents</h2>
              <p>Images and PDFs, several at a time.</p>
            </div>
            <div className="toolbar">
              <ModelPicker value={model} onChange={setModel} disabled={isAnalyzing} />
            </div>
          </div>

        <section
          className={`dropzone${isDragging && !isAnalyzing ? ' dragging' : ''}${files.length ? ' compact' : ''}${isAnalyzing ? ' locked' : ''}`}
          aria-disabled={isAnalyzing}
          onDragEnter={(event) => { event.preventDefault(); if (!isAnalyzing) setIsDragging(true); }}
          onDragOver={(event) => event.preventDefault()}
          onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setIsDragging(false); }}
          onDrop={handleDrop}
          aria-label="Upload multiple card images or PDFs"
        >
          <input ref={inputRef} className="file-input" type="file" multiple disabled={isAnalyzing} accept=".jpg,.jpeg,.png,.webp,.bmp,.gif,.tif,.tiff,.heic,.heif,.avif,.pdf,application/pdf" onChange={(event) => { addFiles(event.target.files); event.target.value = ''; }} />
          <div className="empty-upload">
            <UploadIcon />
            <h2>{isAnalyzing ? 'Analysis in progress' : isDragging ? 'Drop files to add them to your batch' : 'Drop card files here'}</h2>
            {isAnalyzing
              ? <p className="browse-line">Uploads are locked until the current batch finishes.</p>
              : <p className="browse-line">or <button type="button" className="text-button" onClick={() => inputRef.current?.click()}>browse files</button> from your device</p>}
            <p className="file-types">JPG, PNG, WEBP, TIFF, HEIC or PDF · up to 25 MB per file</p>
          </div>
        </section>
        </div>

        {files.length > 0 && <section className="queue-section" aria-label="Files to analyze">
          <div className="section-heading">
            <div>
              <h2>{files.length} {files.length === 1 ? 'file' : 'files'}</h2>
              <p className="queue-summary">{[
                `${completeCount} complete`,
                processingCount ? `${processingCount} processing` : '',
                waitingCount ? `${waitingCount} waiting` : '',
                failedCount ? `${failedCount} failed` : '',
              ].filter(Boolean).join(' · ')}</p>
            </div>
            <div className="queue-heading-actions">
              <button className="button button-primary add-more-button" onClick={() => inputRef.current?.click()} disabled={isAnalyzing}><UploadIcon />Add more files</button>
              <button className="button button-secondary clear-all-button" onClick={clearFiles} disabled={isAnalyzing}>Clear all</button>
            </div>
          </div>
          <div className="file-card-grid">
            {files.map((item) => <FileCard key={item.id} item={item} onRemove={() => removeFile(item.id)} disabled={isAnalyzing} />)}
          </div>
          <div className="queue-actions">
            {serviceMessage && <p>{serviceMessage}</p>}
              <button className="button button-primary" onClick={analyzeAll} disabled={isAnalyzing || queuedCount === 0 || !serviceOnline}>{isAnalyzing ? <><span className="spinner" /> Analyzing batch…</> : !serviceOnline ? (serviceStatus === 'checking' ? 'Checking…' : serviceStatus === 'starting' ? 'Starting…' : serviceStatus === 'failed' ? 'Unavailable' : 'Offline') : `Analyze all ${queuedCount} ${queuedCount === 1 ? 'file' : 'files'}`}</button>
          </div>
        </section>}
      </main>

      <footer className="site-footer">
        <div className="footer-inner">
          <span>© {new Date().getFullYear()} Ergobite Tech Solutions Pvt Ltd</span>
        </div>
      </footer>

      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}
