from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import time
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".heic", ".heif", ".avif"}
SCRIPT_NAMES = (
    "LATIN", "DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL",
    "TELUGU", "KANNADA", "MALAYALAM", "ARABIC", "MEETEI MAYEK", "OL CHIKI",
)


def text_scripts(value: str) -> list[str]:
    counts: Counter[str] = Counter()
    for char in value:
        if not char.isalpha():
            continue
        name = unicodedata.name(char, "")
        for script in SCRIPT_NAMES:
            if script in name:
                counts[script] += 1
                break
    return [name for name, count in counts.most_common() if count >= 2]


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return round(ordered[index], 2)


def image_metadata(path: Path) -> dict[str, object]:
    facts: dict[str, object] = {"bytes": path.stat().st_size}
    try:
        from PIL import Image

        with Image.open(path) as image:
            width, height = image.size
            facts.update({
                "width": width,
                "height": height,
                "megapixels": round(width * height / 1_000_000, 3),
                "shape": "landscape" if width > height else "portrait" if height > width else "square",
                "format": image.format,
            })
    except Exception as exc:
        facts["metadata_error"] = type(exc).__name__
    return facts


def build_report(rows: list[dict[str, object]], manifest: list[str], duplicate_map: dict[str, int], complete: bool) -> dict[str, object]:
    processed = [row for row in rows if row.get("status") == "processed"]
    totals = [float(row.get("elapsed_ms", 0) or 0) for row in processed]
    recognitions = [float((row.get("timings_ms", {}) or {}).get("recognition", 0) or 0) for row in processed]
    return {
        "model": "bodhan-ai/indic-ocr",
        "source": "local API",
        "input_count": len(manifest),
        "completed_count": len(rows),
        "processed_count": len(processed),
        "error_count": len(rows) - len(processed),
        "is_complete": complete,
        "unique_file_count": len(set(duplicate_map.values())),
        "document_type_counts": dict(Counter(str(row.get("document_type", "unknown")) for row in processed)),
        "latency_ms": {
            "mean_server_total": round(statistics.mean(totals), 2) if totals else None,
            "median_server_total": round(statistics.median(totals), 2) if totals else None,
            "p90_server_total": percentile(totals, 0.90),
            "mean_recognition": round(statistics.mean(recognitions), 2) if recognitions else None,
        },
        "aggregate_diagnostics": {
            "no_text": sum("no_text" in row.get("diagnostic_flags", []) for row in processed),
            "sparse_text": sum("sparse_text" in row.get("diagnostic_flags", []) for row in processed),
            "repetitive_output": sum("repetitive_output" in row.get("diagnostic_flags", []) for row in processed),
            "unknown_document_type": sum("unknown_document_type" in row.get("diagnostic_flags", []) for row in processed),
        "primary_identifier_missing": sum("primary_identifier_missing" in row.get("diagnostic_flags", []) for row in processed),
            "warnings_reported": sum(bool(row.get("warnings")) for row in processed),
            "duplicate_samples": sum(row.get("duplicate_of_sample") is not None for row in processed),
        },
        "accuracy_validation": {
            "ground_truth_provided": False,
            "status": "not measured; successful processing and detected text do not prove transcription correctness",
        },
        "privacy": "OCR text and extracted values are not included in this report.",
        "manifest": manifest,
        "samples": rows,
    }


def save_checkpoint(path: Path, report: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local IndicOCR API on a folder; report metrics only.")
    parser.add_argument("--path", type=Path, default=Path(r"C:\Users\admin\Desktop\sample card images"))
    parser.add_argument("--url", default="http://127.0.0.1:4173")
    parser.add_argument("--output", type=Path, default=Path("reports/indic-ocr-78-metrics.json"))
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--resume", action="store_true", help="Skip files already processed in the output checkpoint.")
    parser.add_argument(
        "--only", action="append", default=[], metavar="FILENAME",
        help="Process only this basename; repeat the option for focused regression runs.",
    )
    args = parser.parse_args()

    all_files = sorted(
        (path for path in args.path.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED),
        key=lambda p: p.name.casefold(),
    )
    if args.only:
        wanted = {name.casefold() for name in args.only}
        files = [path for path in all_files if path.name.casefold() in wanted]
        found = {path.name.casefold() for path in files}
        missing = [name for name in args.only if name.casefold() not in found]
        if missing:
            raise SystemExit("Selected image(s) not found: " + ", ".join(missing))
    else:
        files = all_files
    if not files:
        raise SystemExit(f"No supported image files found in {args.path}")

    manifest = [path.name for path in files]
    seen_hashes: dict[str, int] = {}
    duplicate_map: dict[str, int] = {}
    duplicate_of: dict[str, int | None] = {}
    for index, path in enumerate(files, start=1):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        duplicate_of[path.name] = seen_hashes.get(digest)
        seen_hashes.setdefault(digest, index)
        duplicate_map[path.name] = seen_hashes[digest]

    rows: list[dict[str, object]] = []
    if args.resume and args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous.get("model") != "bodhan-ai/indic-ocr" or previous.get("manifest") != manifest:
            raise SystemExit("Resume checkpoint does not match this exact ordered input file list; choose a new --output path.")
        rows = [row for row in previous.get("samples", []) if row.get("status") == "processed"]
    completed_names = {str(row["filename"]) for row in rows}
    print(f"Starting local OCR for {len(files)} files. OCR text and field values will not be printed or written to the report.", flush=True)
    for index, path in enumerate(files, start=1):
        if path.name in completed_names:
            continue
        started = time.perf_counter()
        query = urlencode({"filename": path.name})
        request = Request(
            f"{args.url.rstrip('/')}/api/analyze?{query}",
            data=path.read_bytes(),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=args.timeout) as response:
                result = json.loads(response.read())
            client_elapsed = round((time.perf_counter() - started) * 1000)
            timings = result.get("timings_ms", {}) or {}
            server_elapsed = int(result.get("elapsed_ms", client_elapsed) or client_elapsed)
            doc_type = str(result.get("document_type", "unknown"))
            raw_text = str(result.get("raw_text", "") or "")
            alnum_count = sum(char.isalnum() for char in raw_text)
            glyph_counts = Counter(char for char in raw_text if char.isalnum())
            repeat_ratio = round(max(glyph_counts.values()) / alnum_count, 3) if alnum_count else 0.0
            flags = []
            if alnum_count == 0:
                flags.append("no_text")
            elif alnum_count < 28:
                flags.append("sparse_text")
            if alnum_count >= 20 and repeat_ratio >= 0.35:
                flags.append("repetitive_output")
            if doc_type == "unknown":
                flags.append("unknown_document_type")
            if result.get("warnings"):
                flags.append("warning_present")
            recovery = result.get("ocr_recovery", {}) or {}
            if int(recovery.get("primary_identifier_missing_pages", 0) or 0) > 0:
                flags.append("primary_identifier_missing")
            # The backend represents extracted fields as {key, value}; only
            # retain field keys in this privacy-preserving diagnostics report.
            field_names = sorted({str(item.get("key", "")) for item in result.get("fields", []) if item.get("key")})
            row = {
                "sample": index,
                "filename": path.name,
                "duplicate_of_sample": duplicate_of[path.name],
                "image": image_metadata(path),
                "status": "processed",
                "document_type": doc_type,
                "detected_scripts": text_scripts(raw_text),
                "text_characters": alnum_count,
                "text_lines": sum(bool(line.strip()) for line in raw_text.splitlines()),
                "text_words": len(re.findall(r"\S+", raw_text)),
                "dominant_character_ratio": repeat_ratio,
                "diagnostic_flags": flags,
                "field_names": field_names,
                "elapsed_ms": server_elapsed,
                "timings_ms": timings,
                "ocr_recovery": recovery,
                "warnings": result.get("warnings", []),
            }
            rows.append(row)
        except HTTPError as exc:
            rows.append({"sample": index, "filename": path.name, "status": "http_error", "http_status": exc.code})
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            rows.append({
                "sample": index,
                "filename": path.name,
                "status": "client_error",
                "error_type": type(exc).__name__,
            })

        rows.sort(key=lambda row: int(row["sample"]))
        complete = len(rows) == len(files)
        report = build_report(rows, manifest, duplicate_map, complete)
        save_checkpoint(args.output, report)
        processed_count = int(report["processed_count"])
        errors = int(report["error_count"])
        if index == 1 or index % 5 == 0 or index == len(files):
            average = report["latency_ms"]["mean_server_total"]
            avg = round(float(average) / 1000, 2) if average is not None else 0
            print(f"Progress {len(rows)}/{len(files)} | processed {processed_count} | errors {errors} | mean server time {avg}s | checkpoint saved", flush=True)

    rows.sort(key=lambda row: int(row["sample"]))
    complete = len(rows) == len(files)
    report = build_report(rows, manifest, duplicate_map, complete)
    save_checkpoint(args.output, report)
    print(f"Finished: {report['processed_count']}/{len(files)} processed, {report['error_count']} request errors.", flush=True)
    print(json.dumps({key: report[key] for key in ("document_type_counts", "latency_ms", "accuracy_validation")}, ensure_ascii=False, indent=2))
    print(f"Metrics report: {args.output.resolve()}")
    return 0 if report["is_complete"] and report["error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
