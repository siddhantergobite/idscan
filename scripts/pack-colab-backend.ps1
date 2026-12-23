$ErrorActionPreference = 'Stop'

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Project Python was not found at $Python. Activate the project environment or update this script."
}

Push-Location $ProjectRoot
try {
    @'
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path.cwd()
source = root / "backend"
target = root / "card-masking-backend.zip"
if not (source / "app" / "main.py").is_file():
    raise SystemExit("backend/app/main.py is missing")

with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
    for path in sorted(source.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            archive.write(path, path.relative_to(root).as_posix())

with ZipFile(target) as archive:
    names = archive.namelist()
    if "backend/app/main.py" not in names:
        raise SystemExit("ZIP validation failed: backend/app/main.py is missing")
    if any("\\" in name for name in names):
        raise SystemExit("ZIP validation failed: archive paths must use forward slashes")

print(f"Created {target} with {len(names)} backend files ({target.stat().st_size:,} bytes).")
'@ | & $Python -
    if ($LASTEXITCODE -ne 0) {
        throw 'Backend ZIP creation failed.'
    }
}
finally {
    Pop-Location
}
