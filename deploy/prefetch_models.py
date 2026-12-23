"""Download both models into HF_HOME (run once, so the first user request is not a long download)."""
from huggingface_hub import snapshot_download

for repo in ("ibm-granite/granite-docling-v2-500m", "SalahALHaismawi/Nuqta-Arabic-OCR-0.8B"):
    print("downloading", repo, flush=True)
    print(snapshot_download(repo))
