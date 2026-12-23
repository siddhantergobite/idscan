"""GPU service: python -m uvicorn granite_server:app --port 8001   (run from the scripts folder).

On Colab: install the packages, run this, expose the port (e.g. cloudflared), then start the
local backend with GRANITE_REMOTE_URL=https://<tunnel-url>.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import io

from fastapi import FastAPI, Request
from PIL import Image

from backend.app.granite_engine import GraniteEngine

app = FastAPI()
engine = GraniteEngine()


@app.get("/health")
def health():
    return {"status": "ok" if engine.ready() else "starting", "device": engine.device}


@app.post("/read")
async def read(request: Request):
    image = Image.open(io.BytesIO(await request.body()))
    return {"doclang": engine.read(image)}
