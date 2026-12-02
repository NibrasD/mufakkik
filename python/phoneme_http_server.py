"""
Standalone HTTP Phoneme Inference Microservice wrapping PhonemicAsrService
for split cloud hosting (e.g. Hugging Face Spaces 16GB / Modal GPU / VPS)
while keeping zero external LLM / Azure dependencies.
"""

import base64
import os
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

try:
    from python.phonemic_worker import MODEL_ID, PhonemicAsrService
except ImportError:
    from phonemic_worker import MODEL_ID, PhonemicAsrService

app = FastAPI(title="Mufakkik Phonemic CTC Engine")
service = PhonemicAsrService()
EXPECTED_SECRET = os.environ.get("MUFAKKIK_PHONEME_SECRET", "").strip()


class InferPayload(BaseModel):
    audioBase64: str


@app.get("/health")
def health():
    return {"ok": True, "modelId": MODEL_ID, "loadMs": service.load_ms}


@app.post("/infer")
def infer(payload: InferPayload, authorization: str | None = Header(default=None)):
    if EXPECTED_SECRET:
        expected = f"Bearer {EXPECTED_SECRET}"
        if authorization != expected:
            raise HTTPException(status_code=401, detail="UNAUTHORIZED")
    wav_bytes = base64.b64decode(payload.audioBase64)
    return service.infer_wav_bytes(wav_bytes)
