"""
Optional 1-command GPU Deployment on Modal ($30/mo free tier, ~0.2s per Arabic sentence)
while hosting the lightweight Mufakkik web app on Render / custom domain.

Deploy:
  pip install modal
  modal setup
  modal secret create mufakkik-phoneme-secret MUFAKKIK_PHONEME_SECRET=<YOUR_SECRET>
  modal deploy python/modal_phoneme_app.py

Then set MUFAKKIK_REMOTE_PHONEME_URL to the printed Modal web URL in Render / Node .env.
"""

import modal

MODEL_ID = "MostafaMaroof/wav2vec2-arabic-phoneme-asr"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install(
        "torch>=2.2.0",
        "transformers>=4.45.0",
        "huggingface-hub>=0.25.0",
        "soundfile>=0.12.1",
        "scipy>=1.11.0",
        "numpy>=1.26.0",
        "fastapi>=0.115.0",
    )
    .run_commands(
        f'python -c "from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC; from huggingface_hub import hf_hub_download; Wav2Vec2FeatureExtractor.from_pretrained(\'{MODEL_ID}\'); hf_hub_download(\'{MODEL_ID}\',\'vocab.json\'); Wav2Vec2ForCTC.from_pretrained(\'{MODEL_ID}\')"'
    )
)

app = modal.App("mufakkik-phoneme-ctc", image=image)


@app.cls(
    cpu=4.0,
    memory=4096,
    scaledown_window=60,
    secrets=[modal.Secret.from_name("mufakkik-phoneme-secret")],
)
class MufakkikPhonemeWorker:
    @modal.enter()
    def load_model(self):
        import json, torch, numpy as np
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID, local_files_only=True)
        vocab_path = hf_hub_download(repo_id=MODEL_ID, filename="vocab.json", local_files_only=True)
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        self.id2tok = {int(idx): tok for tok, idx in vocab.items()}
        self.model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID, local_files_only=True).to(self.device).eval()

        # Warmup pass
        dummy = np.zeros(6400, dtype=np.float32)
        inputs = self.fe(dummy, sampling_rate=16000, return_tensors="pt").to(self.device)
        with torch.no_grad():
            _ = self.model(**inputs).logits

    @modal.asgi_app()
    def web(self):
        import base64, io, os, time
        import numpy as np
        import soundfile as sf
        import torch
        from fastapi import FastAPI, Header, HTTPException
        from pydantic import BaseModel
        from scipy.signal import resample_poly

        api = FastAPI(title="Mufakkik Remote Phoneme CTC")
        expected_secret = os.environ.get("MUFAKKIK_PHONEME_SECRET", "").strip()
        skip = {"|", "[UNK]", "[PAD]", "<s>", "</s>", "sil"}

        class Payload(BaseModel):
            audioBase64: str

        @api.get("/health")
        def health():
            return {"ok": True, "modelId": MODEL_ID, "device": self.device}

        @api.post("/infer")
        def infer(payload: Payload, authorization: str | None = Header(default=None)):
            if expected_secret and authorization != f"Bearer {expected_secret}":
                raise HTTPException(status_code=401, detail="UNAUTHORIZED")
            t0 = time.time()
            wav_bytes = base64.b64decode(payload.audioBase64)
            data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != 16000:
                data = resample_poly(data, 16000, sr).astype(np.float32)

            orig_ms = round(len(data) / 16.0)
            # Soft 20ms RMS silence gating to attenuate room noise/breathing
            win = 320
            n_frames = len(data) // win
            if n_frames > 0:
                rms = np.sqrt(np.mean(data[: n_frames * win].reshape(n_frames, win) ** 2, axis=1))
                peak_rms = float(np.max(rms)) if rms.size > 0 else 0.0
                if peak_rms > 0.015:
                    thresh = max(0.010, peak_rms * 0.085)
                    gate = np.where(rms >= thresh, 1.0, 0.08).astype(np.float32)
                    # Smooth 1 frame around speech edges
                    padded_gate = np.pad(gate, (1, 1), mode="edge")
                    gate = np.maximum.reduce([padded_gate[:-2], padded_gate[1:-1], padded_gate[2:]])
                    gated = data.copy()
                    gated[: n_frames * win] *= np.repeat(gate, win)
                    data = gated

            pad_ms = 220
            pad_samples = int(0.22 * 16000)
            padded = np.concatenate([np.zeros(pad_samples, dtype=np.float32), data, np.zeros(pad_samples, dtype=np.float32)])
            peak = float(np.max(np.abs(padded))) if padded.size > 0 else 0.0
            if 0.005 < peak < 0.7:
                padded = np.clip(padded * min(12.0, 0.85 / peak), -1.0, 1.0)

            inputs = self.fe(padded, sampling_rate=16000, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits[0].cpu()
                probs = torch.softmax(logits, dim=-1)

            top_vals, top_ids = torch.topk(probs, k=2, dim=-1)
            best_ids = top_ids[:, 0].tolist()
            phonemes, run_id, run_frames = [], None, []

            def flush(tok_id, frames):
                if tok_id is None or not frames:
                    return
                tok = self.id2tok.get(tok_id, "")
                if tok in skip:
                    return
                s_ms = max(0, frames[0] * 20 - pad_ms)
                e_ms = max(s_ms + 20, (frames[-1] + 1) * 20 - pad_ms)
                max_p = float(max(top_vals[f, 0].item() for f in frames))
                mean_p = float(sum(top_vals[f, 0].item() for f in frames) / len(frames))
                bf = max(frames, key=lambda f: float(top_vals[f, 0].item()))
                alt_tok = self.id2tok.get(int(top_ids[bf, 1].item()), "")
                alt_p = float(top_vals[bf, 1].item())
                phonemes.append({
                    "token": tok,
                    "startMs": s_ms,
                    "endMs": min(orig_ms + 40, e_ms),
                    "confidence": round(max_p * 0.65 + mean_p * 0.35, 3),
                    "altToken": alt_tok if alt_tok not in skip and alt_p >= 0.04 else None,
                    "altConfidence": round(alt_p, 3) if alt_tok not in skip and alt_p >= 0.04 else 0.0,
                })

            for f_i, idx in enumerate(best_ids):
                if idx != run_id:
                    flush(run_id, run_frames)
                    run_id, run_frames = idx, [f_i]
                else:
                    run_frames.append(f_i)
            flush(run_id, run_frames)

            return {
                "ok": True,
                "modelId": MODEL_ID,
                "durationMs": orig_ms,
                "inferenceMs": round((time.time() - t0) * 1000),
                "meanConfidence": round(sum(p["confidence"] for p in phonemes) / max(len(phonemes), 1), 3),
                "phonemes": phonemes,
            }
        return api
