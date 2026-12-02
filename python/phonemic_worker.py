"""
Local Pure-Acoustic Arabic Phoneme CTC Worker (Zero Gemini / Zero Azure).
Loads MostafaMaroof/wav2vec2-arabic-phoneme-asr (Apache-2.0) once and serves
JSON-lines requests over stdin/stdout with per-phoneme millisecond timings and
CTC softmax posterior confidences.
"""

import base64
import io
import json
import os
import sys
import time
import warnings

# Prefer D:\hf_cache if present so C:\ stays unburdened, unless HF_HOME is explicitly set
if not os.environ.get("HF_HOME"):
    if os.path.isdir(r"D:\hf_cache"):
        os.environ["HF_HOME"] = r"D:\hf_cache"
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

MODEL_ID = os.environ.get("MUFAKKIK_PHONEME_MODEL", "MostafaMaroof/wav2vec2-arabic-phoneme-asr")
SKIP_TOKENS = {"|", "[UNK]", "[PAD]", "<s>", "</s>", "sil"}
PAD_SILENCE_SEC = 0.22  # 220ms edge silence prevents CNN edge truncation on short endings
FRAME_MS = 20


class PhonemicAsrService:
    def __init__(self, model_id: str = MODEL_ID):
        t0 = time.time()
        local_only = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true")
        try:
            self.fe = Wav2Vec2FeatureExtractor.from_pretrained(model_id, local_files_only=True)
            vocab_path = hf_hub_download(repo_id=model_id, filename="vocab.json", local_files_only=True)
            self.model = Wav2Vec2ForCTC.from_pretrained(model_id, local_files_only=True).eval()
        except Exception:
            if local_only:
                raise
            self.fe = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
            vocab_path = hf_hub_download(repo_id=model_id, filename="vocab.json")
            self.model = Wav2Vec2ForCTC.from_pretrained(model_id).eval()

        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.id2tok = {int(idx): tok for tok, idx in self.vocab.items()}

        # Warm up PyTorch CPU kernels once at boot so first user recording runs at steady ~2-5s speed
        try:
            dummy = np.zeros(6400, dtype=np.float32)
            warm_inputs = self.fe(dummy, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                _ = self.model(**warm_inputs).logits
        except Exception:
            pass

        self.load_ms = round((time.time() - t0) * 1000)

    def infer_wav_bytes(self, wav_bytes: bytes):
        t0 = time.time()
        data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != 16000:
            data = resample_poly(data, 16000, sr).astype(np.float32)

        orig_duration_ms = round(len(data) / 16.0)

        # Soft energy gate: attenuate dead room-noise / breathing silence (> 300ms low-RMS spans)
        # so Wav2Vec2 CTC does not hallucinate stray consonants during pauses
        win = 320  # 20ms at 16kHz
        num_wins = len(data) // win
        if num_wins >= 15:
            frame_rms = np.array([float(np.sqrt(np.mean(data[i*win:(i+1)*win]**2))) for i in range(num_wins)], dtype=np.float32)
            p20 = float(np.percentile(frame_rms, 20))
            p95 = float(np.percentile(frame_rms, 95))
            speech_thr = max(0.006, p20 * 2.2, p95 * 0.11)
            active = frame_rms >= speech_thr
            # Dilate active speech by +/- 8 frames (160ms) so soft consonant onsets/offsets are never clipped
            dilated = active.copy()
            for idx_w in range(num_wins):
                if active[idx_w]:
                    lo = max(0, idx_w - 8)
                    hi = min(num_wins, idx_w + 9)
                    dilated[lo:hi] = True
            cleaned = data.copy()
            for idx_w in range(num_wins):
                if not dilated[idx_w]:
                    cleaned[idx_w*win:(idx_w+1)*win] *= 0.05
            data = cleaned

        pad_samples = int(PAD_SILENCE_SEC * 16000)
        pad_ms = round(PAD_SILENCE_SEC * 1000)
        padded = np.concatenate([np.zeros(pad_samples, dtype=np.float32), data, np.zeros(pad_samples, dtype=np.float32)])

        # Peak-normalize gentle microphone input cleanly before CNN feature extraction
        peak = float(np.max(np.abs(padded))) if padded.size > 0 else 0.0
        if 0.005 < peak < 0.7:
            padded = np.clip(padded * min(12.0, 0.85 / peak), -1.0, 1.0)

        inputs = self.fe(padded, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]  # [T, V]
            probs = torch.softmax(logits, dim=-1)

        top_vals, top_ids = torch.topk(probs, k=2, dim=-1)
        best_ids = top_ids[:, 0].tolist()

        # Group consecutive identical emission frames cleanly into timed phoneme events
        phonemes = []
        run_id = None
        run_frames = []

        def flush_run(tok_id, frames):
            if tok_id is None or not frames:
                return
            tok = self.id2tok.get(tok_id, "")
            if tok in SKIP_TOKENS:
                return
            start_frame = frames[0]
            end_frame = frames[-1] + 1
            start_ms = max(0, start_frame * FRAME_MS - pad_ms)
            end_ms = max(start_ms + FRAME_MS, end_frame * FRAME_MS - pad_ms)
            # Peak CTC posterior within the phoneme span measures true acoustic certainty
            max_prob = float(max(top_vals[f, 0].item() for f in frames))
            mean_prob = float(sum(top_vals[f, 0].item() for f in frames) / len(frames))
            best_frame = max(frames, key=lambda f: float(top_vals[f, 0].item()))
            alt_id = int(top_ids[best_frame, 1].item())
            alt_tok = self.id2tok.get(alt_id, "")
            alt_prob = float(top_vals[best_frame, 1].item())
            phonemes.append({
                "token": tok,
                "startMs": start_ms,
                "endMs": min(orig_duration_ms + 40, end_ms),
                "confidence": round(max_prob * 0.65 + mean_prob * 0.35, 3),
                "altToken": alt_tok if alt_tok not in SKIP_TOKENS and alt_prob >= 0.04 else None,
                "altConfidence": round(alt_prob, 3) if alt_tok not in SKIP_TOKENS and alt_prob >= 0.04 else 0.0,
            })

        for f_idx, idx in enumerate(best_ids):
            if idx != run_id:
                flush_run(run_id, run_frames)
                run_id = idx
                run_frames = [f_idx]
            else:
                run_frames.append(f_idx)
        flush_run(run_id, run_frames)

        # Normalize low-confidence short consonant dips only? Keep completely raw!
        mean_conf = round(sum(p["confidence"] for p in phonemes) / max(len(phonemes), 1), 3)
        return {
            "ok": True,
            "modelId": MODEL_ID,
            "durationMs": orig_duration_ms,
            "inferenceMs": round((time.time() - t0) * 1000),
            "meanConfidence": mean_conf,
            "phonemes": phonemes,
        }


def main():
    try:
        service = PhonemicAsrService()
        sys.stdout.write(json.dumps({"ready": True, "modelId": MODEL_ID, "loadMs": service.load_ms}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception as exc:
        sys.stdout.write(json.dumps({"ready": False, "error": str(exc)}, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        sys.exit(1)

    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            req_id = req.get("id")
            if req.get("audioPath"):
                with open(req["audioPath"], "rb") as f:
                    wav_bytes = f.read()
            else:
                wav_bytes = base64.b64decode(req["audioBase64"])
            res = service.infer_wav_bytes(wav_bytes)
            res["id"] = req_id
            sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "id": req.get("id") if isinstance(locals().get("req"), dict) else None, "error": str(exc)}, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
