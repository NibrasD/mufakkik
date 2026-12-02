FROM python:3.12-slim

ENV NODE_ENV=production \
    PORT=7860 \
    HF_HOME=/app/.hf_cache \
    MUFAKKIK_PHONEME_MODEL=MostafaMaroof/wav2vec2-arabic-phoneme-asr

WORKDIR /app

# Install system audio libs + Node.js 22
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl libsndfile1 ffmpeg \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Install Python ML deps & pre-cache the Arabic phoneme CTC weights into image
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && python -c "from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC; from huggingface_hub import hf_hub_download; m='MostafaMaroof/wav2vec2-arabic-phoneme-asr'; Wav2Vec2FeatureExtractor.from_pretrained(m); hf_hub_download(m,'vocab.json'); Wav2Vec2ForCTC.from_pretrained(m)" \
    && chmod -R 777 /app/.hf_cache

ENV HF_HUB_OFFLINE=1

COPY package*.json ./
RUN npm ci --no-audit --no-fund

COPY . .
RUN npm run build

EXPOSE 7860
CMD ["node", "server.js"]
