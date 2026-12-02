import 'dotenv/config';
import express from 'express';
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';
import { z } from 'zod';
import { analyzeReadingWithRasd, type SpokenTokenInput } from './src/engine/rasdAligner';
import {
  buildRuleBasedMorphEntry,
  lookupMorphologyEntry,
  type MorphologicalWordEntry,
} from './src/engine/mishkahMorphology';
import { cleanArabicToken, normalizeForMatching } from './src/engine/arabicLinguistics';
import { analyzeWavAcoustics } from './src/engine/wavAcousticAnalyzer';
import { alignPhonemeStreamToWords, type TimedPhonemeEmission } from './src/engine/phonemicWordAligner';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 4175);
const PYTHON_BIN = process.env.MUFAKKIK_PYTHON || 'python';
const WORKER_SCRIPT = path.join(__dirname, 'python', 'phonemic_worker.py');
const MODEL_ID = process.env.MUFAKKIK_PHONEME_MODEL || 'MostafaMaroof/wav2vec2-arabic-phoneme-asr';
const REMOTE_PHONEME_URL = (process.env.MUFAKKIK_REMOTE_PHONEME_URL || '').trim().replace(/\/+$/, '');
const REMOTE_PHONEME_SECRET = (process.env.MUFAKKIK_PHONEME_SECRET || '').trim();

interface PhonemicWorkerResponse {
  ok?: boolean;
  ready?: boolean;
  id?: string;
  modelId?: string;
  loadMs?: number;
  durationMs?: number;
  inferenceMs?: number;
  meanConfidence?: number;
  phonemes?: TimedPhonemeEmission[];
  error?: string;
}

class PhonemicWorkerBridge {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private readyPromise: Promise<void> | null = null;
  private ready = false;
  private lastError = '';
  private pending = new Map<
    string,
    { resolve: (val: PhonemicWorkerResponse) => void; reject: (err: Error) => void; timer: NodeJS.Timeout }
  >();
  private queueTail: Promise<void> = Promise.resolve();
  private reqCounter = 0;

  isReady() {
    return this.ready;
  }

  getLastError() {
    return this.lastError;
  }

  async ensureStarted(): Promise<void> {
    if (this.ready && this.proc && !this.proc.killed) return;
    if (this.readyPromise) return this.readyPromise;

    this.readyPromise = new Promise<void>((resolve, reject) => {
      const proc = spawn(PYTHON_BIN, ['-u', WORKER_SCRIPT], {
        stdio: ['pipe', 'pipe', 'pipe'],
        env: { ...process.env },
      });
      this.proc = proc;
      let settled = false;

      const bootTimer = setTimeout(() => {
        if (!settled) {
          settled = true;
          this.lastError = 'PHONEME_WORKER_BOOT_TIMEOUT';
          reject(new Error('انتهت مهلة تهيئة محرّك الفونيمات المحلي (Wav2Vec2).'));
        }
      }, 90_000);

      const rl = readline.createInterface({ input: proc.stdout });
      rl.on('line', (line) => {
        const trimmed = line.trim();
        if (!trimmed) return;
        let msg: PhonemicWorkerResponse;
        try {
          msg = JSON.parse(trimmed) as PhonemicWorkerResponse;
        } catch {
          return;
        }

        if (!settled && typeof msg.ready === 'boolean') {
          clearTimeout(bootTimer);
          settled = true;
          if (msg.ready) {
            this.ready = true;
            this.lastError = '';
            console.log(`[Mufakkik Phonemic Worker] Ready: ${msg.modelId} (boot+warmup=${msg.loadMs}ms)`);
            resolve();
          } else {
            this.lastError = msg.error || 'WORKER_INIT_FAILED';
            reject(new Error(msg.error || 'تعذّر تحميل نموذج الفونيمات المحلي.'));
          }
          return;
        }

        if (msg.id && this.pending.has(msg.id)) {
          const entry = this.pending.get(msg.id)!;
          clearTimeout(entry.timer);
          this.pending.delete(msg.id);
          entry.resolve(msg);
        }
      });

      proc.stderr.on('data', (chunk) => {
        const text = chunk.toString('utf8').trim();
        if (text && !text.includes('FutureWarning') && !text.includes('UserWarning')) {
          console.warn('[Phonemic Worker stderr]', text.slice(0, 260));
        }
      });

      proc.on('exit', (code) => {
        this.ready = false;
        this.proc = null;
        this.readyPromise = null;
        clearTimeout(bootTimer);
        if (!settled) {
          settled = true;
          reject(new Error(`PHONEME_WORKER_EXITED_${code ?? 'null'}`));
        }
        for (const [id, entry] of this.pending.entries()) {
          clearTimeout(entry.timer);
          entry.reject(new Error('انقطع محرّك التحليل الصوتي المحلي وأُعيد تشغيله.'));
          this.pending.delete(id);
        }
      });
    });

    try {
      await this.readyPromise;
    } catch (err) {
      this.readyPromise = null;
      throw err;
    }
  }

  async inferWavBase64(audioBase64: string): Promise<PhonemicWorkerResponse> {
    if (REMOTE_PHONEME_URL) {
      const resp = await fetch(`${REMOTE_PHONEME_URL}/infer`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(REMOTE_PHONEME_SECRET ? { Authorization: `Bearer ${REMOTE_PHONEME_SECRET}` } : {}),
        },
        body: JSON.stringify({ audioBase64 }),
        signal: AbortSignal.timeout(45_000),
      });
      if (!resp.ok) {
        throw new Error(`REMOTE_PHONEME_HTTP_${resp.status}`);
      }
      return (await resp.json()) as PhonemicWorkerResponse;
    }

    const task = async (): Promise<PhonemicWorkerResponse> => {
      await this.ensureStarted();
      if (!this.proc || !this.proc.stdin.writable) {
        throw new Error('محرّك الفونيمات المحلي غير متاح حاليًا.');
      }

      const id = `req_${++this.reqCounter}`;
      return new Promise<PhonemicWorkerResponse>((resolve, reject) => {
        const timer = setTimeout(() => {
          this.pending.delete(id);
          reject(new Error('تجاوز تحليل الفونيمات الزمن المتوقع (٤٥ ثانية).'));
        }, 45_000);

        this.pending.set(id, { resolve, reject, timer });
        this.proc!.stdin.write(`${JSON.stringify({ id, audioBase64 })}\n`);
      });
    };

    const next = this.queueTail.then(task, task);
    this.queueTail = next.then(
      () => undefined,
      () => undefined
    );
    return next;
  }
}

const workerBridge = new PhonemicWorkerBridge();

function buildLocalMorphMap(words: string[]): Record<string, MorphologicalWordEntry> {
  const result: Record<string, MorphologicalWordEntry> = {};
  for (const w of words) {
    const clean = cleanArabicToken(w);
    if (!clean) continue;
    const norm = normalizeForMatching(clean);
    if (!result[norm]) {
      const entry = lookupMorphologyEntry(clean);
      result[norm] = entry.word ? entry : buildRuleBasedMorphEntry(clean);
    }
  }
  return result;
}

export function createMufakkikApp(options?: { warmupWorker?: boolean }) {
  const app = express();
  app.use(express.json({ limit: '10mb' }));

  if (options?.warmupWorker && !REMOTE_PHONEME_URL) {
    void workerBridge.ensureStarted().catch((err) => {
      console.warn('[Mufakkik] Background phoneme worker warmup failed:', err instanceof Error ? err.message : err);
    });
  }

  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      zeroGemini: true,
      zeroAzure: true,
      phonemeMode: REMOTE_PHONEME_URL ? 'remote-http' : 'local-worker',
      phonemeModelId: MODEL_ID,
      phonemeWorkerReady: REMOTE_PHONEME_URL ? true : workerBridge.isReady(),
      phonemeWorkerError: workerBridge.getLastError() || undefined,
    });
  });

  app.post('/api/rasd/analyze-tokens', (req, res) => {
    const schema = z.object({
      referenceText: z.string().min(2).max(3000),
      spokenTokens: z.array(
        z.object({
          text: z.string().min(1),
          confidence: z.number().min(0).max(1).optional(),
          offsetMs: z.number().optional(),
          durationMs: z.number().optional(),
          observedPhonemes: z.array(z.string()).optional(),
          phonemeConfidence: z.number().min(0).max(1).optional(),
          hesitatedBeforeMs: z.number().optional(),
        })
      ),
      providerLabel: z.string().optional(),
      hasPhoneticAcousticLayer: z.boolean().optional(),
    });
    const parsed = schema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'بيانات التحليل غير مكتملة.' });
      return;
    }
    const tokens = parsed.data.spokenTokens as SpokenTokenInput[];
    const hasPhonemeLayer =
      parsed.data.hasPhoneticAcousticLayer ??
      tokens.some((t) => Array.isArray(t.observedPhonemes) && t.observedPhonemes.length > 0);
    const analysis = analyzeReadingWithRasd(parsed.data.referenceText, tokens, {
      asrProvider: parsed.data.providerLabel || 'محاكاة تحليلية في «رَصْد»',
      hasPhoneticAcousticLayer: hasPhonemeLayer,
    });
    res.json({ analysis });
  });

  app.post('/api/rasd/analyze-audio', async (req, res) => {
    const schema = z.object({
      referenceText: z.string().min(2).max(3000),
      audioWavBase64: z.string().min(60),
      homeDialect: z.enum(['gulf', 'levantine', 'egyptian', 'maghrebi', 'general']).optional(),
    });
    const parsed = schema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'ملف الصوت أو النص المرجعي غير صالح.' });
      return;
    }

    const wavBuffer = Buffer.from(parsed.data.audioWavBase64, 'base64');
    const dspMetrics = analyzeWavAcoustics(wavBuffer, { minPauseMs: 1150 });
    if (!dspMetrics.validWav) {
      res.status(400).json({
        code: 'INVALID_WAV_FORMAT',
        error: 'تنسيق الصوت غير مدعوم؛ يتطلب النظام صوت PCM 16-bit WAV مباشر من الميكروفون.',
      });
      return;
    }

    if (dspMetrics.isPracticallySilent || dspMetrics.speechSegments.length === 0) {
      res.status(422).json({
        code: 'NO_SPEECH_DETECTED',
        error: 'التسجيل صامت أو طاقته منخفضة جدًا ولم تُرصد مقاطع كلام حقيقية؛ اقترب من الميكروفون وأعد التسجيل.',
        audioMetrics: dspMetrics,
      });
      return;
    }

    try {
      const workerRes = await workerBridge.inferWavBase64(parsed.data.audioWavBase64);
      if (!workerRes.ok || !Array.isArray(workerRes.phonemes) || workerRes.phonemes.length === 0) {
        res.status(422).json({
          code: 'NO_PHONEMES_EXTRACTED',
          error: workerRes.error || 'لم يتمكّن نموذج الفونيمات من استخراج أصوات عربية واضحة في هذا التسجيل.',
          audioMetrics: dspMetrics,
        });
        return;
      }

      const { spokenTokens, alignedSummaryAr } = alignPhonemeStreamToWords(
        parsed.data.referenceText,
        workerRes.phonemes,
        dspMetrics
      );

      if (spokenTokens.length === 0) {
        res.status(422).json({
          code: 'ALIGNMENT_EMPTY',
          error: 'لم تتطابق مقاطع الصوت المسجّل مع أي كلمة في النص؛ تأكد من قراءة النص المعروض.',
          audioMetrics: dspMetrics,
          rawPhonemes: workerRes.phonemes.map((p) => p.token),
        });
        return;
      }

      const analysis = analyzeReadingWithRasd(parsed.data.referenceText, spokenTokens, {
        asrProvider: `Wav2Vec2 Arabic Phoneme CTC (${MODEL_ID.split('/').pop()}) + PCM DSP`,
        hasPhoneticAcousticLayer: true,
        audioMetrics: dspMetrics,
        homeDialect: parsed.data.homeDialect,
      });

      res.json({
        analysis,
        transcript: spokenTokens.map((t) => t.text).join(' '),
        rawPhonemes: workerRes.phonemes,
        inferenceMs: workerRes.inferenceMs,
        alignedSummaryAr,
        audioMetrics: dspMetrics,
      });
    } catch (err) {
      res.status(503).json({
        error: err instanceof Error ? err.message : 'تعذّر تشغيل محرّك الفونيمات المحلي الآن.',
        audioMetrics: dspMetrics,
      });
    }
  });

  app.post('/api/mishkah/morphology', (req, res) => {
    const schema = z.object({
      words: z.array(z.string().min(1)).min(1).max(120),
    });
    const parsed = schema.safeParse(req.body);
    if (!parsed.success) {
      res.status(400).json({ error: 'قائمة الكلمات غير صالحة.' });
      return;
    }
    const morphologyMap = buildLocalMorphMap(parsed.data.words);
    res.json({ morphologyMap });
  });

  return app;
}

async function start() {
  const app = createMufakkikApp({ warmupWorker: true });
  const envMode = (process.env.NODE_ENV || '').trim().toLowerCase();
  const distDir = path.join(__dirname, 'dist');
  const distIndex = path.join(distDir, 'index.html');
  const isProd =
    envMode === 'production' ||
    (envMode !== 'development' && path.extname(__filename) === '.js' && fs.existsSync(distIndex));

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(distIndex);
    });
  }

  app.listen(PORT, () => {
    console.log(`Mufakkik AI (${isProd ? 'production dist' : 'vite dev'} · Local Wav2Vec2 Phoneme CTC — Zero Gemini/Azure) running at http://localhost:${PORT}`);
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(__filename)) {
  void start();
}
