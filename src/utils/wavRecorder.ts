/**
 * Lightweight 16kHz Mono PCM WAV recorder and browser WebSpeech helper
 * (zero cloud TTS/STT dependencies).
 */

export interface WavRecordingController {
  stop: () => Promise<{ wavBase64: string; wavObjectUrl: string; durationSeconds: number }>;
  cancel: () => void;
}

function encodeMonoWav(samples: Float32Array, sampleRate: number): ArrayBuffer {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buffer;
}

function downsampleTo16k(input: Float32Array, inputRate: number): Float32Array {
  const targetRate = 16000;
  if (inputRate === targetRate) return input;
  const ratio = inputRate / targetRate;
  const outLength = Math.max(1, Math.round(input.length / ratio));
  const output = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(input.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    let count = 0;
    for (let j = start; j < end; j++) {
      sum += input[j];
      count++;
    }
    output[i] = count > 0 ? sum / count : input[Math.min(start, input.length - 1)] || 0;
  }
  return output;
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

export async function startMicWavRecording(): Promise<WavRecordingController> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('المتصفح الحالي لا يدعم الوصول إلى الميكروفون.');
  }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  if (ctx.state === 'suspended') {
    await ctx.resume();
  }
  const source = ctx.createMediaStreamSource(stream);
  const processor = ctx.createScriptProcessor(4096, 1, 1);
  const muteGain = ctx.createGain();
  muteGain.gain.value = 0;
  const chunks: Float32Array[] = [];
  const startedAt = performance.now();

  processor.onaudioprocess = (event) => {
    const channel = event.inputBuffer.getChannelData(0);
    chunks.push(new Float32Array(channel));
  };

  source.connect(processor);
  processor.connect(muteGain);
  muteGain.connect(ctx.destination);

  const cleanup = () => {
    try {
      processor.disconnect();
      muteGain.disconnect();
      source.disconnect();
      stream.getTracks().forEach((track) => track.stop());
      void ctx.close();
    } catch {
      // Ignore cleanup errors
    }
  };

  return {
    cancel: cleanup,
    stop: async () => {
      const sampleRate = ctx.sampleRate || 44100;
      const durationSeconds = Math.max(0.5, (performance.now() - startedAt) / 1000);
      cleanup();

      const totalLength = chunks.reduce((sum, c) => sum + c.length, 0);
      const merged = new Float32Array(totalLength);
      let offset = 0;
      for (const chunk of chunks) {
        merged.set(chunk, offset);
        offset += chunk.length;
      }

      const pcm16k = downsampleTo16k(merged, sampleRate);
      const wavBuffer = encodeMonoWav(pcm16k, 16000);
      const wavBlob = new Blob([wavBuffer], { type: 'audio/wav' });
      const wavObjectUrl = URL.createObjectURL(wavBlob);
      return {
        wavBase64: arrayBufferToBase64(wavBuffer),
        wavObjectUrl,
        durationSeconds,
      };
    },
  };
}

export async function speakArabicClear(text: string, rate: 'slow' | 'normal' = 'normal'): Promise<void> {
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = 'ar-SA';
    utter.rate = rate === 'slow' ? 0.68 : 0.94;
    window.speechSynthesis.speak(utter);
  }
}
