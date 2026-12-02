export interface AcousticPauseSegment {
  startMs: number;
  endMs: number;
  durationMs: number;
}

export interface AcousticSpeechSegment {
  startMs: number;
  endMs: number;
  durationMs: number;
  peakRms: number;
}

export interface WavAcousticMetrics {
  validWav: boolean;
  sampleRate: number;
  channels: number;
  durationMs: number;
  durationSec: number;
  maxPeakAbs: number;
  meanRms: number;
  activeSpeechRms: number;
  noiseFloorRms: number;
  clippedRatio: number;
  lowVolumeWarning: boolean;
  isPracticallySilent: boolean;
  speechSegments: AcousticSpeechSegment[];
  longPauses: AcousticPauseSegment[];
  maxPauseMs: number;
}

/**
 * Parses a PCM WAV buffer header cleanly, locating the 'fmt ' and 'data' chunks
 * without assuming fixed 44-byte offsets or fixed 16 kHz sample rate.
 */
export function parsePcmWavBuffer(wavBytes: Buffer): {
  valid: boolean;
  sampleRate: number;
  channels: number;
  bitsPerSample: number;
  pcmData: Buffer;
} {
  if (!wavBytes || wavBytes.length < 44) {
    return { valid: false, sampleRate: 16000, channels: 1, bitsPerSample: 16, pcmData: Buffer.alloc(0) };
  }
  if (wavBytes.toString('ascii', 0, 4) !== 'RIFF' || wavBytes.toString('ascii', 8, 12) !== 'WAVE') {
    return { valid: false, sampleRate: 16000, channels: 1, bitsPerSample: 16, pcmData: Buffer.alloc(0) };
  }

  let sampleRate = 16000;
  let channels = 1;
  let bitsPerSample = 16;
  let audioFormat = 1;
  let dataStart = -1;
  let dataSize = 0;

  let offset = 12;
  while (offset + 8 <= wavBytes.length) {
    const chunkId = wavBytes.toString('ascii', offset, offset + 4);
    const chunkSize = wavBytes.readUInt32LE(offset + 4);
    const bodyStart = offset + 8;

    if (chunkId === 'fmt ' && bodyStart + 16 <= wavBytes.length) {
      audioFormat = wavBytes.readUInt16LE(bodyStart);
      channels = wavBytes.readUInt16LE(bodyStart + 2);
      sampleRate = wavBytes.readUInt32LE(bodyStart + 4);
      bitsPerSample = wavBytes.readUInt16LE(bodyStart + 14);
    } else if (chunkId === 'data') {
      dataStart = bodyStart;
      dataSize = Math.min(chunkSize, wavBytes.length - bodyStart);
      break;
    }

    const paddedSize = chunkSize + (chunkSize % 2);
    if (bodyStart + paddedSize <= offset) break;
    offset = bodyStart + paddedSize;
  }

  if (dataStart < 0 || audioFormat !== 1 || bitsPerSample !== 16 || sampleRate <= 0 || channels <= 0) {
    return { valid: false, sampleRate, channels, bitsPerSample, pcmData: Buffer.alloc(0) };
  }

  return {
    valid: true,
    sampleRate,
    channels,
    bitsPerSample,
    pcmData: wavBytes.subarray(dataStart, dataStart + dataSize),
  };
}

/**
 * Runs deterministic energy-envelope DSP over 16-bit PCM audio in 20ms frames.
 * Extracts genuine inter-word pauses (>= minPauseMs), speech segments, and SNR warnings.
 */
export function analyzeWavAcoustics(
  wavBytes: Buffer,
  options?: { minPauseMs?: number }
): WavAcousticMetrics {
  const minPauseMs = options?.minPauseMs ?? 1150;
  const parsed = parsePcmWavBuffer(wavBytes);
  if (!parsed.valid || parsed.pcmData.length < 4) {
    return {
      validWav: false,
      sampleRate: parsed.sampleRate,
      channels: parsed.channels,
      durationMs: 0,
      durationSec: 0,
      maxPeakAbs: 0,
      meanRms: 0,
      activeSpeechRms: 0,
      noiseFloorRms: 0,
      clippedRatio: 0,
      lowVolumeWarning: true,
      isPracticallySilent: true,
      speechSegments: [],
      longPauses: [],
      maxPauseMs: 0,
    };
  }

  const bytesPerSampleFrame = 2 * parsed.channels;
  const totalSampleFrames = Math.floor(parsed.pcmData.length / bytesPerSampleFrame);
  const durationMs = Math.round((totalSampleFrames / parsed.sampleRate) * 1000);
  const durationSec = Number((durationMs / 1000).toFixed(2));

  const frameSizeSamples = Math.max(1, Math.round(parsed.sampleRate * 0.02)); // 20ms window
  const frameCount = Math.floor(totalSampleFrames / frameSizeSamples);

  const frameRms: number[] = [];
  let maxPeakAbs = 0;
  let globalSumSq = 0;
  let clippedSamples = 0;

  for (let f = 0; f < frameCount; f++) {
    let winSumSq = 0;
    const baseSample = f * frameSizeSamples;
    for (let s = 0; s < frameSizeSamples; s++) {
      let monoSum = 0;
      const sampleByteOffset = (baseSample + s) * bytesPerSampleFrame;
      for (let ch = 0; ch < parsed.channels; ch++) {
        monoSum += parsed.pcmData.readInt16LE(sampleByteOffset + ch * 2);
      }
      const val = monoSum / parsed.channels;
      const absVal = Math.abs(val);
      if (absVal > maxPeakAbs) maxPeakAbs = absVal;
      if (absVal >= 32500) clippedSamples++;
      winSumSq += val * val;
      globalSumSq += val * val;
    }
    frameRms.push(Math.sqrt(winSumSq / frameSizeSamples));
  }

  const countedSamples = frameCount * frameSizeSamples;
  const meanRms = countedSamples > 0 ? Math.sqrt(globalSumSq / countedSamples) : 0;
  const clippedRatio = countedSamples > 0 ? clippedSamples / countedSamples : 0;

  if (frameRms.length === 0) {
    return {
      validWav: true,
      sampleRate: parsed.sampleRate,
      channels: parsed.channels,
      durationMs,
      durationSec,
      maxPeakAbs,
      meanRms,
      activeSpeechRms: 0,
      noiseFloorRms: 0,
      clippedRatio,
      lowVolumeWarning: true,
      isPracticallySilent: true,
      speechSegments: [],
      longPauses: [],
      maxPauseMs: 0,
    };
  }

  // Adaptive noise floor from bottom 25th percentile frame RMS
  const sortedRms = [...frameRms].sort((a, b) => a - b);
  const p25 = sortedRms[Math.floor(sortedRms.length * 0.25)] ?? 0;
  const p95 = sortedRms[Math.floor(sortedRms.length * 0.95)] ?? 0;
  const noiseFloorRms = p25;
  const activeThreshold = Math.max(160, p25 * 2.4, p95 * 0.14);

  const isPracticallySilent = maxPeakAbs < 180 || (p95 < 120 && meanRms < 60);
  const lowVolumeWarning = !isPracticallySilent && (p95 < 550 || maxPeakAbs < 1400);

  // Smooth speech vs silence state across short dips (< 180ms = 9 frames) so normal plosive closures aren't counted as pauses
  const rawActive = frameRms.map((r) => r >= activeThreshold);
  const bridged = [...rawActive];
  const maxDipFrames = 9; // 180ms
  let gapStart = -1;
  for (let i = 0; i < bridged.length; i++) {
    if (!bridged[i]) {
      if (gapStart === -1) gapStart = i;
    } else {
      if (gapStart > 0 && i - gapStart <= maxDipFrames) {
        for (let k = gapStart; k < i; k++) bridged[k] = true;
      }
      gapStart = -1;
    }
  }

  // Require >= 4 frames (80ms) to call a burst real speech (ignores single mouse clicks)
  const speechSegments: AcousticSpeechSegment[] = [];
  let segStart = -1;
  let segPeakRms = 0;
  let activeRmsSum = 0;
  let activeFrameCount = 0;

  for (let i = 0; i <= bridged.length; i++) {
    const active = i < bridged.length && bridged[i];
    if (active) {
      if (segStart === -1) {
        segStart = i;
        segPeakRms = frameRms[i];
      } else if (frameRms[i] > segPeakRms) {
        segPeakRms = frameRms[i];
      }
    } else if (segStart !== -1) {
      const lenFrames = i - segStart;
      if (lenFrames >= 4) {
        speechSegments.push({
          startMs: segStart * 20,
          endMs: i * 20,
          durationMs: lenFrames * 20,
          peakRms: Math.round(segPeakRms),
        });
        for (let k = segStart; k < i; k++) {
          activeRmsSum += frameRms[k];
          activeFrameCount++;
        }
      }
      segStart = -1;
      segPeakRms = 0;
    }
  }

  const activeSpeechRms = activeFrameCount > 0 ? activeRmsSum / activeFrameCount : 0;

  // Extract genuine pauses strictly BETWEEN real speech segments
  const longPauses: AcousticPauseSegment[] = [];
  for (let s = 1; s < speechSegments.length; s++) {
    const pauseStart = speechSegments[s - 1].endMs;
    const pauseEnd = speechSegments[s].startMs;
    const pauseDur = pauseEnd - pauseStart;
    if (pauseDur >= minPauseMs) {
      longPauses.push({
        startMs: pauseStart,
        endMs: pauseEnd,
        durationMs: pauseDur,
      });
    }
  }

  const maxPauseMs = longPauses.reduce((acc, p) => Math.max(acc, p.durationMs), 0);

  return {
    validWav: true,
    sampleRate: parsed.sampleRate,
    channels: parsed.channels,
    durationMs,
    durationSec,
    maxPeakAbs: Math.round(maxPeakAbs),
    meanRms: Math.round(meanRms),
    activeSpeechRms: Math.round(activeSpeechRms),
    noiseFloorRms: Math.round(noiseFloorRms),
    clippedRatio: Number(clippedRatio.toFixed(4)),
    lowVolumeWarning,
    isPracticallySilent,
    speechSegments,
    longPauses,
    maxPauseMs,
  };
}
