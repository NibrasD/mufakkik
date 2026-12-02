import {
  cleanArabicToken,
  compareArabicWords,
  normalizeForMatching,
  type LetterSubstitutionDetail,
  type LetterTranspositionDetail,
  type VowelDiffDetail,
} from './arabicLinguistics';
import { arabicWordToPhonemes, comparePhonemeSequences } from './arabicG2P';
import type { WavAcousticMetrics } from './wavAcousticAnalyzer';

export type MiscueKind =
  | 'match'
  | 'phonetic_substitution'
  | 'omission'
  | 'transposition'
  | 'repetition'
  | 'hesitation'
  | 'uncertain_asr';

export interface SpokenTokenInput {
  text: string;
  confidence?: number;
  offsetMs?: number;
  durationMs?: number;
  observedPhonemes?: string[];
  phonemeConfidence?: number;
  hesitatedBeforeMs?: number;
}

export interface AlignedWordResult {
  refIndex: number;
  expectedWord: string;
  observedWord: string | null;
  kind: MiscueKind;
  asrConfidence: number;
  hesitationPauseMs: number;
  isHesitation: boolean;
  similarity: number;
  letterDiffs: LetterSubstitutionDetail[];
  transpositions: LetterTranspositionDetail[];
  deletedChars: string[];
  insertedChars: string[];
  vowelDiffs: VowelDiffDetail[];
  vowelLengthMismatch: boolean;
  diacriticMismatch: boolean;
  internalDiacriticMismatch: boolean;
  finalCaseMismatch: boolean;
  repetitionCount: number;
  expectedPhonemes?: string[];
  observedPhonemes?: string[];
  phonemeAccuracy?: number;
  acousticLayerVerified: boolean;
  reasoningAr: string;
}

export interface RasdAnalysisResult {
  referenceWords: string[];
  words: AlignedWordResult[];
  insertions: Array<{ text: string; confidence: number; afterRefIndex: number }>;
  confirmedCorrectCount: number;
  phoneticSubstitutionsCount: number;
  substitutionsCount: number;
  omissionsCount: number;
  transpositionsCount: number;
  repetitionsCount: number;
  hesitationsCount: number;
  uncertainCount: number;
  diacriticOnlyErrorsCount: number;
  verifiedAccuracyRatio: number;
  asrReliabilityScore: number;
  asrProvider: string;
  hasPhoneticAcousticLayer: boolean;
  acousticModelDisclosureAr: string;
  audioMetrics?: {
    durationSec: number;
    maxPauseMs: number;
    pausesCount: number;
    lowVolumeWarning: boolean;
    speechSegmentsCount: number;
  };
}

export const LOW_CONFIDENCE_THRESHOLD = 0.72;
export const HESITATION_THRESHOLD_MS = 1200;

function isDialectAllophoneOnly(
  letterDiffs: LetterSubstitutionDetail[],
  homeDialect?: string
): boolean {
  if (letterDiffs.length === 0) return false;
  if (homeDialect !== 'egyptian' && homeDialect !== 'levantine') return false;
  return letterDiffs.every((d) => {
    const exp = d.expectedChar;
    const obs = d.observedChar;
    if (homeDialect === 'egyptian' && exp === 'ج' && (obs === 'ز' || obs === 'غ' || obs === 'ق')) return true;
    if ((exp === 'ث' && obs === 'س') || (exp === 'ذ' && obs === 'ز') || (exp === 'ظ' && obs === 'ز')) return true;
    return false;
  });
}

/**
 * Computes alignment edit penalty supporting exact/partial base matches AND
 * Damerau adjacent transpositions so transposed words align properly instead of split insertions.
 */
function alignmentSubstitutionCost(expectedWord: string, observedWord: string): number {
  const cmp = compareArabicWords(expectedWord, observedWord);
  if (cmp.exactBaseMatch) return 0;
  // Slightly favor single transposition/omission alignment over skip+insert
  return 1.0 - cmp.similarity * 0.72;
}

/**
 * Aligns spoken tokens & acoustic phoneme predictions against canonical textbook reference words.
 * Enforces strict separation between:
 *  - Phonetic substitutions vs letter/prefix omissions vs transpositions vs repetitions vs pauses
 *  - Acoustic phoneme/GOP verification vs plain-text ASR uncertainty (never attributing ASR error to child)
 */
export function analyzeReadingWithRasd(
  referenceText: string,
  spokenTokens: SpokenTokenInput[],
  options?:
    | string
    | {
        asrProvider?: string;
        hasPhoneticAcousticLayer?: boolean;
        acousticModelDisclosureAr?: string;
        audioMetrics?: WavAcousticMetrics | null;
        homeDialect?: string;
      }
): RasdAnalysisResult {
  const opts = typeof options === 'string' ? { asrProvider: options } : options ?? {};
  const asrProvider = opts.asrProvider ?? 'rasd-phonemic-aligner';
  const hasPhoneticAcousticLayer =
    opts.hasPhoneticAcousticLayer ??
    spokenTokens.some((t) => Array.isArray(t.observedPhonemes) && t.observedPhonemes.length > 0);
  const acousticModelDisclosureAr =
    opts.acousticModelDisclosureAr ??
    (hasPhoneticAcousticLayer
      ? 'طبقة التحليل الفونيمي المستقلة مفعّلة (Wav2Vec2 CTC Phoneme + PCM DSP): تُستخرج مخارج الأصوات والحركات والشدّة مباشرة من الاحتمالات الصوتية دون نموذج لغة تصحيحي، ومع ذلك قد تتأثر الحركات القصيرة بالضوضاء وتُقاس موثوقيتها بعتبة الثقة الصوتية.'
      : 'ملاحظة شفافية علمية: مدخل التحليل الحالي لا يتضمن مصفوفة فونيمات صوتية خام (Text/Token Alignment Only)، ولذلك يقتصر التحقق على تسلسل الحروف والتوقفات ولا يُدّعى قياس مخارج الأصوات أو الحركات القصيرة صوتيًا.');

  const referenceWords = referenceText
    .trim()
    .split(/\s+/)
    .map((w) => w.trim())
    .filter(Boolean);

  const cleanedSpoken = spokenTokens
    .map((tok) => ({
      text: cleanArabicToken(tok.text),
      norm: normalizeForMatching(tok.text),
      confidence:
        typeof tok.confidence === 'number' && Number.isFinite(tok.confidence)
          ? Math.max(0, Math.min(1, tok.confidence))
          : 0.85,
      offsetMs: tok.offsetMs,
      durationMs: tok.durationMs,
      observedPhonemes: tok.observedPhonemes,
      phonemeConfidence: tok.phonemeConfidence,
      hesitatedBeforeMs: tok.hesitatedBeforeMs,
    }))
    .filter((tok) => tok.norm.length > 0);

  // Detect adjacent spoken repetitions before DP alignment so repeated attempts don't falsely look like insertions
  const collapsedSpoken: Array<(typeof cleanedSpoken)[number] & { repetitionCount: number }> = [];
  for (let i = 0; i < cleanedSpoken.length; i++) {
    const cur = cleanedSpoken[i];
    const prev = collapsedSpoken[collapsedSpoken.length - 1];
    if (prev && prev.norm === cur.norm) {
      prev.repetitionCount += 1;
      prev.confidence = Math.max(prev.confidence, cur.confidence);
      if (typeof prev.offsetMs === 'number' && typeof cur.offsetMs === 'number' && typeof cur.durationMs === 'number') {
        prev.durationMs = Math.max(prev.durationMs || 0, cur.offsetMs + cur.durationMs - prev.offsetMs);
      }
      continue;
    }
    collapsedSpoken.push({ ...cur, repetitionCount: 0 });
  }

  const m = referenceWords.length;
  const n = collapsedSpoken.length;
  const dp: number[][] = Array.from({ length: m + 1 }, () => Array(n + 1).fill(0));
  for (let i = 0; i <= m; i++) dp[i][0] = i * 1.1;
  for (let j = 0; j <= n; j++) dp[0][j] = j * 1.1;

  for (let i = 1; i <= m; i++) {
    const refWord = referenceWords[i - 1];
    for (let j = 1; j <= n; j++) {
      const obsWord = collapsedSpoken[j - 1].text;
      const subCost = alignmentSubstitutionCost(refWord, obsWord);
      dp[i][j] = Math.min(dp[i - 1][j] + 1.1, dp[i][j - 1] + 1.1, dp[i - 1][j - 1] + subCost);
    }
  }

  type Pair =
    | { type: 'aligned'; refIdx: number; obsIdx: number }
    | { type: 'omission'; refIdx: number }
    | { type: 'insertion'; obsIdx: number; afterRefIdx: number };

  const ops: Pair[] = [];
  let i = m;
  let j = n;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0) {
      const subCost = alignmentSubstitutionCost(referenceWords[i - 1], collapsedSpoken[j - 1].text);
      if (Math.abs(dp[i][j] - (dp[i - 1][j - 1] + subCost)) < 1e-6) {
        ops.unshift({ type: 'aligned', refIdx: i - 1, obsIdx: j - 1 });
        i--;
        j--;
        continue;
      }
    }
    if (i > 0 && Math.abs(dp[i][j] - (dp[i - 1][j] + 1.1)) < 1e-6) {
      ops.unshift({ type: 'omission', refIdx: i - 1 });
      i--;
    } else if (j > 0) {
      ops.unshift({ type: 'insertion', obsIdx: j - 1, afterRefIdx: i - 1 });
      j--;
    }
  }

  const dspPauses = opts.audioMetrics?.longPauses ?? [];
  const words: AlignedWordResult[] = [];
  const insertions: RasdAnalysisResult['insertions'] = [];

  for (const op of ops) {
    if (op.type === 'insertion') {
      const tok = collapsedSpoken[op.obsIdx];
      insertions.push({
        text: tok.text,
        confidence: tok.confidence,
        afterRefIndex: op.afterRefIdx,
      });
      continue;
    }

    if (op.type === 'omission') {
      const refWord = referenceWords[op.refIdx];
      const spec = arabicWordToPhonemes(refWord, op.refIdx === 0);
      words.push({
        refIndex: op.refIdx,
        expectedWord: refWord,
        observedWord: null,
        kind: 'omission',
        asrConfidence: 1,
        hesitationPauseMs: 0,
        isHesitation: false,
        similarity: 0,
        letterDiffs: [],
        transpositions: [],
        deletedChars: [],
        insertedChars: [],
        vowelDiffs: [],
        vowelLengthMismatch: false,
        diacriticMismatch: false,
        internalDiacriticMismatch: false,
        finalCaseMismatch: false,
        repetitionCount: 0,
        expectedPhonemes: spec.phonemes,
        observedPhonemes: [],
        phonemeAccuracy: 0,
        acousticLayerVerified: hasPhoneticAcousticLayer,
        reasoningAr: 'حذف أو إسقاط كلمة كاملة: لم تُلتقط هذه الكلمة في القراءة المسجّلة.',
      });
      continue;
    }

    const expectedWord = referenceWords[op.refIdx];
    const obs = collapsedSpoken[op.obsIdx];
    const prevObs = op.obsIdx > 0 ? collapsedSpoken[op.obsIdx - 1] : undefined;

    const hasPreAssignedPauses = collapsedSpoken.some((t) => typeof t.hesitatedBeforeMs === 'number');
    let hesitationPauseMs = typeof obs.hesitatedBeforeMs === 'number' ? Math.max(0, obs.hesitatedBeforeMs) : 0;
    if (
      !hasPreAssignedPauses &&
      hesitationPauseMs === 0 &&
      typeof obs.offsetMs === 'number' &&
      typeof prevObs?.offsetMs === 'number' &&
      typeof prevObs.durationMs === 'number'
    ) {
      hesitationPauseMs = Math.max(0, obs.offsetMs - (prevObs.offsetMs + prevObs.durationMs));
    }
    if (!hasPreAssignedPauses && typeof obs.offsetMs === 'number' && dspPauses.length > 0) {
      const matchedPause = dspPauses.find((p) => Math.abs(p.endMs - obs.offsetMs!) <= 320);
      if (matchedPause && matchedPause.durationMs > hesitationPauseMs) {
        hesitationPauseMs = matchedPause.durationMs;
      }
    }

    const isHesitation = hesitationPauseMs >= HESITATION_THRESHOLD_MS;
    const cmp = compareArabicWords(expectedWord, obs.text);

    // Optional phoneme-level feature evaluation when real acoustic phonemes exist
    const expectedSpec = arabicWordToPhonemes(expectedWord, op.refIdx === 0);
    let phonemeAccuracy: number | undefined;
    if (obs.observedPhonemes && obs.observedPhonemes.length > 0) {
      const fullCmp = comparePhonemeSequences(expectedSpec.phonemes, obs.observedPhonemes);
      const pausalCmp = comparePhonemeSequences(expectedSpec.pausalPhonemes, obs.observedPhonemes);
      phonemeAccuracy = Number(Math.max(fullCmp.phonemeAccuracy, pausalCmp.phonemeAccuracy).toFixed(2));
    }

    const effectiveConfidence =
      typeof obs.phonemeConfidence === 'number'
        ? Number((obs.confidence * 0.4 + obs.phonemeConfidence * 0.6).toFixed(2))
        : obs.confidence;

    // 1. Low-confidence ASR gating: NEVER blame reader when acoustic/ASR signal is uncertain!
    if (effectiveConfidence < LOW_CONFIDENCE_THRESHOLD && !cmp.exactBaseMatch) {
      words.push({
        refIndex: op.refIdx,
        expectedWord,
        observedWord: obs.text,
        kind: 'uncertain_asr',
        asrConfidence: effectiveConfidence,
        hesitationPauseMs,
        isHesitation,
        similarity: cmp.similarity,
        letterDiffs: cmp.letterDiffs,
        transpositions: cmp.transpositions,
        deletedChars: cmp.deletedChars,
        insertedChars: cmp.insertedChars,
        vowelDiffs: cmp.vowelDiffs,
        vowelLengthMismatch: cmp.vowelLengthMismatch,
        diacriticMismatch: cmp.diacriticMismatch,
        internalDiacriticMismatch: cmp.internalDiacriticMismatch,
        finalCaseMismatch: cmp.finalCaseMismatch,
        repetitionCount: obs.repetitionCount,
        expectedPhonemes: expectedSpec.phonemes,
        observedPhonemes: obs.observedPhonemes,
        phonemeAccuracy,
        acousticLayerVerified: hasPhoneticAcousticLayer,
        reasoningAr: `اختلاف غير محسوم في التعرف الآلي (ثقة الصوتيات ${Math.round(effectiveConfidence * 100)}٪)؛ قد يرجع للضوضاء أو قصور النموذج لا لخطأ من الطفل.`,
      });
      continue;
    }

    // Check whether base letters matched cleanly AND either internal diacritics matched OR no acoustic phoneme layer contradicted them.
    // Final-letter I'rab case-ending shifts alone (e.g. الصَّبَاحِ vs الصَّبَاحَ) are NOT treated as dyslexia errors.
    const significantDiacriticError =
      hasPhoneticAcousticLayer &&
      (cmp.internalDiacriticMismatch || cmp.vowelDiffs.some((d) => !d.isFinalLetter && d.shaddaMismatch));

    const dialectAllophoneMatch =
      !cmp.exactBaseMatch &&
      cmp.transpositions.length === 0 &&
      cmp.deletedChars.length === 0 &&
      cmp.insertedChars.length === 0 &&
      isDialectAllophoneOnly(cmp.letterDiffs, opts.homeDialect);

    if ((cmp.exactBaseMatch || dialectAllophoneMatch) && !significantDiacriticError && !cmp.vowelLengthMismatch) {
      if (obs.repetitionCount > 0) {
        words.push({
          refIndex: op.refIdx,
          expectedWord,
          observedWord: obs.text,
          kind: 'repetition',
          asrConfidence: effectiveConfidence,
          hesitationPauseMs,
          isHesitation,
          similarity: cmp.similarity,
          letterDiffs: [],
          transpositions: [],
          deletedChars: [],
          insertedChars: [],
          vowelDiffs: [],
          vowelLengthMismatch: false,
          diacriticMismatch: false,
          internalDiacriticMismatch: false,
          finalCaseMismatch: false,
          repetitionCount: obs.repetitionCount,
          expectedPhonemes: expectedSpec.phonemes,
          observedPhonemes: obs.observedPhonemes,
          phonemeAccuracy,
          acousticLayerVerified: hasPhoneticAcousticLayer,
          reasoningAr: `تكرار لفظي (${obs.repetitionCount + 1} محاولات) قبل تثبيت النطق الصحيح.`,
        });
      } else if (isHesitation) {
        words.push({
          refIndex: op.refIdx,
          expectedWord,
          observedWord: obs.text,
          kind: 'hesitation',
          asrConfidence: effectiveConfidence,
          hesitationPauseMs,
          isHesitation: true,
          similarity: cmp.similarity,
          letterDiffs: [],
          transpositions: [],
          deletedChars: [],
          insertedChars: [],
          vowelDiffs: [],
          vowelLengthMismatch: false,
          diacriticMismatch: false,
          internalDiacriticMismatch: false,
          finalCaseMismatch: false,
          repetitionCount: 0,
          expectedPhonemes: expectedSpec.phonemes,
          observedPhonemes: obs.observedPhonemes,
          phonemeAccuracy,
          acousticLayerVerified: hasPhoneticAcousticLayer,
          reasoningAr: `توقف وتردد صامت لمدة ${(hesitationPauseMs / 1000).toFixed(2)} ثانية قبل نطق الكلمة بنجاح.`,
        });
      } else {
        words.push({
          refIndex: op.refIdx,
          expectedWord,
          observedWord: obs.text,
          kind: 'match',
          asrConfidence: effectiveConfidence,
          hesitationPauseMs,
          isHesitation: false,
          similarity: cmp.similarity,
          letterDiffs: [],
          transpositions: [],
          deletedChars: [],
          insertedChars: [],
          vowelDiffs: [],
          vowelLengthMismatch: false,
          diacriticMismatch: false,
          internalDiacriticMismatch: false,
          finalCaseMismatch: false,
          repetitionCount: 0,
          expectedPhonemes: expectedSpec.phonemes,
          observedPhonemes: obs.observedPhonemes,
          phonemeAccuracy,
          acousticLayerVerified: hasPhoneticAcousticLayer,
          reasoningAr: dialectAllophoneMatch
            ? 'تنوع نطقي لهجي مألوف (لا يُحتسب خطأً قرائيًا وفق اللهجة المنزلية).'
            : cmp.validPausalStop
              ? 'قراءة مطابقة مع وقف سليم بالسكون على آخر الكلمة.'
              : 'مطابقة صوتية وحرفية واضحة.',
        });
      }
      continue;
    }

    // Separate Transposition vs Letter/Prefix Omission vs Phonetic Substitution cleanly!
    const hasTransposition = cmp.transpositions.length > 0 && cmp.letterDiffs.length === 0;
    const hasLetterDeletionOnly =
      cmp.deletedChars.length > 0 &&
      cmp.letterDiffs.length === 0 &&
      cmp.transpositions.length === 0 &&
      cmp.insertedChars.length === 0;

    let kind: MiscueKind = 'phonetic_substitution';
    const reasons: string[] = [];

    if (hasTransposition) {
      kind = 'transposition';
      for (const tr of cmp.transpositions) {
        reasons.push(`تبديل ترتيب الحروف/الأصوات («${tr.expectedPair}» ← «${tr.observedPair}»)`);
      }
    } else if (hasLetterDeletionOnly) {
      kind = 'omission';
      if (cmp.deletedChars[0] === 'و' && normalizeForMatching(expectedWord).startsWith('و')) {
        reasons.push('حذف واو العطف «و» في بداية الكلمة (إسقاط حرف لا استبدال صوتي)');
      } else {
        reasons.push(`حذف أو إسقاط محتمل لحرف/مقطع (${cmp.deletedChars.join('، ')})`);
      }
    } else {
      kind = 'phonetic_substitution';
      if (cmp.transpositions.length > 0) {
        for (const tr of cmp.transpositions) {
          reasons.push(`تبديل ترتيب («${tr.expectedPair}» ← «${tr.observedPair}»)`);
        }
      }
      for (const diff of cmp.letterDiffs) {
        if (diff.phonologicalPairLabel) {
          reasons.push(`استبدال صوتي محتمل في ${diff.phonologicalPairLabel}`);
        } else if (diff.visualDotGroupLabel) {
          reasons.push(
            `استبدال حرفي («${diff.expectedChar}» ← «${diff.observedChar}» ضمن ${diff.visualDotGroupLabel})؛ الصوت وحده لا يثبت منشأً بصريًا`
          );
        } else {
          reasons.push(`استبدال محتمل للحرف «${diff.expectedChar}» بـ«${diff.observedChar}»`);
        }
      }
      if (cmp.deletedChars.length > 0) {
        reasons.push(`إسقاط جزئي لـ (${cmp.deletedChars.join('، ')})`);
      }
      if (cmp.vowelLengthMismatch) {
        reasons.push('اختلاف في مدّ الحركة الطويلة أو قصرها');
      }
      for (const vd of cmp.vowelDiffs) {
        reasons.push(
          vd.shaddaMismatch
            ? `اختلاف في الشدّة/التضعيف على حرف «${vd.baseChar}»`
            : `تبدّل الحركة على «${vd.baseChar}»: سُمع ${vd.observedMarkLabel} بدل ${vd.expectedMarkLabel}`
        );
      }
    }

    if (isHesitation) {
      reasons.push(`مع توقف وتردد زمني (${(hesitationPauseMs / 1000).toFixed(2)}ث)`);
    }

    words.push({
      refIndex: op.refIdx,
      expectedWord,
      observedWord: obs.text,
      kind,
      asrConfidence: effectiveConfidence,
      hesitationPauseMs,
      isHesitation,
      similarity: cmp.similarity,
      letterDiffs: cmp.letterDiffs,
      transpositions: cmp.transpositions,
      deletedChars: cmp.deletedChars,
      insertedChars: cmp.insertedChars,
      vowelDiffs: cmp.vowelDiffs,
      vowelLengthMismatch: cmp.vowelLengthMismatch,
      diacriticMismatch: cmp.diacriticMismatch,
      internalDiacriticMismatch: cmp.internalDiacriticMismatch,
      finalCaseMismatch: cmp.finalCaseMismatch,
      repetitionCount: obs.repetitionCount,
      expectedPhonemes: expectedSpec.phonemes,
      observedPhonemes: obs.observedPhonemes,
      phonemeAccuracy,
      acousticLayerVerified: hasPhoneticAcousticLayer,
      reasoningAr: reasons.join(' · ') || 'اختلاف في البنية الصوتية أو الحركية عن الكلمة المستهدفة.',
    });
  }

  const confirmedCorrectCount = words.filter((w) => w.kind === 'match' || w.kind === 'hesitation').length;
  const phoneticSubstitutionsCount = words.filter((w) => w.kind === 'phonetic_substitution').length;
  const omissionsCount = words.filter((w) => w.kind === 'omission').length;
  const transpositionsCount = words.filter((w) => w.kind === 'transposition').length;
  const repetitionsCount = words.filter((w) => w.kind === 'repetition').length + insertions.length;
  const hesitationsCount = words.filter((w) => w.isHesitation || w.kind === 'hesitation').length;
  const uncertainCount = words.filter((w) => w.kind === 'uncertain_asr').length;
  const diacriticOnlyErrorsCount = words.filter(
    (w) =>
      w.kind === 'phonetic_substitution' &&
      w.letterDiffs.length === 0 &&
      w.transpositions.length === 0 &&
      w.deletedChars.length === 0 &&
      (w.vowelDiffs.length > 0 || w.vowelLengthMismatch)
  ).length;

  const decidedWordsCount = Math.max(1, words.length - uncertainCount);
  const verifiedAccuracyRatio = Number((confirmedCorrectCount / decidedWordsCount).toFixed(2));
  const confidences = words.map((w) => w.asrConfidence);
  const asrReliabilityScore = confidences.length
    ? Number((confidences.reduce((sum, c) => sum + c, 0) / confidences.length).toFixed(2))
    : 0;

  return {
    referenceWords,
    words,
    insertions,
    confirmedCorrectCount,
    phoneticSubstitutionsCount,
    substitutionsCount: phoneticSubstitutionsCount,
    omissionsCount,
    transpositionsCount,
    repetitionsCount,
    hesitationsCount,
    uncertainCount,
    diacriticOnlyErrorsCount,
    verifiedAccuracyRatio,
    asrReliabilityScore,
    asrProvider,
    hasPhoneticAcousticLayer,
    acousticModelDisclosureAr,
    audioMetrics: opts.audioMetrics
      ? {
          durationSec: opts.audioMetrics.durationSec,
          maxPauseMs: opts.audioMetrics.maxPauseMs,
          pausesCount: opts.audioMetrics.longPauses.length,
          lowVolumeWarning: opts.audioMetrics.lowVolumeWarning,
          speechSegmentsCount: opts.audioMetrics.speechSegments.length,
        }
      : undefined,
  };
}
