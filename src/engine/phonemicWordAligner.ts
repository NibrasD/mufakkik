/**
 * Segmental Dynamic Programming Phoneme-to-Word Aligner.
 * Maps unconstrained pure-acoustic Wav2Vec2 phoneme emissions (with frame timestamps
 * and softmax posteriors) onto target Arabic passage words, preserving exact errors
 * (consonant swaps, short-vowel Harakat mismatches, letter omissions, transpositions)
 * without LLM language-model auto-correction.
 */

import {
  SHADDA,
  SHORT_VOWELS,
  SUKUN,
  cleanArabicToken,
  normalizeBaseChar,
  parseArabicLetterUnits,
} from './arabicLinguistics';
import {
  PHONEME_CONSONANT_MAP,
  VOWEL_PHONEMES,
  comparePhonemeSequences,
  normalizePhonemeFeature,
  phonemeTokenCost,
  phonemesToApproxArabic,
} from './arabicG2P';
import type { SpokenTokenInput } from './rasdAligner';
import type { WavAcousticMetrics } from './wavAcousticAnalyzer';

export interface TimedPhonemeEmission {
  token: string;
  startMs: number;
  endMs: number;
  confidence: number;
  altToken?: string | null;
  altConfidence?: number;
}

interface ExpectedPhonemeSlot {
  wordIdx: number;
  unitIdx: number;
  token: string;
  isVowel: boolean;
  isTanweenN?: boolean;
  optionalDeletion: boolean;
}

const EMPHATIC_BASE_CHARS = new Set(['ص', 'ض', 'ط', 'ظ', 'خ', 'غ', 'ق']);
const SUN_LETTERS = new Set(['ت', 'ث', 'د', 'ذ', 'ر', 'ز', 'س', 'ش', 'ص', 'ض', 'ط', 'ظ', 'ل', 'ن']);

const PHONEME_TO_SINGLE_AR: Record<string, string> = {
  '<': 'أ',
  b: 'ب',
  t: 'ت',
  '^': 'ث',
  th: 'ث',
  j: 'ج',
  H: 'ح',
  x: 'خ',
  d: 'د',
  '*': 'ذ',
  r: 'ر',
  z: 'ز',
  s: 'س',
  '$': 'ش',
  sh: 'ش',
  S: 'ص',
  D: 'ض',
  T: 'ط',
  Z: 'ظ',
  E: 'ع',
  g: 'غ',
  f: 'ف',
  q: 'ق',
  k: 'ك',
  l: 'ل',
  m: 'م',
  n: 'ن',
  h: 'ه',
  w: 'و',
  y: 'ي',
};

function vowelMarkFromPhoneme(tok: string): string | null {
  const f = normalizePhonemeFeature(tok);
  if (!f.isVowel) return null;
  if (f.vowelQuality === 'a') return '\u064E';
  if (f.vowelQuality === 'u') return '\u064F';
  if (f.vowelQuality === 'i') return '\u0650';
  return null;
}

function buildExpectedWordSlots(rawWord: string, wordIdx: number): ExpectedPhonemeSlot[] {
  const clean = cleanArabicToken(rawWord);
  const units = parseArabicLetterUnits(clean);
  const slots: ExpectedPhonemeSlot[] = [];

  for (let i = 0; i < units.length; i++) {
    const u = units[i];
    const prev = i > 0 ? units[i - 1] : undefined;
    const next = i < units.length - 1 ? units[i + 1] : undefined;
    const base = u.baseChar;
    const emphatic = EMPHATIC_BASE_CHARS.has(base);
    const hasShadda = u.marks.includes(SHADDA);
    const vowelMark = [...u.marks].find((m) => SHORT_VOWELS.has(m) || m === SUKUN);
    const isFinal = i === units.length - 1;
    const isTanweenAlifNext =
      i === units.length - 2 && vowelMark === '\u064B' && units[units.length - 1].baseChar === 'ا';
    const isFinalPronounced = isFinal || isTanweenAlifNext;

    // Definite article الـ at start: optional 'a', solar vs lunar 'l'
    if (i === 0 && normalizeBaseChar(base) === 'ا' && next?.baseChar === 'ل' && ![...next.marks].some((m) => SHORT_VOWELS.has(m))) {
      slots.push({ wordIdx, unitIdx: i, token: 'a', isVowel: true, optionalDeletion: true });
      const afterLam = units[i + 2];
      if (!afterLam || !SUN_LETTERS.has(afterLam.baseChar)) {
        slots.push({ wordIdx, unitIdx: i + 1, token: 'l', isVowel: false, optionalDeletion: wordIdx > 0 });
      }
      i++;
      continue;
    }

    if (base === 'آ') {
      slots.push({ wordIdx, unitIdx: i, token: '<', isVowel: false, optionalDeletion: false });
      slots.push({ wordIdx, unitIdx: i, token: 'aa', isVowel: true, optionalDeletion: false });
      continue;
    }

    if ((base === 'ا' || base === 'ى') && !hasShadda) {
      const prevTanween = prev?.marks.includes('\u064B');
      if (prevTanween && isFinal) continue;
      if (base === 'ا' && i === 0 && !vowelMark) {
        slots.push({ wordIdx, unitIdx: i, token: 'i', isVowel: true, optionalDeletion: true });
        continue;
      }
      const prevEmph = prev ? EMPHATIC_BASE_CHARS.has(prev.baseChar) : false;
      const lastSlot = slots[slots.length - 1];
      if (lastSlot && lastSlot.unitIdx === i - 1 && (lastSlot.token === 'a' || lastSlot.token === 'A')) {
        lastSlot.token = lastSlot.token === 'A' || prevEmph ? 'AA' : 'aa';
      } else {
        slots.push({ wordIdx, unitIdx: i, token: prevEmph ? 'AA' : 'aa', isVowel: true, optionalDeletion: false });
      }
      continue;
    }

    if (base === 'و' && !hasShadda && !vowelMark && prev && (prev.marks.includes('\u064F') || !prev.marks)) {
      const lastSlot = slots[slots.length - 1];
      if (lastSlot && lastSlot.unitIdx === i - 1 && (lastSlot.token === 'u' || lastSlot.token === 'U')) {
        lastSlot.token = lastSlot.token === 'U' ? 'UU' : 'uu';
      } else {
        slots.push({ wordIdx, unitIdx: i, token: 'uu', isVowel: true, optionalDeletion: false });
      }
      continue;
    }

    if (base === 'ي' && !hasShadda && !vowelMark && prev && prev.marks.includes('\u0650')) {
      const lastSlot = slots[slots.length - 1];
      if (lastSlot && lastSlot.unitIdx === i - 1 && (lastSlot.token === 'i' || lastSlot.token === 'I')) {
        lastSlot.token = lastSlot.token === 'I' ? 'II' : 'ii';
      } else {
        slots.push({ wordIdx, unitIdx: i, token: 'ii', isVowel: true, optionalDeletion: false });
      }
      continue;
    }

    let consTok = PHONEME_CONSONANT_MAP[base];
    if (!consTok) continue;
    const isSolar =
      i === 2 &&
      normalizeBaseChar(units[0].baseChar) === 'ا' &&
      units[1].baseChar === 'ل' &&
      ![...units[1].marks].some((m) => SHORT_VOWELS.has(m)) &&
      SUN_LETTERS.has(base);

    if (hasShadda || isSolar) {
      consTok = consTok + consTok;
    }

    // Trailing ة at word end can be pausal 'h' or omitted silently
    slots.push({
      wordIdx,
      unitIdx: i,
      token: consTok,
      isVowel: false,
      optionalDeletion: isFinal && base === 'ة',
    });

    if (vowelMark === '\u064E') slots.push({ wordIdx, unitIdx: i, token: emphatic ? 'A' : 'a', isVowel: true, optionalDeletion: isFinalPronounced });
    else if (vowelMark === '\u064F') slots.push({ wordIdx, unitIdx: i, token: emphatic ? 'U' : 'u', isVowel: true, optionalDeletion: isFinalPronounced });
    else if (vowelMark === '\u0650') slots.push({ wordIdx, unitIdx: i, token: emphatic ? 'I' : 'i', isVowel: true, optionalDeletion: isFinalPronounced });
    else if (vowelMark === '\u064B') {
      slots.push({ wordIdx, unitIdx: i, token: emphatic ? 'A' : 'a', isVowel: true, optionalDeletion: isFinalPronounced });
      slots.push({ wordIdx, unitIdx: i, token: 'n', isVowel: false, isTanweenN: true, optionalDeletion: true });
    } else if (vowelMark === '\u064C') {
      slots.push({ wordIdx, unitIdx: i, token: emphatic ? 'U' : 'u', isVowel: true, optionalDeletion: isFinalPronounced });
      slots.push({ wordIdx, unitIdx: i, token: 'n', isVowel: false, isTanweenN: true, optionalDeletion: true });
    } else if (vowelMark === '\u064D') {
      slots.push({ wordIdx, unitIdx: i, token: emphatic ? 'I' : 'i', isVowel: true, optionalDeletion: isFinalPronounced });
      slots.push({ wordIdx, unitIdx: i, token: 'n', isVowel: false, isTanweenN: true, optionalDeletion: true });
    }
  }

  return slots;
}

function slotMatchCost(slot: ExpectedPhonemeSlot, obs: TimedPhonemeEmission): number {
  const primary = phonemeTokenCost(slot.token, obs.token);
  if (primary.diffKind === 'exact') return 0;
  // Slightly soften connected-speech shadda length mismatch in long passages
  if (primary.diffKind === 'shadda_only') return 0.18;
  // Trailing taa marbuta 'h' vs 't' is valid pausal stop
  if (slot.optionalDeletion && slot.token === 't' && obs.token === 'h') return 0.02;
  // Borderline CTC top-2 match softening if altToken equals expected
  if (obs.altToken && (obs.altConfidence ?? 0) >= 0.25) {
    const altCmp = phonemeTokenCost(slot.token, obs.altToken);
    if (altCmp.diffKind === 'exact') return 0.14;
  }
  return primary.cost;
}

/**
 * Aligns a stream of timed Wav2Vec2 phonemes onto canonical reference words using
 * phoneme-level DP, reconstructing word-level Arabic transcriptions and per-word acoustic confidence.
 */
export function alignPhonemeStreamToWords(
  referenceText: string,
  observedEmissions: TimedPhonemeEmission[],
  dspMetrics?: WavAcousticMetrics | null
): {
  spokenTokens: SpokenTokenInput[];
  alignedSummaryAr: string;
} {
  const refWords = referenceText.trim().split(/\s+/).filter(Boolean);
  if (refWords.length === 0 || observedEmissions.length === 0) {
    return { spokenTokens: [], alignedSummaryAr: '' };
  }

  const expSlots: ExpectedPhonemeSlot[] = [];
  const wordExpectedRanges: Array<{ startSlot: number; endSlot: number }> = [];
  for (let wIdx = 0; wIdx < refWords.length; wIdx++) {
    const startSlot = expSlots.length;
    expSlots.push(...buildExpectedWordSlots(refWords[wIdx], wIdx));
    wordExpectedRanges.push({ startSlot, endSlot: expSlots.length });
  }

  const M = expSlots.length;
  const N = observedEmissions.length;
  const dp: number[][] = Array.from({ length: M + 1 }, () => Array(N + 1).fill(0));
  for (let i = 1; i <= M; i++) {
    const delCost = expSlots[i - 1].optionalDeletion ? 0.14 : 0.85;
    dp[i][0] = dp[i - 1][0] + delCost;
  }
  for (let j = 1; j <= N; j++) {
    dp[0][j] = dp[0][j - 1] + 0.85;
  }

  for (let i = 1; i <= M; i++) {
    const slot = expSlots[i - 1];
    const delCost = slot.optionalDeletion ? 0.14 : 0.85;
    for (let j = 1; j <= N; j++) {
      const obs = observedEmissions[j - 1];
      const subCost = slotMatchCost(slot, obs);
      let best = Math.min(dp[i - 1][j] + delCost, dp[i][j - 1] + 0.85, dp[i - 1][j - 1] + subCost);
      // Support phoneme transposition across adjacent tokens
      if (
        i > 1 &&
        j > 1 &&
        slot.wordIdx === expSlots[i - 2].wordIdx &&
        slotMatchCost(slot, observedEmissions[j - 2]) < 0.15 &&
        slotMatchCost(expSlots[i - 2], obs) < 0.15
      ) {
        best = Math.min(best, dp[i - 2][j - 2] + 0.9);
      }
      dp[i][j] = best;
    }
  }

  type Op =
    | { kind: 'sub'; slotIdx: number; obsIdx: number }
    | { kind: 'del'; slotIdx: number }
    | { kind: 'ins'; obsIdx: number; nearSlotIdx: number };

  const ops: Op[] = [];
  let i = M;
  let j = N;
  while (i > 0 || j > 0) {
    if (
      i > 1 &&
      j > 1 &&
      expSlots[i - 1].wordIdx === expSlots[i - 2].wordIdx &&
      slotMatchCost(expSlots[i - 1], observedEmissions[j - 2]) < 0.15 &&
      slotMatchCost(expSlots[i - 2], observedEmissions[j - 1]) < 0.15 &&
      Math.abs(dp[i][j] - (dp[i - 2][j - 2] + 0.9)) < 1e-5
    ) {
      ops.unshift({ kind: 'sub', slotIdx: i - 1, obsIdx: j - 2 });
      ops.unshift({ kind: 'sub', slotIdx: i - 2, obsIdx: j - 1 });
      i -= 2;
      j -= 2;
      continue;
    }
    if (i > 0 && j > 0) {
      const c = slotMatchCost(expSlots[i - 1], observedEmissions[j - 1]);
      if (Math.abs(dp[i][j] - (dp[i - 1][j - 1] + c)) < 1e-5) {
        ops.unshift({ kind: 'sub', slotIdx: i - 1, obsIdx: j - 1 });
        i--;
        j--;
        continue;
      }
    }
    if (i > 0) {
      const delCost = expSlots[i - 1].optionalDeletion ? 0.14 : 0.85;
      if (Math.abs(dp[i][j] - (dp[i - 1][j] + delCost)) < 1e-5) {
        ops.unshift({ kind: 'del', slotIdx: i - 1 });
        i--;
        continue;
      }
    }
    ops.unshift({ kind: 'ins', obsIdx: j - 1, nearSlotIdx: Math.max(0, i - 1) });
    j--;
  }

  // Group matched/substituted/inserted emissions per reference word
  const wordBindings: Array<{
    slotOps: Map<number, TimedPhonemeEmission>;
    deletedSlots: Set<number>;
    extraEmissions: TimedPhonemeEmission[];
    allEmissions: TimedPhonemeEmission[];
  }> = refWords.map(() => ({
    slotOps: new Map(),
    deletedSlots: new Set(),
    extraEmissions: [],
    allEmissions: [],
  }));

  for (const op of ops) {
    if (op.kind === 'sub') {
      const slot = expSlots[op.slotIdx];
      const em = observedEmissions[op.obsIdx];
      wordBindings[slot.wordIdx].slotOps.set(op.slotIdx, em);
      wordBindings[slot.wordIdx].allEmissions.push(em);
    } else if (op.kind === 'del') {
      const slot = expSlots[op.slotIdx];
      wordBindings[slot.wordIdx].deletedSlots.add(op.slotIdx);
    } else {
      // Keep inserted/extra emissions strictly separate so breaths, restarts, or
      // mis-timed neighbor phonemes NEVER contaminate an adjacent word's spelling!
      const slot = expSlots[Math.min(expSlots.length - 1, op.nearSlotIdx)];
      const em = observedEmissions[op.obsIdx];
      if (slot) {
        wordBindings[slot.wordIdx].extraEmissions.push(em);
      }
    }
  }

  const spokenTokens: SpokenTokenInput[] = [];

  for (let wIdx = 0; wIdx < refWords.length; wIdx++) {
    const b = wordBindings[wIdx];
    const range = wordExpectedRanges[wIdx];
    const reqConsSlots = [];
    for (let s = range.startSlot; s < range.endSlot; s++) {
      if (!expSlots[s].optionalDeletion && !expSlots[s].isVowel) reqConsSlots.push(s);
    }
    const matchedConsCount = reqConsSlots.filter((s) => b.slotOps.has(s)).length;

    // If word had virtually no aligned consonants -> full omission! Do not emit token
    if (b.allEmissions.length === 0 || (reqConsSlots.length >= 2 && matchedConsCount === 0)) {
      continue;
    }

    b.allEmissions.sort((a, c) => a.startMs - c.startMs);
    const offsetMs = b.allEmissions[0].startMs;
    const endMs = b.allEmissions[b.allEmissions.length - 1].endMs;
    const durationMs = Math.max(80, endMs - offsetMs);
    const meanConf = Number(
      (b.allEmissions.reduce((sum, e) => sum + e.confidence, 0) / b.allEmissions.length).toFixed(2)
    );

    const observedPhonemes = b.allEmissions.map((e) => e.token);
    const expectedNonOpt = [];
    for (let s = range.startSlot; s < range.endSlot; s++) {
      if (!expSlots[s].optionalDeletion) expectedNonOpt.push(expSlots[s].token);
    }
    const cmpPhon = comparePhonemeSequences(expectedNonOpt, observedPhonemes);

    // Count genuine errors on non-optional slots
    let hasSignificantDiff = false;
    const units = parseArabicLetterUnits(cleanArabicToken(refWords[wIdx]));
    const modifiedChars = units.map((u) => ({
      char: u.baseChar,
      marks: u.marks,
      deleted: false,
    }));

    for (let s = range.startSlot; s < range.endSlot; s++) {
      const slot = expSlots[s];
      const em = b.slotOps.get(s);
      const u = modifiedChars[slot.unitIdx];
      if (!u) continue;

      if (!em) {
        if (slot.isTanweenN) {
          // Dropping tanween 'n' turns 'بً' + silent 'ا' into plain fathah 'بَ' when silent 'ا' follows
          if (u.marks.includes('\u064B')) {
            u.marks = u.marks.replace('\u064B', '\u064E');
            if (modifiedChars[slot.unitIdx + 1]?.char === 'ا') {
              modifiedChars[slot.unitIdx + 1].deleted = true;
            }
          }
          continue;
        }
        if (!slot.optionalDeletion && !slot.isVowel) {
          hasSignificantDiff = true;
          // Only delete consonant unit if non-optional consonant was dropped
          if (slot.unitIdx === 0 || !['ا', 'ل'].includes(u.char)) {
            u.deleted = true;
          }
        }
        continue;
      }

      const costInfo = phonemeTokenCost(slot.token, em.token);
      if (costInfo.diffKind === 'consonant_swap' || costInfo.diffKind === 'emphatic_pair') {
        const obsFeat = normalizePhonemeFeature(em.token);
        const mappedAr = PHONEME_TO_SINGLE_AR[obsFeat.base];
        // Avoid replacing 'ة' with 'ه' at end of word when pausal
        if (mappedAr && !(slot.optionalDeletion && slot.token === 't' && em.token === 'h')) {
          hasSignificantDiff = true;
          u.char = mappedAr;
        }
      } else if (costInfo.diffKind === 'vowel_only') {
        const mark = vowelMarkFromPhoneme(em.token);
        if (mark && !(slot.optionalDeletion && u.marks.includes('\u0652'))) {
          hasSignificantDiff = true;
          const keepShadda = u.marks.includes(SHADDA) ? SHADDA : '';
          u.marks = keepShadda + mark;
        }
      }
    }

    // Reconstruct clean Arabic token:
    // - If word largely diverges (whole-word substitution, phonemeAccuracy < 0.55) or transposed,
    //   render directly from the aligned acoustic phonemes (`H a l ii b` -> `حَلِيب`).
    // - If close (1-2 consonant/vowel/omission edits on the same skeleton), patch expected units cleanly.
    // - If alignment broke down with low acoustic certainty (phonemeAccuracy < 0.48 & meanConf < 0.82),
    //   report honest low confidence so Rasd gates it as `uncertain_asr` instead of inventing garbled errors!
    let renderedText = cleanArabicToken(refWords[wIdx]);
    let calibratedConf = meanConf;
    if (cmpPhon.phonemeAccuracy < 0.48 && meanConf < 0.82) {
      calibratedConf = Math.min(meanConf, 0.48);
      renderedText = phonemesToApproxArabic(observedPhonemes) || renderedText;
    } else if (cmpPhon.phonemeAccuracy < 0.55 || cmpPhon.transpositions > 0) {
      renderedText = phonemesToApproxArabic(observedPhonemes) || renderedText;
    } else if (hasSignificantDiff) {
      const rebuilt = modifiedChars
        .filter((mc) => !mc.deleted)
        .map((mc) => mc.char + mc.marks)
        .join('');
      renderedText = rebuilt.length >= 2 ? rebuilt : phonemesToApproxArabic(observedPhonemes) || renderedText;
    }

    spokenTokens.push({
      text: renderedText,
      confidence: calibratedConf,
      phonemeConfidence: calibratedConf,
      offsetMs,
      durationMs,
      observedPhonemes,
    });
  }

  // Assign each real DSP silence pause (>= 1150ms) to AT MOST ONE word (the first word immediately after that pause)
  const dspPauses = dspMetrics?.longPauses ?? [];
  const claimedTokenIndices = new Set<number>();
  for (const pause of dspPauses) {
    const idx = spokenTokens.findIndex(
      (t, ti) => !claimedTokenIndices.has(ti) && typeof t.offsetMs === 'number' && t.offsetMs >= pause.endMs - 250
    );
    if (idx >= 0) {
      claimedTokenIndices.add(idx);
      spokenTokens[idx].hesitatedBeforeMs = Math.max(spokenTokens[idx].hesitatedBeforeMs || 0, pause.durationMs);
    }
  }

  return {
    spokenTokens,
    alignedSummaryAr: `محاذاة ${observedEmissions.length} فونيمًا صوتيًا إلى ${spokenTokens.length} كلمات من أصل ${refWords.length}.`,
  };
}

export { VOWEL_PHONEMES };
