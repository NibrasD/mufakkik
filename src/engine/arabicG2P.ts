/**
 * Deterministic Arabic Grapheme-to-Phoneme (G2P) and Phoneme-to-Arabic renderer
 * aligned with the 78-symbol Halabi/IqraEval phoneme vocabulary used by
 * acoustic Wav2Vec2 CTC models (zero LLM language-model bias).
 */

import {
  SHADDA,
  SHORT_VOWELS,
  SUKUN,
  cleanArabicToken,
  normalizeBaseChar,
  parseArabicLetterUnits,
} from './arabicLinguistics';

export const PHONEME_CONSONANT_MAP: Record<string, string> = {
  'ء': '<',
  'أ': '<',
  'إ': '<',
  'ؤ': '<',
  'ئ': '<',
  'آ': '<',
  'ب': 'b',
  'ت': 't',
  'ث': '^',
  'ج': 'j',
  'ح': 'H',
  'خ': 'x',
  'د': 'd',
  'ذ': '*',
  'ر': 'r',
  'ز': 'z',
  'س': 's',
  'ش': '$',
  'ص': 'S',
  'ض': 'D',
  'ط': 'T',
  'ظ': 'Z',
  'ع': 'E',
  'غ': 'g',
  'ف': 'f',
  'ق': 'q',
  'ك': 'k',
  'ل': 'l',
  'م': 'm',
  'ن': 'n',
  'ه': 'h',
  'ة': 't',
  'و': 'w',
  'ي': 'y',
};

const PHONEME_TO_AR_CHAR: Record<string, string> = {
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
  p: 'ب',
  v: 'ف',
};

const EMPHATIC_BASE_CHARS = new Set(['ص', 'ض', 'ط', 'ظ', 'خ', 'غ', 'ق']);
const SUN_LETTERS = new Set(['ت', 'ث', 'د', 'ذ', 'ر', 'ز', 'س', 'ش', 'ص', 'ض', 'ط', 'ظ', 'ل', 'ن']);

export const VOWEL_PHONEMES = new Set(['a', 'aa', 'A', 'AA', 'i', 'ii', 'I', 'II', 'u', 'uu', 'U', 'UU', 'AH']);

export interface PhonemeWordSpec {
  word: string;
  phonemes: string[];
  pausalPhonemes: string[];
  hasExplicitVowels: boolean;
}

/** normalizes a single Halabi phoneme token (e.g. 'bb' -> base 'b', geminated=true; 'AA' -> vowel 'aa'). */
export function normalizePhonemeFeature(tok: string): {
  base: string;
  isGeminated: boolean;
  isVowel: boolean;
  isLongVowel: boolean;
  vowelQuality: 'a' | 'i' | 'u' | null;
} {
  if (!tok) {
    return { base: '', isGeminated: false, isVowel: false, isLongVowel: false, vowelQuality: null };
  }
  if (VOWEL_PHONEMES.has(tok)) {
    const lower = tok.toLowerCase();
    const isLong = lower.length === 2 && lower !== 'ah';
    const vowelQuality = lower.startsWith('a') ? 'a' : lower.startsWith('i') ? 'i' : 'u';
    return { base: lower[0], isGeminated: false, isVowel: true, isLongVowel: isLong, vowelQuality };
  }
  const isGeminated = tok.length === 2 && tok[0] === tok[1];
  const base = isGeminated ? tok[0] : tok;
  return { base, isGeminated, isVowel: false, isLongVowel: false, vowelQuality: null };
}

/** Converts a single Arabic word (with or without diacritics) into Halabi/IqraEval phoneme tokens. */
export function arabicWordToPhonemes(rawWord: string, isPhraseInitial = false): PhonemeWordSpec {
  const clean = cleanArabicToken(rawWord);
  const units = parseArabicLetterUnits(clean);
  if (units.length === 0) {
    return { word: rawWord, phonemes: [], pausalPhonemes: [], hasExplicitVowels: false };
  }

  const hasExplicitVowels = units.some((u) => [...u.marks].some((m) => SHORT_VOWELS.has(m) || m === SHADDA));
  const phonemes: string[] = [];

  for (let i = 0; i < units.length; i++) {
    const u = units[i];
    const prev = i > 0 ? units[i - 1] : undefined;
    const next = i < units.length - 1 ? units[i + 1] : undefined;
    const base = u.baseChar;
    const emphatic = EMPHATIC_BASE_CHARS.has(base);
    const hasShadda = u.marks.includes(SHADDA);
    const vowelMark = [...u.marks].find((m) => SHORT_VOWELS.has(m) || m === SUKUN);

    // Definite article الـ at word start
    if (i === 0 && normalizeBaseChar(base) === 'ا' && next?.baseChar === 'ل' && ![...next.marks].some((m) => SHORT_VOWELS.has(m))) {
      if (isPhraseInitial || base === 'أ' || base === 'إ') {
        phonemes.push('a');
      }
      const afterLam = units[i + 2];
      if (afterLam && SUN_LETTERS.has(afterLam.baseChar)) {
        // Assimilated solar lam: skip 'l' and geminate following letter if not already marked
        continue;
      }
      phonemes.push('l');
      i++; // consume 'ل'
      continue;
    }

    // Alif madda (آ)
    if (base === 'آ') {
      phonemes.push('<', 'aa');
      continue;
    }

    // Plain alif / alif maqsura without marks: long vowel aa (skip silent tanween-alif or silent alif wasl)
    if ((base === 'ا' || base === 'ى') && !hasShadda) {
      const prevTanweenFath = prev?.marks.includes('\u064B');
      if (prevTanweenFath && i === units.length - 1) {
        continue;
      }
      if (base === 'ا' && i === 0 && vowelMark === undefined) {
        // Initial unvoweled hamzat wasl: optional 'i'/'a'
        if (isPhraseInitial) phonemes.push('i');
        continue;
      }
      const prevEmph = prev ? EMPHATIC_BASE_CHARS.has(prev.baseChar) : false;
      // Avoid doubling if preceding fatha was already followed by explicit madd expectation: upgrade previous short 'a'/'A' -> 'aa'/'AA'
      const lastP = phonemes[phonemes.length - 1];
      if (lastP === 'a' || lastP === 'A') {
        phonemes[phonemes.length - 1] = lastP === 'A' || prevEmph ? 'AA' : 'aa';
      } else {
        phonemes.push(prevEmph ? 'AA' : 'aa');
      }
      continue;
    }

    // Long vowel و or ي when unvoweled after compatible short vowel
    if (base === 'و' && !hasShadda && !vowelMark && prev && (prev.marks.includes('\u064F') || !prev.marks)) {
      const lastP = phonemes[phonemes.length - 1];
      if (lastP === 'u' || lastP === 'U') {
        phonemes[phonemes.length - 1] = lastP === 'U' ? 'UU' : 'uu';
      } else {
        phonemes.push('uu');
      }
      continue;
    }
    if (base === 'ي' && !hasShadda && !vowelMark && prev && prev.marks.includes('\u0650')) {
      const lastP = phonemes[phonemes.length - 1];
      if (lastP === 'i' || lastP === 'I') {
        phonemes[phonemes.length - 1] = lastP === 'I' ? 'II' : 'ii';
      } else {
        phonemes.push('ii');
      }
      continue;
    }

    // Consonantal mapping (taa marbuta behaves as 'h' in pause, 't' in connected speech)
    let consTok = PHONEME_CONSONANT_MAP[base];
    if (!consTok) continue;
    // Solar assimilation if preceded directly by definite 'ال'
    const isSolarAssimilated =
      i === 2 &&
      normalizeBaseChar(units[0].baseChar) === 'ا' &&
      units[1].baseChar === 'ل' &&
      ![...units[1].marks].some((m) => SHORT_VOWELS.has(m)) &&
      SUN_LETTERS.has(base);

    if (hasShadda || isSolarAssimilated) {
      consTok = consTok + consTok;
    }
    phonemes.push(consTok);

    // Emit short vowel / tanween attached to this consonant
    if (vowelMark === '\u064E') phonemes.push(emphatic ? 'A' : 'a');
    else if (vowelMark === '\u064F') phonemes.push(emphatic ? 'U' : 'u');
    else if (vowelMark === '\u0650') phonemes.push(emphatic ? 'I' : 'i');
    else if (vowelMark === '\u064B') phonemes.push(emphatic ? 'A' : 'a', 'n');
    else if (vowelMark === '\u064C') phonemes.push(emphatic ? 'U' : 'u', 'n');
    else if (vowelMark === '\u064D') phonemes.push(emphatic ? 'I' : 'i', 'n');
  }

  // Construct pausal variant: drop final case vowel/tanween (except tanween fath -> aa) and soften trailing ة ('t' -> 'h')
  const pausalPhonemes = [...phonemes];
  const lastUnit = units[units.length - 1];
  if (lastUnit.baseChar === 'ة') {
    while (pausalPhonemes.length > 0 && ['a', 'u', 'i', 'n'].includes(pausalPhonemes[pausalPhonemes.length - 1])) {
      pausalPhonemes.pop();
    }
    if (pausalPhonemes[pausalPhonemes.length - 1] === 't') {
      pausalPhonemes[pausalPhonemes.length - 1] = 'h';
    }
  } else if (lastUnit.marks.includes('\u064B')) {
    // الوقف على تنوين الفتح بالألف (بَيْتًا -> بَيْتَا)
    if (pausalPhonemes[pausalPhonemes.length - 1] === 'n') {
      pausalPhonemes.pop();
      const lastV = pausalPhonemes[pausalPhonemes.length - 1];
      if (lastV === 'a' || lastV === 'A') pausalPhonemes[pausalPhonemes.length - 1] = lastV === 'A' ? 'AA' : 'aa';
    }
  } else if (['a', 'A', 'i', 'I', 'u', 'U', 'n'].includes(pausalPhonemes[pausalPhonemes.length - 1])) {
    while (pausalPhonemes.length > 0 && ['n', 'a', 'A', 'i', 'I', 'u', 'U'].includes(pausalPhonemes[pausalPhonemes.length - 1])) {
      const removed = pausalPhonemes.pop();
      if (removed !== 'n') break;
    }
  }

  return { word: clean, phonemes, pausalPhonemes, hasExplicitVowels };
}

/**
 * Renders an acoustic phoneme slice directly into readable diacritized Arabic script
 * based SOLELY on heard phonemes (no LLM word guessing!).
 */
export function phonemesToApproxArabic(tokens: string[]): string {
  if (!tokens || tokens.length === 0) return '';
  let out = '';

  for (let i = 0; i < tokens.length; i++) {
    const feat = normalizePhonemeFeature(tokens[i]);
    if (!feat.base) continue;

    if (!feat.isVowel) {
      const arChar = PHONEME_TO_AR_CHAR[feat.base] ?? '';
      if (!arChar) continue;
      out += arChar;
      if (feat.isGeminated) out += SHADDA;
      continue;
    }

    // Vowel token following previous consonant (or onset if word starts with vowel)
    if (out.length === 0 && (feat.vowelQuality === 'a' || feat.vowelQuality === 'i' || feat.vowelQuality === 'u')) {
      out += feat.vowelQuality === 'i' ? 'إِ' : feat.vowelQuality === 'u' ? 'أُ' : 'أَ';
      if (feat.isLongVowel && feat.vowelQuality === 'a') out = 'آ';
      continue;
    }

    if (feat.isLongVowel) {
      if (feat.vowelQuality === 'a') out += '\u064Eا';
      else if (feat.vowelQuality === 'u') out += '\u064Fو';
      else out += '\u0650ي';
    } else {
      if (feat.vowelQuality === 'a') out += '\u064E';
      else if (feat.vowelQuality === 'u') out += '\u064F';
      else out += '\u0650';
    }
  }

  // Fold trailing "ُ ن" / "َ ن" / "ِ ن" when acoustic word clearly ended in nunation? Keep explicit phonetic accuracy!
  return out;
}

/** Computes phoneme-feature distance between two Halabi tokens (distinguishes consonant vs emphatic vs vowel vs gemination). */
export function phonemeTokenCost(a: string, b: string): {
  cost: number;
  diffKind: 'exact' | 'vowel_only' | 'emphatic_pair' | 'shadda_only' | 'consonant_swap';
} {
  if (a === b) return { cost: 0, diffKind: 'exact' };
  const fa = normalizePhonemeFeature(a);
  const fb = normalizePhonemeFeature(b);

  if (fa.isVowel && fb.isVowel) {
    // Emphatic vs plain same vowel quality ('a' vs 'A', 'uu' vs 'UU') is allophonic coarticulation, NOT a short vowel error!
    if (fa.vowelQuality === fb.vowelQuality && fa.isLongVowel === fb.isLongVowel) {
      return { cost: 0.05, diffKind: 'exact' };
    }
    if (fa.vowelQuality === fb.vowelQuality) {
      // Short vs long vowel mismatch (حركة قصيرة مقابل مد)
      return { cost: 0.65, diffKind: 'vowel_only' };
    }
    // Clear short-vowel substitution (َ vs ُ vs ِ)
    return { cost: 0.85, diffKind: 'vowel_only' };
  }

  if (!fa.isVowel && !fb.isVowel) {
    if (fa.base === fb.base && fa.isGeminated !== fb.isGeminated) {
      return { cost: 0.55, diffKind: 'shadda_only' };
    }
    const pairKey = [fa.base, fb.base].sort().join(':');
    if (pairKey === 'S:s' || pairKey === 'T:t' || pairKey === 'D:d' || pairKey === 'Z:z' || pairKey === '*:Z' || pairKey === '^:s' || pairKey === '^:t' || pairKey === 'k:q') {
      return { cost: 0.78, diffKind: 'emphatic_pair' };
    }
    return { cost: 1.0, diffKind: 'consonant_swap' };
  }

  return { cost: 1.25, diffKind: 'consonant_swap' };
}

/** Aligns two phoneme sequences via Damerau-Levenshtein feature DP and computes phoneme accuracy & breakdown. */
export function comparePhonemeSequences(
  expectedPhonemes: string[],
  observedPhonemes: string[]
): {
  phonemeAccuracy: number;
  consonantSwaps: number;
  vowelMismatches: number;
  shaddaMismatches: number;
  deletions: number;
  insertions: number;
  transpositions: number;
} {
  const m = expectedPhonemes.length;
  const n = observedPhonemes.length;
  if (m === 0 && n === 0) {
    return { phonemeAccuracy: 1, consonantSwaps: 0, vowelMismatches: 0, shaddaMismatches: 0, deletions: 0, insertions: 0, transpositions: 0 };
  }
  if (m === 0 || n === 0) {
    return { phonemeAccuracy: 0, consonantSwaps: 0, vowelMismatches: 0, shaddaMismatches: 0, deletions: m, insertions: n, transpositions: 0 };
  }

  const dp: number[][] = Array.from({ length: m + 1 }, () => Array(n + 1).fill(0));
  for (let i = 0; i <= m; i++) dp[i][0] = i * 0.9;
  for (let j = 0; j <= n; j++) dp[0][j] = j * 0.9;

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const sub = phonemeTokenCost(expectedPhonemes[i - 1], observedPhonemes[j - 1]).cost;
      let best = Math.min(dp[i - 1][j] + 0.9, dp[i][j - 1] + 0.9, dp[i - 1][j - 1] + sub);
      if (
        i > 1 &&
        j > 1 &&
        expectedPhonemes[i - 1] === observedPhonemes[j - 2] &&
        expectedPhonemes[i - 2] === observedPhonemes[j - 1] &&
        expectedPhonemes[i - 1] !== expectedPhonemes[i - 2]
      ) {
        best = Math.min(best, dp[i - 2][j - 2] + 0.95);
      }
      dp[i][j] = best;
    }
  }

  let consonantSwaps = 0;
  let vowelMismatches = 0;
  let shaddaMismatches = 0;
  let deletions = 0;
  let insertions = 0;
  let transpositions = 0;

  let i = m;
  let j = n;
  while (i > 0 || j > 0) {
    if (
      i > 1 &&
      j > 1 &&
      expectedPhonemes[i - 1] === observedPhonemes[j - 2] &&
      expectedPhonemes[i - 2] === observedPhonemes[j - 1] &&
      expectedPhonemes[i - 1] !== expectedPhonemes[i - 2] &&
      Math.abs(dp[i][j] - (dp[i - 2][j - 2] + 0.95)) < 1e-6
    ) {
      transpositions++;
      i -= 2;
      j -= 2;
      continue;
    }
    if (i > 0 && j > 0) {
      const res = phonemeTokenCost(expectedPhonemes[i - 1], observedPhonemes[j - 1]);
      if (Math.abs(dp[i][j] - (dp[i - 1][j - 1] + res.cost)) < 1e-6) {
        if (res.diffKind === 'vowel_only') vowelMismatches++;
        else if (res.diffKind === 'shadda_only') shaddaMismatches++;
        else if (res.diffKind === 'emphatic_pair' || res.diffKind === 'consonant_swap') consonantSwaps++;
        i--;
        j--;
        continue;
      }
    }
    if (i > 0 && Math.abs(dp[i][j] - (dp[i - 1][j] + 0.9)) < 1e-6) {
      deletions++;
      i--;
    } else {
      insertions++;
      j--;
    }
  }

  const maxLen = Math.max(m, n, 1);
  const phonemeAccuracy = Math.max(0, Math.min(1, 1 - dp[m][n] / maxLen));
  return { phonemeAccuracy, consonantSwaps, vowelMismatches, shaddaMismatches, deletions, insertions, transpositions };
}
