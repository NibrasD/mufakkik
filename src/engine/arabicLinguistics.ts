/**
 * Core Arabic script, phonetic-orthographic, Damerau-Levenshtein transposition,
 * vowel/diacritic comparison, syllabification, and non-linear root-index mapping primitives
 * shared across Rasd, Mufakkik, and Mishkah.
 */

export const DIACRITIC_RE = /[\u064B-\u065F\u0670]/g;
export const HAS_DIACRITIC_RE = /[\u064B-\u065F\u0670]/;
export const SINGLE_DIACRITIC_RE = /^[\u064B-\u065F\u0670\u0640]$/;
export const SHORT_VOWELS = new Set(['\u064E', '\u064F', '\u0650', '\u064B', '\u064C', '\u064D']); // َ ُ ِ ً ٌ ٍ
export const SUKUN = '\u0652';
export const SHADDA = '\u0651';

export interface LetterUnit {
  baseChar: string;
  marks: string;
  baseIndex: number;
}

export interface LetterSubstitutionDetail {
  expectedChar: string;
  observedChar: string;
  phonologicalPairLabel?: string;
  visualDotGroupLabel?: string;
}

export interface LetterTranspositionDetail {
  expectedPair: string;
  observedPair: string;
  position: number;
}

export interface VowelDiffDetail {
  baseChar: string;
  position: number;
  isFinalLetter: boolean;
  expectedMarkLabel: string;
  observedMarkLabel: string;
  shaddaMismatch: boolean;
}

export interface WordComparisonResult {
  normalizedExpected: string;
  normalizedObserved: string;
  exactBaseMatch: boolean;
  exactFullMatch: boolean;
  editDistance: number;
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
  validPausalStop: boolean;
}

const PHONOLOGICAL_PAIR_MAP: ReadonlyArray<[string, string, string]> = [
  ['س', 'ص', 'تفخيم وترقيق (ص / س)'],
  ['ت', 'ط', 'تفخيم وترقيق (ط / ت)'],
  ['د', 'ض', 'تفخيم وترقيق (ض / د)'],
  ['ذ', 'ظ', 'تفخيم وترقيق (ظ / ذ)'],
  ['ث', 'س', 'بين-أسناني / صفيري (ث / س)'],
  ['ذ', 'ز', 'بين-أسناني / صفيري (ذ / ز)'],
  ['ظ', 'ز', 'إطباق / صفير (ظ / ز)'],
  ['ث', 'ت', 'بين-أسناني / انفجاري (ث / ت)'],
  ['ح', 'ه', 'حلقي / حنجري (ح / هـ)'],
  ['ق', 'ك', 'لهوي / طبقي (ق / ك)'],
  ['خ', 'غ', 'مخرجان متقاربان (خ / غ)'],
  ['ع', 'ا', 'حلقي / حنجري (ع / أ)'],
];

const VISUAL_DOT_GROUPS: ReadonlyArray<{ label: string; chars: string }> = [
  { label: 'مجموعة الباء والتاء والثاء والنون', chars: 'بتثني' },
  { label: 'مجموعة الجيم والحاء والخاء', chars: 'جحخ' },
  { label: 'مجموعة الدال والذال', chars: 'دذ' },
  { label: 'مجموعة الراء والزاي', chars: 'رز' },
  { label: 'مجموعة السين والشين', chars: 'سش' },
  { label: 'مجموعة الصاد والضاد', chars: 'صض' },
  { label: 'مجموعة الطاء والظاء', chars: 'طظ' },
  { label: 'مجموعة العين والغين', chars: 'عغ' },
  { label: 'مجموعة الفاء والقاف', chars: 'فق' },
];

export const DOT_CONFUSABLE_CHARS = new Set(
  VISUAL_DOT_GROUPS.flatMap((group) => [...group.chars])
);

export function hasArabicDiacritics(text: string): boolean {
  return HAS_DIACRITIC_RE.test(text);
}

export function normalizeBaseChar(ch: string): string {
  if ('أإآٱ'.includes(ch)) return 'ا';
  if (ch === 'ة') return 'ه';
  if (ch === 'ى') return 'ي';
  return ch;
}

export function stripDiacritics(text: string): string {
  return text.normalize('NFC').replace(/[\u064B-\u065F\u0670\u0640]/g, '');
}

export function cleanArabicToken(text: string): string {
  return text
    .normalize('NFC')
    .replace(/[.,!?،؟؛:«»"()[\]{}…\-–—]/g, '')
    .replace(/\u0640/g, '')
    .trim();
}

export function normalizeForMatching(text: string): string {
  return stripDiacritics(cleanArabicToken(text))
    .replace(/[أإآٱ]/g, 'ا')
    .trim();
}

/** Splits an Arabic token into base letters with their attached diacritics (preserving marks). */
export function parseArabicLetterUnits(word: string): LetterUnit[] {
  const cleaned = cleanArabicToken(word);
  const units: LetterUnit[] = [];
  for (const ch of cleaned) {
    if (SINGLE_DIACRITIC_RE.test(ch)) {
      if (ch !== '\u0640' && units.length > 0) {
        units[units.length - 1].marks += ch;
      }
      continue;
    }
    units.push({
      baseChar: ch,
      marks: '',
      baseIndex: units.length,
    });
  }
  return units;
}

export function getPhonologicalPairLabel(a: string, b: string): string | undefined {
  const na = normalizeBaseChar(a);
  const nb = normalizeBaseChar(b);
  if (na === nb) return undefined;
  for (const [c1, c2, label] of PHONOLOGICAL_PAIR_MAP) {
    if ((na === c1 && nb === c2) || (na === c2 && nb === c1)) {
      return label;
    }
  }
  return undefined;
}

export function getVisualDotGroupLabel(a: string, b: string): string | undefined {
  const na = normalizeBaseChar(a);
  const nb = normalizeBaseChar(b);
  if (na === nb) return undefined;
  for (const group of VISUAL_DOT_GROUPS) {
    if (group.chars.includes(na) && group.chars.includes(nb)) {
      return group.label;
    }
  }
  return undefined;
}

function getShortVowelCode(marks: string): string | null {
  for (const ch of marks) {
    if (SHORT_VOWELS.has(ch) || ch === SUKUN) return ch;
  }
  return null;
}

export function describeMarkAr(mark: string | null, hasShadda = false): string {
  const base =
    mark === '\u064E'
      ? 'الفتحة'
      : mark === '\u064F'
        ? 'الضمة'
        : mark === '\u0650'
          ? 'الكسرة'
          : mark === '\u064B'
            ? 'تنوين الفتح'
            : mark === '\u064C'
              ? 'تنوين الضم'
              : mark === '\u064D'
                ? 'تنوين الكسر'
                : mark === SUKUN
                  ? 'السكون'
                  : 'بدون حركة';
  return hasShadda ? `${base} + شدّة` : base;
}

/**
 * Compares letter skeletons with Optimal String Alignment (Damerau-Levenshtein
 * supporting adjacent transpositions like النَّبَاتَاتُ <-> البناتات) AND compares
 * internal short vowels/shadda vs final-letter case/pausal stop.
 */
export function compareArabicWords(expectedRaw: string, observedRaw: string): WordComparisonResult {
  const expectedClean = cleanArabicToken(expectedRaw);
  const observedClean = cleanArabicToken(observedRaw);
  const exp = normalizeForMatching(expectedClean);
  const obs = normalizeForMatching(observedClean);

  const m = exp.length;
  const n = obs.length;
  const dp: number[][] = Array.from({ length: m + 1 }, () => Array(n + 1).fill(0));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = exp[i - 1] === obs[j - 1] ? 0 : 1;
      let best = Math.min(
        dp[i - 1][j] + 1,
        dp[i][j - 1] + 1,
        dp[i - 1][j - 1] + cost
      );
      if (
        i > 1 &&
        j > 1 &&
        exp[i - 1] === obs[j - 2] &&
        exp[i - 2] === obs[j - 1] &&
        exp[i - 1] !== exp[i - 2]
      ) {
        best = Math.min(best, dp[i - 2][j - 2] + 1);
      }
      dp[i][j] = best;
    }
  }

  const letterDiffs: LetterSubstitutionDetail[] = [];
  const transpositions: LetterTranspositionDetail[] = [];
  const deletedChars: string[] = [];
  const insertedChars: string[] = [];
  let vowelLengthMismatch = false;

  let i = m;
  let j = n;
  while (i > 0 || j > 0) {
    if (
      i > 1 &&
      j > 1 &&
      exp[i - 1] === obs[j - 2] &&
      exp[i - 2] === obs[j - 1] &&
      exp[i - 1] !== exp[i - 2] &&
      dp[i][j] === dp[i - 2][j - 2] + 1
    ) {
      transpositions.unshift({
        expectedPair: exp.slice(i - 2, i),
        observedPair: obs.slice(j - 2, j),
        position: i - 2,
      });
      i -= 2;
      j -= 2;
      continue;
    }

    if (i > 0 && j > 0) {
      const cost = exp[i - 1] === obs[j - 1] ? 0 : 1;
      if (dp[i][j] === dp[i - 1][j - 1] + cost) {
        if (cost === 1) {
          const expectedChar = exp[i - 1];
          const observedChar = obs[j - 1];
          letterDiffs.unshift({
            expectedChar,
            observedChar,
            phonologicalPairLabel: getPhonologicalPairLabel(expectedChar, observedChar),
            visualDotGroupLabel: getVisualDotGroupLabel(expectedChar, observedChar),
          });
        }
        i--;
        j--;
        continue;
      }
    }

    if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      const deleted = exp[i - 1];
      deletedChars.unshift(deleted);
      if ('اوي'.includes(deleted) && i > 1) vowelLengthMismatch = true;
      i--;
    } else if (j > 0) {
      const inserted = obs[j - 1];
      insertedChars.unshift(inserted);
      if ('اوي'.includes(inserted) && j > 1) vowelLengthMismatch = true;
      j--;
    }
  }

  const editDistance = dp[m][n];
  const maxLen = Math.max(m, n, 1);
  const similarity = Math.max(0, 1 - editDistance / maxLen);

  // Compare short vowels & shadda across matching base positions (handling optional silent tanween-alif folding)
  const rawExpUnits = parseArabicLetterUnits(expectedClean);
  const rawObsUnits = parseArabicLetterUnits(observedClean);
  const foldSilentTanweenAlif = (unitsList: LetterUnit[]): LetterUnit[] => {
    const out = unitsList.map((u) => ({ ...u }));
    if (out.length >= 2) {
      const last = out[out.length - 1];
      const prev = out[out.length - 2];
      if (last.baseChar === 'ا' && (prev.marks.includes('\u064B') || last.marks.includes('\u064B'))) {
        if (!prev.marks.includes('\u064B')) prev.marks += '\u064B';
        out.pop();
      }
    }
    return out;
  };
  const expUnits = foldSilentTanweenAlif(rawExpUnits);
  const obsUnits = foldSilentTanweenAlif(rawObsUnits);
  const expCoreSkeleton = expUnits.map((u) => normalizeBaseChar(u.baseChar)).join('');
  const obsCoreSkeleton = obsUnits.map((u) => normalizeBaseChar(u.baseChar)).join('');
  const hasExplicitMarksInObserved = hasArabicDiacritics(observedClean);
  const vowelDiffs: VowelDiffDetail[] = [];
  let validPausalStop = false;

  if (expCoreSkeleton === obsCoreSkeleton && hasExplicitMarksInObserved && expUnits.length === obsUnits.length && expUnits.length > 0) {
    for (let u = 0; u < expUnits.length; u++) {
      const isFinalLetter = u === expUnits.length - 1;
      // Ignore silent/optional alif-lam onset marks
      if (u === 0 && normalizeBaseChar(expUnits[u].baseChar) === 'ا' && expUnits[1]?.baseChar === 'ل') {
        continue;
      }
      const expVowel = getShortVowelCode(expUnits[u].marks);
      const obsVowel = getShortVowelCode(obsUnits[u].marks);
      const expShadda = expUnits[u].marks.includes(SHADDA);
      const obsShadda = obsUnits[u].marks.includes(SHADDA);
      const shaddaMismatch = expShadda !== obsShadda && (!isFinalLetter || expShadda || obsShadda);

      if (isFinalLetter) {
        // Arabic pausal reading allows stopping with sukun or unmarked final consonant
        if (expVowel && (obsVowel === SUKUN || obsVowel === null) && !shaddaMismatch) {
          if (obsVowel === SUKUN || expVowel !== SUKUN) {
            validPausalStop = true;
          }
          continue;
        }
        if (expVowel && obsVowel && expVowel !== obsVowel) {
          vowelDiffs.push({
            baseChar: expUnits[u].baseChar,
            position: u,
            isFinalLetter: true,
            expectedMarkLabel: describeMarkAr(expVowel, expShadda),
            observedMarkLabel: describeMarkAr(obsVowel, obsShadda),
            shaddaMismatch,
          });
        } else if (shaddaMismatch) {
          vowelDiffs.push({
            baseChar: expUnits[u].baseChar,
            position: u,
            isFinalLetter: true,
            expectedMarkLabel: describeMarkAr(expVowel, expShadda),
            observedMarkLabel: describeMarkAr(obsVowel, obsShadda),
            shaddaMismatch: true,
          });
        }
        continue;
      }

      // Internal positions: only flag explicit vowel conflicts or clear shadda drop/addition
      if ((expVowel && obsVowel && expVowel !== obsVowel) || shaddaMismatch) {
        vowelDiffs.push({
          baseChar: expUnits[u].baseChar,
          position: u,
          isFinalLetter: false,
          expectedMarkLabel: describeMarkAr(expVowel, expShadda),
          observedMarkLabel: describeMarkAr(obsVowel, obsShadda),
          shaddaMismatch,
        });
      }
    }
  }

  const internalDiacriticMismatch = vowelDiffs.some((d) => !d.isFinalLetter);
  const finalCaseMismatch = vowelDiffs.some((d) => d.isFinalLetter);
  const diacriticMismatch = vowelDiffs.length > 0;

  return {
    normalizedExpected: exp,
    normalizedObserved: obs,
    exactBaseMatch: exp === obs,
    exactFullMatch: expectedClean.normalize('NFC') === observedClean.normalize('NFC'),
    editDistance,
    similarity,
    letterDiffs,
    transpositions,
    deletedChars,
    insertedChars,
    vowelDiffs,
    vowelLengthMismatch,
    diacriticMismatch,
    internalDiacriticMismatch,
    finalCaseMismatch,
    validPausalStop,
  };
}

/** Rule-based Arabic orthographic syllable splitter handling الـ الشمسية/القمرية, sukun, shadda, and long vowels. */
export function splitArabicSyllables(word: string): string[] {
  const units = parseArabicLetterUnits(word);
  if (units.length <= 1) return units.length ? [units[0].baseChar + units[0].marks] : [];

  // Expand shadda into geminate consonant cluster for pedagogic syllable segmentation
  const expanded: Array<{ base: string; marks: string }> = [];
  for (const unit of units) {
    if (unit.marks.includes(SHADDA)) {
      const remainingMarks = unit.marks.replace(SHADDA, '');
      expanded.push({ base: unit.baseChar, marks: SUKUN });
      expanded.push({ base: unit.baseChar, marks: remainingMarks });
    } else {
      expanded.push({ base: unit.baseChar, marks: unit.marks });
    }
  }

  const syllables: string[] = [];
  let idx = 0;
  while (idx < expanded.length) {
    // Handle definite article الـ (lunar الْ or solar الصْ / النْ) in one closed syllable
    if (
      idx === 0 &&
      normalizeBaseChar(expanded[0].base) === 'ا' &&
      expanded.length >= 3 &&
      expanded[1].base === 'ل' &&
      ![...expanded[1].marks].some((m) => SHORT_VOWELS.has(m))
    ) {
      if (expanded[2].marks.includes(SUKUN) && expanded[2].base !== 'ل') {
        syllables.push(expanded[0].base + expanded[0].marks + 'ل' + expanded[2].base + expanded[2].marks);
        idx = 3;
        continue;
      }
      syllables.push(expanded[0].base + expanded[0].marks + 'ل' + (expanded[1].marks || SUKUN));
      idx = 2;
      continue;
    }

    let chunk = expanded[idx].base + expanded[idx].marks;
    idx++;

    // Attach following sukun coda or unvoweled long vowel letter (مدّ: ا و ي ى)
    if (idx < expanded.length) {
      const next = expanded[idx];
      const isSukunCoda = next.marks.includes(SUKUN);
      const isLongVowel =
        'اويى'.includes(next.base) &&
        !next.marks.includes(SUKUN) &&
        ![...next.marks].some((mark) => SHORT_VOWELS.has(mark));

      if (isSukunCoda || isLongVowel) {
        chunk += next.base + next.marks;
        idx++;
        if (
          isLongVowel &&
          idx < expanded.length &&
          (expanded[idx].marks.includes(SUKUN) || (idx === expanded.length - 1 && !expanded[idx].marks))
        ) {
          chunk += expanded[idx].base + expanded[idx].marks;
          idx++;
        }
      } else if (idx === expanded.length - 1 && ![...next.marks].some((m) => SHORT_VOWELS.has(m))) {
        chunk += next.base + next.marks;
        idx++;
      }
    }
    syllables.push(chunk);
  }

  return syllables;
}

/**
 * Aligns non-linear root radicals (e.g. ف-ت-ح inside تَتَفَتَّحُ or خ-ر-ج inside وَيَسْتَخْرِجُ)
 * onto base letter indices in the surface word, respecting derivational prefixes vs tense markers.
 */
export function locateInterleavedRootIndices(
  word: string,
  rootRadicals: string[],
  prefixes: string[] = [],
  suffixes: string[] = []
): number[] {
  const units = parseArabicLetterUnits(word);
  if (units.length === 0 || rootRadicals.length === 0) return [];

  const prefixLen = prefixes.reduce(
    (sum, p) => sum + parseArabicLetterUnits(p.replace(/\([^)]*\)/g, '')).length,
    0
  );
  const suffixLen = suffixes.reduce(
    (sum, s) => sum + parseArabicLetterUnits(s.replace(/\([^)]*\)/g, '')).length,
    0
  );
  const searchStart = Math.min(prefixLen, Math.max(0, units.length - 1));
  const searchEnd = Math.max(searchStart, units.length - suffixLen);

  const matchInRange = (start: number, end: number): number[] => {
    const matched: number[] = [];
    let cursor = start;
    for (const rawRad of rootRadicals) {
      const target = normalizeBaseChar(stripDiacritics(rawRad).trim());
      if (!target) continue;
      let found = -1;
      for (let i = cursor; i < end; i++) {
        if (normalizeBaseChar(units[i].baseChar) === target) {
          found = i;
          break;
        }
      }
      if (found >= 0) {
        matched.push(found);
        cursor = found + 1;
      }
    }
    return matched;
  };

  const stemMatch = matchInRange(searchStart, searchEnd);
  if (stemMatch.length === rootRadicals.length) return stemMatch;

  const fullMatch = matchInRange(0, units.length);
  return fullMatch.length > stemMatch.length ? fullMatch : stemMatch;
}
