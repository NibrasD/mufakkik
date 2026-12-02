import { cleanArabicToken, normalizeForMatching } from './arabicLinguistics';
import type { RasdAnalysisResult } from './rasdAligner';
import {
  decideDiacriticPolicy,
  lookupMorphologyEntry,
  type DiacriticModeTrialMetrics,
  type DiacriticPolicyDecision,
  type HomeDialectId,
  type MorphologicalWordEntry,
} from './mishkahMorphology';

export type EvidenceTier =
  | 'asr_hypothesis'
  | 'acoustic_phoneme_gop'
  | 'independent_or_repeated';

export interface VisualProbeItem {
  id: string;
  probeKind: 'dot_letter' | 'crowding_word';
  spacingCondition: 'standard' | 'wide';
  groupLabel: string;
  promptAr: string;
  target: string;
  options: string[];
  contextWord?: string;
}

export interface VisualVerificationOutcome {
  completed: boolean;
  spacingModeTested: 'standard' | 'wide' | 'ab_comparison';
  totalItems: number;
  correctCount: number;
  dotTotalCount: number;
  dotCorrectCount: number;
  standardTotalCount: number;
  standardCorrectCount: number;
  standardAvgMs: number;
  wideTotalCount: number;
  wideCorrectCount: number;
  wideAvgMs: number;
  avgReactionMs: number;
  sufficientTrials: boolean;
  confusedTargets: string[];
  visualConfusionVerified: boolean;
  crowdingSuspected: boolean;
  summaryAr: string;
}

export interface EvidenceStatement {
  id: string;
  dimension: 'phonological' | 'morphological' | 'visual' | 'fluency' | 'asr_quality' | 'diglossia' | 'omission_transposition';
  status: 'confirmed' | 'unconfirmed' | 'needs_visual_check';
  evidenceTier: EvidenceTier;
  confidence: number;
  titleAr: string;
  detailAr: string;
}

export interface TransferCheckItem {
  id: string;
  promptAr: string;
  audioWord: string;
  options: Array<{ text: string; isCorrect: boolean }>;
}

export interface TraceabilityChain {
  recordedEvidenceAr: string;
  evidenceTier: EvidenceTier;
  evidenceTierLabelAr: string;
  targetSkillAr: string;
  interventionSummaryAr: string;
  transferVerificationPromptAr: string;
  untrainedTransferItems: TransferCheckItem[];
}

export interface MicroDrillItem {
  id: string;
  modality: 'morphological' | 'phonological' | 'transposition' | 'omission' | 'visual';
  promptAr: string;
  targetWord: string;
  listenPairAr?: [string, string];
  rationaleAr: string;
  options: Array<{ text: string; isCorrect: boolean }>;
  traceability: TraceabilityChain;
}

export interface DiglossiaMeaningProbe {
  id: string;
  word: string;
  promptAr: string;
  options: Array<{ text: string; isCorrect: boolean }>;
}

export interface DiglossiaAnalysisProfile {
  homeDialect: HomeDialectId;
  homeDialectLabelAr: string;
  sharedEverydayWords: string[];
  formalAcademicWords: string[];
  phoneticMorphGapWords: Array<{ word: string; hintAr: string }>;
  meaningProbes: DiglossiaMeaningProbe[];
  measuredNoteAr: string;
}

export interface MufakkikSynthesisReport {
  diacriticDecision: DiacriticPolicyDecision;
  confirmedObservations: EvidenceStatement[];
  unconfirmedHypotheses: EvidenceStatement[];
  visualProbes: VisualProbeItem[];
  microDrills: MicroDrillItem[];
  priorityWords: string[];
  diglossiaProfile: DiglossiaAnalysisProfile;
}

const DIALECT_LABELS: Record<HomeDialectId, string> = {
  gulf: 'اللهجة الخليجية / الجزيرة',
  levantine: 'اللهجة الشامية',
  egyptian: 'اللهجة المصرية',
  maghrebi: 'اللهجة المغاربية',
  general: 'متنوعة / غير محددة',
};

const SIMILAR_VISUAL_DISTRACTORS: Record<string, { label: string; distractors: string[] }> = {
  'ب': { label: 'تمييز النقاط (ب / ت / ث / ن)', distractors: ['ت', 'ث', 'ن'] },
  'ت': { label: 'تمييز النقاط (ت / ث / ب / ن)', distractors: ['ث', 'ب', 'ن'] },
  'ث': { label: 'تمييز النقاط (ث / ت / ن / ب)', distractors: ['ت', 'ن', 'ب'] },
  'ن': { label: 'تمييز النقاط (ن / ب / ت / ث)', distractors: ['ب', 'ت', 'ث'] },
  'ج': { label: 'تمييز النقاط (ج / ح / خ)', distractors: ['ح', 'خ', 'ع'] },
  'ح': { label: 'تمييز النقاط (ح / ج / خ)', distractors: ['ج', 'خ', 'ه'] },
  'خ': { label: 'تمييز النقاط (خ / ح / ج)', distractors: ['ح', 'ج', 'غ'] },
  'د': { label: 'تمييز النقاط (د / ذ / ر)', distractors: ['ذ', 'ر', 'ز'] },
  'ذ': { label: 'تمييز النقاط (ذ / د / ز)', distractors: ['د', 'ز', 'ر'] },
  'ر': { label: 'تمييز النقاط (ر / ز / د)', distractors: ['ز', 'د', 'ذ'] },
  'ز': { label: 'تمييز النقاط (ز / ر / ذ)', distractors: ['ر', 'ذ', 'ن'] },
  'س': { label: 'تمييز النقاط (س / ش / ص)', distractors: ['ش', 'ص', 'ث'] },
  'ش': { label: 'تمييز النقاط (ش / س / ث)', distractors: ['س', 'ث', 'ص'] },
  'ص': { label: 'تمييز النقاط (ص / ض / ط)', distractors: ['ض', 'ط', 'س'] },
  'ض': { label: 'تمييز النقاط (ض / ص / ظ)', distractors: ['ص', 'ظ', 'ط'] },
  'ف': { label: 'تمييز النقاط (ف / ق / ن)', distractors: ['ق', 'ن', 'و'] },
  'ق': { label: 'تمييز النقاط (ق / ف / ك)', distractors: ['ف', 'ن', 'ك'] },
};

const TIER_LABELS: Record<EvidenceTier, string> = {
  asr_hypothesis: 'فرضية تعرف آلي (تتطلب تحققًا إضافيًا)',
  acoustic_phoneme_gop: 'دليل صوتي مؤكد بطبقة الفونيمات المستقلة (CTC/GOP)',
  independent_or_repeated: 'دليل مؤكد بمهمة مستقلة أو نمط متكرر',
};

const UNTRAINED_PHONOLOGICAL_TRANSFER: Array<{
  matchRegex: RegExp;
  pairTitle: string;
  drillWordPair: [string, string];
  transfers: TransferCheckItem[];
}> = [
  {
    matchRegex: /ص|س/,
    pairTitle: 'التمييز السمعي بين الصوت المفخّم والمرقّق (ص / س)',
    drillWordPair: ['صَنَعَ', 'سَمِعَ'],
    transfers: [
      {
        id: 'tr-sad-sin-1',
        promptAr: 'كلمة جديدة (غير متدرَّب عليها): استمع واختر «صَابِر» بالصاد المفخّمة:',
        audioWord: 'صَابِر',
        options: [
          { text: 'صَابِر', isCorrect: true },
          { text: 'سَابِر', isCorrect: false },
          { text: 'ثَابِر', isCorrect: false },
        ],
      },
      {
        id: 'tr-sad-sin-2',
        promptAr: 'كلمة ثانية: اختر «قَفَصٌ» بالصاد لا السين:',
        audioWord: 'قَفَصٌ',
        options: [
          { text: 'قَفَصٌ', isCorrect: true },
          { text: 'قَفَسٌ', isCorrect: false },
        ],
      },
    ],
  },
  {
    matchRegex: /ث \/ س/,
    pairTitle: 'التمييز السمعي بين الحرف بين-الأسناني والصفيري (ث / س)',
    drillWordPair: ['ثَبَتَ', 'سَبَقَ'],
    transfers: [
      {
        id: 'tr-tha-sin-1',
        promptAr: 'كلمة جديدة (غير متدرَّب عليها): استمع واختر «ثَوْبٌ» بالثاء لا السين:',
        audioWord: 'ثَوْبٌ',
        options: [
          { text: 'ثَوْبٌ', isCorrect: true },
          { text: 'سَوْبٌ', isCorrect: false },
          { text: 'تَوْبٌ', isCorrect: false },
        ],
      },
    ],
  },
  {
    matchRegex: /ث \/ ت/,
    pairTitle: 'التمييز السمعي بين الحرف بين-الأسناني والانفجاري (ث / ت)',
    drillWordPair: ['ثَبَتَ', 'تَبِعَ'],
    transfers: [
      {
        id: 'tr-tha-ta-1',
        promptAr: 'كلمة جديدة (غير متدرَّب عليها): استمع واختر «ثَمَرٌ» بالثاء لا التاء:',
        audioWord: 'ثَمَرٌ',
        options: [
          { text: 'ثَمَرٌ', isCorrect: true },
          { text: 'تَمَرٌ', isCorrect: false },
          { text: 'سَمَرٌ', isCorrect: false },
        ],
      },
    ],
  },
  {
    matchRegex: /ط|ت/,
    pairTitle: 'التمييز السمعي بين المفخّم والمرقّق (ط / ت)',
    drillWordPair: ['طَارَ', 'تَابَ'],
    transfers: [
      {
        id: 'tr-ta-taa-1',
        promptAr: 'كلمة جديدة: اختر «طِينٌ» بالطاء المفخّمة لا التاء:',
        audioWord: 'طِينٌ',
        options: [
          { text: 'طِينٌ', isCorrect: true },
          { text: 'تِينٌ', isCorrect: false },
        ],
      },
    ],
  },
  {
    matchRegex: /ق|ك/,
    pairTitle: 'التمييز السمعي بين اللهوي والطبقي (ق / ك)',
    drillWordPair: ['قَلْبٌ', 'كَلْبٌ'],
    transfers: [
      {
        id: 'tr-qaf-kaf-1',
        promptAr: 'كلمة جديدة: اختر «قَرِيبٌ» بالقاف لا الكاف:',
        audioWord: 'قَرِيبٌ',
        options: [
          { text: 'قَرِيبٌ', isCorrect: true },
          { text: 'كَرِيبٌ', isCorrect: false },
        ],
      },
    ],
  },
];

function buildVisualVerificationBattery(rasd: RasdAnalysisResult): VisualProbeItem[] {
  const probes: VisualProbeItem[] = [];
  const seenDotTargets = new Set<string>();
  const wordsList = Array.isArray(rasd?.words) ? rasd.words : [];

  const dotCandidates = wordsList.flatMap((w) =>
    (w.letterDiffs ?? [])
      .filter((d) => Boolean(d.visualDotGroupLabel))
      .map((d) => ({ char: d.expectedChar, contextWord: cleanArabicToken(w.expectedWord) }))
  );

  // Block A: 6 distinct letter/dot discrimination trials across confusable dot groups
  const baseChars = ['ب', 'ت', 'ث', 'ن', 'ج', 'د', 'س', 'ف'];
  for (const cand of [...dotCandidates, ...baseChars.map((c) => ({ char: c, contextWord: undefined }))]) {
    if (probes.filter((p) => p.probeKind === 'dot_letter').length >= 6) break;
    if (seenDotTargets.has(cand.char)) continue;
    const spec = SIMILAR_VISUAL_DISTRACTORS[cand.char];
    if (!spec) continue;
    seenDotTargets.add(cand.char);
    probes.push({
      id: `vprobe-dot-${cand.char}-${probes.length}`,
      probeKind: 'dot_letter',
      spacingCondition: 'standard',
      groupLabel: spec.label,
      promptAr: `اختر الحرف المطابق لـ (${cand.char}) دون تشتّت بموضع النقاط:`,
      target: cand.char,
      options: [cand.char, ...spec.distractors.slice(0, 2)],
      contextWord: cand.contextWord,
    });
  }

  // Block B: 6 paired crowded-word comparison items (3 standard vs 3 wide spacing — Alabdulkader et al., 2021)
  const crowdingPairs: Array<{ target: string; distractors: string[]; groupLabel: string }> = [
    {
      target: 'نَبَاتَات',
      distractors: ['بَنَاتَات', 'تَبَاتَات'],
      groupLabel: 'مقارنة التزاحم البصري: الحروف المتشابهة رسمًا (ن/ب/ت)',
    },
    {
      target: 'يَسْتَخْرِجُ',
      distractors: ['يَسْتَخْرِحُ', 'يَشْتَخْرِجُ'],
      groupLabel: 'مقارنة التزاحم البصري: كثافة الكلمة الطويلة (ح/ج، س/ش)',
    },
    {
      target: 'الْبَسَاتِين',
      distractors: ['الْبَثَاتِين', 'الْبَسَانِين'],
      groupLabel: 'مقارنة التزاحم البصري: تتابع الأسنان والنقاط (ب/س/ت/ن)',
    },
  ];

  crowdingPairs.forEach((pair, idx) => {
    probes.push({
      id: `vprobe-crowd-std-${idx}`,
      probeKind: 'crowding_word',
      spacingCondition: 'standard',
      groupLabel: `${pair.groupLabel} — تباعد قياسي`,
      promptAr: `في الخط القياسي المتقارب: طابِق الكلمة المستهدفة:`,
      target: pair.target,
      options: [pair.target, ...pair.distractors],
    });
    probes.push({
      id: `vprobe-crowd-wide-${idx}`,
      probeKind: 'crowding_word',
      spacingCondition: 'wide',
      groupLabel: `${pair.groupLabel} — تباعد موسّع وحجم أوضح`,
      promptAr: `في الوضع الموسّع ذي التباعد الأكبر: طابِق الكلمة المستهدفة:`,
      target: pair.target,
      options: [pair.target, ...pair.distractors],
    });
  });

  return probes;
}

/**
 * Synthesizes multi-layer Mufakkik evidence strictly respecting scientific guardrails:
 * 1) Never infer visual crowding/confusion from speech alone.
 * 2) Classify morphological complexity via real derivational/inflectional structure (not length >= 6).
 * 3) Separate shared everyday vocabulary from formal/academic words in diglossia.
 * 4) Bind every recommended drill to an explicit 4-link Evidence-to-Intervention Traceability chain.
 */
export function synthesizeMufakkikEvidence(
  rasd: RasdAnalysisResult,
  visualOutcome?: VisualVerificationOutcome | null,
  extraMorphMap?: Record<string, MorphologicalWordEntry>,
  options?: {
    homeDialect?: HomeDialectId;
    diacriticTrials?: DiacriticModeTrialMetrics[];
    diglossiaComprehensionScore?: { answered: number; correct: number } | null;
  }
): MufakkikSynthesisReport {
  const confirmedObservations: EvidenceStatement[] = [];
  const unconfirmedHypotheses: EvidenceStatement[] = [];
  const homeDialect = options?.homeDialect ?? 'general';

  const baseTier: EvidenceTier = rasd.hasPhoneticAcousticLayer ? 'acoustic_phoneme_gop' : 'asr_hypothesis';
  const safeWords = Array.isArray(rasd?.words) ? rasd.words : [];

  // 1. Phonological substitution evidence
  const phonoHits = safeWords.flatMap((w) =>
    (w.letterDiffs ?? [])
      .filter((d) => Boolean(d.phonologicalPairLabel))
      .map((d) => ({
        word: w.expectedWord,
        observedWord: w.observedWord || '',
        pair: d.phonologicalPairLabel!,
        expectedChar: d.expectedChar,
        observedChar: d.observedChar,
        conf: w.asrConfidence,
        acousticVerified: Boolean(w.acousticLayerVerified),
      }))
  );

  if (phonoHits.length > 0) {
    const pairs = [...new Set(phonoHits.map((h) => h.pair))].join('، ');
    confirmedObservations.push({
      id: 'ev-phono',
      dimension: 'phonological',
      status: rasd.hasPhoneticAcousticLayer ? 'confirmed' : 'unconfirmed',
      evidenceTier: baseTier,
      confidence: Number((phonoHits.reduce((s, h) => s + h.conf, 0) / phonoHits.length).toFixed(2)),
      titleAr: 'استبدال صوتي محتمل في المخارج المتقاربة',
      detailAr: `رُصدت اختلافات في: ${pairs} ضمن الكلمات (${[...new Set(phonoHits.map((h) => h.word))].join('، ')}).`,
    });
  }

  // 2. Structural Omission & Phoneme/Letter Transposition (kept STRICTLY separate from substitutions!)
  const transHits = safeWords.filter((w) => w.kind === 'transposition' || (w.transpositions?.length ?? 0) > 0);
  if (transHits.length > 0) {
    confirmedObservations.push({
      id: 'ev-transposition',
      dimension: 'omission_transposition',
      status: 'confirmed',
      evidenceTier: baseTier,
      confidence: Number((transHits.reduce((s, w) => s + w.asrConfidence, 0) / transHits.length).toFixed(2)),
      titleAr: `تبديل ترتيب الأصوات أو الحروف (${transHits.length})`,
      detailAr: transHits
        .map((w) => `«${w.expectedWord}» <- «${w.observedWord}» (${(w.transpositions ?? []).map((t) => `${t.expectedPair}<>${t.observedPair}`).join('، ')})`)
        .join(' · '),
    });
  }

  const omissionHits = safeWords.filter((w) => w.kind === 'omission');
  if (omissionHits.length > 0) {
    confirmedObservations.push({
      id: 'ev-omission',
      dimension: 'omission_transposition',
      status: 'confirmed',
      evidenceTier: baseTier,
      confidence: Number((omissionHits.reduce((s, w) => s + w.asrConfidence, 0) / omissionHits.length).toFixed(2)),
      titleAr: `حذف أو إسقاط حرف أو سابقة أو كلمة (${omissionHits.length})`,
      detailAr: omissionHits
        .map((w) => `«${w.expectedWord}»${w.observedWord ? ` <- «${w.observedWord}» (${w.reasoningAr})` : ' (كلمة مسقطة)'}`)
        .join(' · '),
    });
  }

  // 3. STRICT separation of audio dot-pair substitutions vs independent visual verification
  const dotDiffHits = safeWords.flatMap((w) =>
    (w.letterDiffs ?? [])
      .filter((d) => Boolean(d.visualDotGroupLabel))
      .map((d) => ({
        word: w.expectedWord,
        expectedChar: d.expectedChar,
        observedChar: d.observedChar,
        group: d.visualDotGroupLabel!,
      }))
  );

  const visualProbes = buildVisualVerificationBattery(rasd);

  if (visualOutcome?.completed) {
    if (!visualOutcome.sufficientTrials) {
      unconfirmedHypotheses.push({
        id: 'hyp-visual-insufficient',
        dimension: 'visual',
        status: 'needs_visual_check',
        evidenceTier: 'asr_hypothesis',
        confidence: 0.35,
        titleAr: 'عدد المحاولات البصرية غير كافٍ للحكم العلمي',
        detailAr: `أُجريت (${visualOutcome.totalItems}) محاولات فقط. إثبات الخلط البصري أو التزاحم يتطلب إتمام البطارية المستقلة كاملة ومقارنة التباعد القياسي بالموسّع.`,
      });
    } else if (visualOutcome.visualConfusionVerified || visualOutcome.crowdingSuspected) {
      confirmedObservations.push({
        id: 'ev-visual-confirmed',
        dimension: 'visual',
        status: 'confirmed',
        evidenceTier: 'independent_or_repeated',
        confidence: 0.9,
        titleAr: visualOutcome.crowdingSuspected
          ? 'دليل بصري مستقل: تحسّن الأداء مع التباعد الموسّع وتقليل التزاحم'
          : 'دليل بصري مستقل على صعوبة تمييز الحروف المنقوطة',
        detailAr: visualOutcome.summaryAr,
      });
    } else {
      confirmedObservations.push({
        id: 'ev-visual-clear',
        dimension: 'visual',
        status: 'confirmed',
        evidenceTier: 'independent_or_repeated',
        confidence: 0.92,
        titleAr: 'سلامة التمييز البصري واستبعاد التزاحم في المهمة المستقلة',
        detailAr: visualOutcome.summaryAr,
      });
    }
  } else if (dotDiffHits.length > 0) {
    unconfirmedHypotheses.push({
      id: 'hyp-visual-pending',
      dimension: 'visual',
      status: 'needs_visual_check',
      evidenceTier: 'asr_hypothesis',
      confidence: 0.4,
      titleAr: 'اشتباه بصري غير مثبَت: الصوت وحده لا يكفي لإثبات التباس بصري',
      detailAr: `أشار النطق إلى استبدال قد يتقاطع مع حروف متقاربة نقطيًا (${dotDiffHits.map((h) => `${h.expectedChar}/${h.observedChar}`).join('، ')}). القاعدة العلمية لا تسمح باستنتاج قصور بصري من الصوت؛ أكمل مهمة التحقّق البصري المستقلة (١٢ بندًا مع مقارنة التباعد).`,
    });
  }

  // 4. Genuine Structural Morphological Complexity (no char >= 6 heuristic!)
  const complexMorphEntries = rasd.words
    .map((aligned) => ({ aligned, entry: lookupMorphologyEntry(aligned.expectedWord, extraMorphMap) }))
    .filter(
      ({ aligned, entry }) =>
        entry.isMorphologicallyComplex &&
        (aligned.kind === 'phonetic_substitution' ||
          aligned.kind === 'omission' ||
          aligned.kind === 'transposition' ||
          aligned.isHesitation)
    );

  if (complexMorphEntries.length > 0) {
    confirmedObservations.push({
      id: 'ev-morph',
      dimension: 'morphological',
      status: 'confirmed',
      evidenceTier: baseTier,
      confidence: 0.85,
      titleAr: 'صعوبة في البنية الصرفية المركّبة والأفعال المزيدة/الجذور الرباعية',
      detailAr: `تعثّر أو حذف في كلمات ذات بنية صرفية متعددة الطبقات (زوائد + جذر/وزن مزيد): (${complexMorphEntries.map((x) => `${x.aligned.expectedWord} [${x.entry.wazn}]`).join('، ')}) — لا يُحكم بالصرف على مجرد طول الأحرف وحده (Saiegh-Haddad & Taha, 2017).`,
    });
  }

  // 5. ASR Uncertainty & Single-Sample Epistemic Guardrail
  if (rasd.uncertainCount > 0) {
    unconfirmedHypotheses.push({
      id: 'hyp-asr-uncertain',
      dimension: 'asr_quality',
      status: 'unconfirmed',
      evidenceTier: 'asr_hypothesis',
      confidence: 0.3,
      titleAr: `اختلاف غير محسوم في التعرف الآلي (${rasd.uncertainCount})`,
      detailAr: `لم تُحتسب (${rasd.words.filter((w) => w.kind === 'uncertain_asr').map((w) => w.expectedWord).join('، ')}) أخطاءً من الطفل؛ قد تعود لقصور نموذج الصوت نفسه أو الضوضاء.`,
    });
  }

  if (!rasd.hasPhoneticAcousticLayer) {
    unconfirmedHypotheses.push({
      id: 'hyp-no-phoneme-layer',
      dimension: 'asr_quality',
      status: 'unconfirmed',
      evidenceTier: 'asr_hypothesis',
      confidence: 0.4,
      titleAr: 'حدود عينة بدون طبقة فونيمات صوتية',
      detailAr: rasd.acousticModelDisclosureAr,
    });
  }

  unconfirmedHypotheses.push({
    id: 'hyp-no-single-sample-diagnosis',
    dimension: 'fluency',
    status: 'unconfirmed',
    evidenceTier: 'asr_hypothesis',
    confidence: 0.5,
    titleAr: 'منع الجزم التشخيصي من جلسة قراءة واحدة',
    detailAr: 'كل اختلاف في التعرف الآلي لا يُجزم أنه خطأ الطفل الدائم ولا يثبت عسر القراءة؛ المخرجات مؤشرات استكشافية للتدريب والقياس البعدي المتكرر.',
  });

  // 6. 3-Tier Diglossia & Meaning Comprehension Profile (deduplicated & non-particle-inflated!)
  const seenShared = new Set<string>();
  const seenFormal = new Set<string>();
  const seenGap = new Map<string, string>();
  const meaningProbes: DiglossiaMeaningProbe[] = [];
  const seenProbes = new Set<string>();

  for (const w of rasd.words) {
    const entry = lookupMorphologyEntry(w.expectedWord, extraMorphMap);
    const cleanWord = entry.word;
    const normKey = normalizeForMatching(cleanWord);
    if (!normKey) continue;

    if (entry.diglossiaTier === 'shared_everyday') {
      seenShared.add(cleanWord);
    } else if (entry.diglossiaTier === 'formal_academic') {
      seenFormal.add(cleanWord);
    } else if (entry.diglossiaTier === 'phonetic_morph_gap') {
      seenGap.set(cleanWord, entry.colloquialBridgeHint || 'تباين صوتي/صرفي عن المحكية');
    }

    if (entry.contextQuestionAr && !seenProbes.has(normKey) && meaningProbes.length < 3) {
      seenProbes.add(normKey);
      meaningProbes.push({
        id: `dprobe-${normKey}`,
        word: cleanWord,
        promptAr: entry.contextQuestionAr.promptAr,
        options: [
          { text: entry.contextQuestionAr.correctMeaning, isCorrect: true },
          ...entry.contextQuestionAr.distractors.map((d) => ({ text: d, isCorrect: false })),
        ],
      });
    }
  }

  const sharedEverydayWords = [...seenShared];
  const formalAcademicWords = [...seenFormal];
  const phoneticMorphGapWords = [...seenGap.entries()].map(([word, hintAr]) => ({ word, hintAr }));

  let measuredNoteAr = `ميز محرّك «مُفَكِّك» بين مفردات مشتركة ومألوفة يوميًا (${sharedEverydayWords.slice(0, 4).join('، ') || '—'}) ومفردات فصيحة/أكاديمية أقل تداولًا (${formalAcademicWords.join('، ') || 'لا توجد'}) وكلمات ذات مسافة صوتية/صرفية (${phoneticMorphGapWords.map((x) => x.word).join('، ') || 'لا توجد'}) نسبةً إلى «${DIALECT_LABELS[homeDialect]}» (Saiegh-Haddad, 2003).`;

  if (options?.diglossiaComprehensionScore && options.diglossiaComprehensionScore.answered > 0) {
    const { answered, correct } = options.diglossiaComprehensionScore;
    measuredNoteAr += ` نتيجة اختبار فهم المعنى السياقي: (${correct}/${answered}) إجابات صحيحة؛ ${
      correct === answered
        ? 'يدرك القارئ معاني المفردات الفصيحة جيدًا في السياق، ما يستبعد ضعف الحصيلة اللغوية كسبب رئيس.'
        : 'أظهر اختبار المعنى فجوة في استيعاب مفردات فصيحة داخل السياق؛ ينبغي ربط القراءة بشرح المعنى المنطوق.'
    }`;
  } else {
    measuredNoteAr += ' لا يُستنتج أثر الازدواجية من قائمة الكلمات وحدها دون إكمال اختبار فهم المعنى في السياق أدناه.';
  }

  const diglossiaProfile: DiglossiaAnalysisProfile = {
    homeDialect,
    homeDialectLabelAr: DIALECT_LABELS[homeDialect],
    sharedEverydayWords,
    formalAcademicWords,
    phoneticMorphGapWords,
    meaningProbes,
    measuredNoteAr,
  };

  // 7. Adaptive Diacritics Decision (Empirical A/B/C or Provisional Hypothesis)
  const diacriticDecision = decideDiacriticPolicy(
    rasd,
    Boolean(visualOutcome?.visualConfusionVerified || visualOutcome?.crowdingSuspected),
    options?.diacriticTrials
  );

  // 8. Build Traceable Micro-Drills with Evidence-to-Intervention Traceability Chain
  const priorityWords = rasd.words
    .filter((w) => ['phonetic_substitution', 'omission', 'transposition'].includes(w.kind) || w.isHesitation)
    .map((w) => w.expectedWord);

  const microDrills: MicroDrillItem[] = [];

  // A. Phonological contrast drill + transfer check
  if (phonoHits.length > 0) {
    const firstPhono = phonoHits[0];
    const template =
      UNTRAINED_PHONOLOGICAL_TRANSFER.find((t) => t.matchRegex.test(firstPhono.pair)) ||
      UNTRAINED_PHONOLOGICAL_TRANSFER.find((t) => t.matchRegex.test(firstPhono.expectedChar)) ||
      UNTRAINED_PHONOLOGICAL_TRANSFER[0];
    microDrills.push({
      id: 'drill-phono-traceable',
      modality: 'phonological',
      targetWord: firstPhono.word,
      listenPairAr: template.drillWordPair,
      promptAr: `استمع لمخرج الصوت ثم اختر الكلمة المطابقة للنص الأصلي لـ «${firstPhono.word}»:`,
      rationaleAr: template.pairTitle,
      options: [
        { text: cleanArabicToken(firstPhono.word), isCorrect: true },
        {
          text: firstPhono.observedWord || cleanArabicToken(firstPhono.word).replace(firstPhono.expectedChar, firstPhono.observedChar),
          isCorrect: false,
        },
      ],
      traceability: {
        recordedEvidenceAr: `استبدال صوتي محتمل (${firstPhono.expectedChar} <- ${firstPhono.observedChar}) في «${firstPhono.word}»${firstPhono.observedWord ? ` -> «${firstPhono.observedWord}»` : ''}`,
        evidenceTier: baseTier,
        evidenceTierLabelAr: TIER_LABELS[baseTier],
        targetSkillAr: template.pairTitle,
        interventionSummaryAr: `تدريب استماع ومقارنة صوتية ونطقية بين (${firstPhono.expectedChar} / ${firstPhono.observedChar}).`,
        transferVerificationPromptAr: 'تحقق الانتقال: اختبار الصوت المستهدف على كلمات جديدة لم يتدرّب عليها الطفل:',
        untrainedTransferItems: template.transfers,
      },
    });
  }

  // B. Morphological root-family drill + transfer check
  const morphTargetWord = complexMorphEntries[0]?.aligned.expectedWord || priorityWords[0] || rasd.referenceWords[0] || 'وَيَسْتَخْرِجُ';
  const morphEntry = lookupMorphologyEntry(morphTargetWord, extraMorphMap);
  const sibling = morphEntry.rootFamily[0] || morphEntry.word;
  const morphTier: EvidenceTier = rasd.hasPhoneticAcousticLayer ? 'acoustic_phoneme_gop' : 'asr_hypothesis';
  microDrills.push({
    id: 'drill-morph-traceable',
    modality: 'morphological',
    targetWord: morphTargetWord,
    promptAr: `تفكيك «${morphTargetWord}» (الوزن: ${morphEntry.wazn} · الجذر: ${morphEntry.root}). أيّ كلمة تشترك في الجذر نفسه؟`,
    rationaleAr: 'الوعي الصرفي للجذر غير الخطي والأوزان المزيدة (Saiegh-Haddad & Taha, 2017).',
    options: [
      { text: sibling, isCorrect: true },
      { text: morphEntry.root.includes('ك') ? 'مِفْتَاحٌ' : 'مَكْتَبَةٌ', isCorrect: false },
      { text: morphEntry.root.includes('س') ? 'طَارِقٌ' : 'سَمَكَةٌ', isCorrect: false },
    ],
    traceability: {
      recordedEvidenceAr:
        complexMorphEntries.length > 0
          ? `تعثّر أو حذف في كلمة ذات بنية صرفية مركّبة: «${morphTargetWord}» (${morphEntry.wazn})`
          : `فحص استكشافي للبنية الصرفية في «${morphTargetWord}»`,
      evidenceTier: morphTier,
      evidenceTierLabelAr: TIER_LABELS[morphTier],
      targetSkillAr: 'تحليل الجذر الثلاثي وعزله عن سوابق المضارعة وصيغ الزيادة (مثل تَفَعَّلَ واسْتَفْعَلَ)',
      interventionSummaryAr: 'تلوين الجذر داخل الوزن الصرفي والمطابقة مع عائلة الجذر.',
      transferVerificationPromptAr: 'تحقق الانتقال: تمييز الجذر في كلمة جديدة من وزن مشابه:',
      untrainedTransferItems: [
        {
          id: 'tr-morph-1',
          promptAr: 'كلمة جديدة: ما الجذر الثلاثي لكلمة «يَسْتَعْمِلُ»؟',
          audioWord: 'يَسْتَعْمِلُ',
          options: [
            { text: 'ع - م - ل', isCorrect: true },
            { text: 'س - ت - ع', isCorrect: false },
            { text: 'ي - س - ت', isCorrect: false },
          ],
        },
      ],
    },
  });

  // C. Transposition / Sequential Phoneme Order drill if transposition observed
  if (transHits.length > 0) {
    const tHit = transHits[0];
    const tPair = tHit.transpositions?.[0];
    microDrills.push({
      id: 'drill-transposition-traceable',
      modality: 'transposition',
      targetWord: tHit.expectedWord,
      promptAr: `رُصد تبديل ترتيب الحروف في «${tHit.expectedWord}». اختر الترتيب السليم لمقاطعها:`,
      rationaleAr: 'تنظيم التتابع الصوتي والبصري للحروف المتجاورة داخل المقاطع.',
      options: [
        { text: cleanArabicToken(tHit.expectedWord), isCorrect: true },
        { text: tHit.observedWord || cleanArabicToken(tHit.expectedWord), isCorrect: false },
      ],
      traceability: {
        recordedEvidenceAr: `تبديل ترتيب الحروف («${tPair?.expectedPair || '...'}» <- «${tPair?.observedPair || '...'}») في «${tHit.expectedWord}»`,
        evidenceTier: baseTier,
        evidenceTierLabelAr: TIER_LABELS[baseTier],
        targetSkillAr: 'التتابع الفونيمي والحرفي الصحيح داخل الكلمة دون قلب مكاني',
        interventionSummaryAr: 'قراءة بطيئة متقطعة مقطعًا تلو مقطع مع تتبّع الحرفين المتجاورين.',
        transferVerificationPromptAr: 'تحقق الانتقال: تمييز الترتيب الصحيح في زوج جديد غير متدرَّب عليه:',
        untrainedTransferItems: [
          {
            id: 'tr-trans-1',
            promptAr: 'كلمة جديدة: استمع واختر «بَرَدَ» (الباء ثم الراء) لا «رَبَدَ»:',
            audioWord: 'بَرَدَ',
            options: [
              { text: 'بَرَدَ', isCorrect: true },
              { text: 'رَبَدَ', isCorrect: false },
            ],
          },
        ],
      },
    });
  }

  // D. Visual drill ONLY when independent visual verification actually confirmed dot confusion or crowding!
  if (visualOutcome?.completed && visualOutcome.sufficientTrials && (visualOutcome.visualConfusionVerified || visualOutcome.crowdingSuspected)) {
    const ch = visualOutcome.confusedTargets[0] || 'ن';
    const spec = SIMILAR_VISUAL_DISTRACTORS[ch] || SIMILAR_VISUAL_DISTRACTORS['ب'];
    microDrills.push({
      id: 'drill-visual-traceable',
      modality: 'visual',
      targetWord: ch,
      promptAr: `أكدت المهمة البصرية المستقلة الحاجة لدعم تمييز (${ch}) / التباعد المريح. اختر الحرف الصحيح:`,
      rationaleAr: 'تمييز النقاط والتدريب في تباعد بصري مريح (Alabdulkader et al., 2021).',
      options: [
        { text: ch, isCorrect: true },
        { text: spec.distractors[0], isCorrect: false },
        { text: spec.distractors[1], isCorrect: false },
      ],
      traceability: {
        recordedEvidenceAr: visualOutcome.summaryAr,
        evidenceTier: 'independent_or_repeated',
        evidenceTierLabelAr: TIER_LABELS.independent_or_repeated,
        targetSkillAr: visualOutcome.crowdingSuspected
          ? 'قراءة الكلمات متعددة الأسنان بتباعد موسّع ومقاومة التزاحم البصري'
          : `التمييز البصري السريع لموضع النقاط في مجموعة (${ch})`,
        interventionSummaryAr: 'تمييز الحروف المنقوطة بصريًا دون اعتماد على التخمين السياقي.',
        transferVerificationPromptAr: 'تحقق الانتقال: تمييز الحرف نفسه داخل كلمة جديدة غير متدرَّب عليها:',
        untrainedTransferItems: [
          {
            id: 'tr-vis-1',
            promptAr: `كلمة جديدة: اختر «بِنْتٌ» التي تبدأ بالباء (نقطة تحتية واحدة):`,
            audioWord: 'بِنْتٌ',
            options: [
              { text: 'بِنْتٌ', isCorrect: true },
              { text: 'نِبْتٌ', isCorrect: false },
              { text: 'تِنْتٌ', isCorrect: false },
            ],
          },
        ],
      },
    });
  }

  return {
    diacriticDecision,
    confirmedObservations,
    unconfirmedHypotheses,
    visualProbes,
    microDrills,
    priorityWords,
    diglossiaProfile,
  };
}
