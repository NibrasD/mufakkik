import {
  DOT_CONFUSABLE_CHARS,
  HAS_DIACRITIC_RE,
  locateInterleavedRootIndices,
  normalizeForMatching,
  parseArabicLetterUnits,
  splitArabicSyllables,
  stripDiacritics,
} from './arabicLinguistics';
import type { RasdAnalysisResult } from './rasdAligner';

export type DiacriticMode = 'full' | 'selective' | 'reduced';
export type HomeDialectId = 'gulf' | 'levantine' | 'egyptian' | 'maghrebi' | 'general';

export type LexicalDiglossiaTier =
  | 'shared_everyday'
  | 'formal_academic'
  | 'phonetic_morph_gap';

export interface MorphologicalPartBreakdown {
  segment: string;
  role: 'conjunction' | 'tense_prefix' | 'pattern_prefix' | 'root_radical' | 'pattern_infix' | 'suffix';
  labelAr: string;
}

export interface MorphologicalWordEntry {
  word: string;
  fullVoweled: string;
  selectiveVoweled: string;
  reducedVoweled: string;
  root: string;
  rootRadicals: string[];
  wazn: string;
  tenseMarker?: string;
  verbFormStem?: string;
  radicalNotesAr?: string;
  prefixes: string[];
  suffixes: string[];
  morphParts: MorphologicalPartBreakdown[];
  syllables: string[];
  rootFamily: string[];
  meaningAr: string;
  contextQuestionAr?: {
    promptAr: string;
    correctMeaning: string;
    distractors: string[];
  };
  diglossiaTier: LexicalDiglossiaTier;
  colloquialBridgeHint?: string;
  morphologicalComplexity: 'simple' | 'moderate' | 'complex';
  isMorphologicallyComplex: boolean;
  source: 'curated-morph-lexicon' | 'pattern-morph-analyzer';
}

export interface RenderedMorphWord extends MorphologicalWordEntry {
  displayedText: string;
  rootLetterIndices: number[];
  dotHighlightIndices: number[];
}

export interface DiacriticModeTrialMetrics {
  mode: DiacriticMode;
  accuracyPercent: number;
  readingTimeSec: number;
  errorsCount: number;
  comprehensionScorePercent: number;
}

export interface DiacriticPolicyDecision {
  recommendedMode: DiacriticMode;
  empiricallyTested: boolean;
  isProvisionalHypothesis: boolean;
  reasonAr: string;
  warningIfNoVowelEvidenceAr?: string;
  trialMetrics?: DiacriticModeTrialMetrics[];
}

export interface TextbookPassagePreset {
  id: string;
  titleAr: string;
  gradeLabel: string;
  focusSummaryAr: string;
  text: string;
  comprehensionQuestions: Record<DiacriticMode, {
    promptAr: string;
    options: Array<{ text: string; isCorrect: boolean }>;
  }>;
  demos: Array<{
    id: string;
    label: string;
    description: string;
    spokenTokens: Array<{
      text: string;
      confidence: number;
      offsetMs?: number;
      durationMs?: number;
      observedPhonemes?: string[];
    }>;
  }>;
}

const SHARED_EVERYDAY_WORDS = new Set([
  'في', 'من', 'على', 'الى', 'عن', 'مع', 'بين', 'هذا', 'هذه', 'ان', 'ثم', 'او', 'و',
  'الصباح', 'صباحا', 'الدواء', 'المدرسة', 'كتاب', 'كتبا', 'مكتبة', 'ذهب', 'قرأ',
  'صديقه', 'مفيدة', 'العصافير', 'تفتح', 'تصنع',
].map(normalizeForMatching));

const CURATED_MORPH_LEXICON: Record<string, Omit<MorphologicalWordEntry, 'word' | 'source'>> = {
  [normalizeForMatching('فِي')]: {
    fullVoweled: 'فِي',
    selectiveVoweled: 'فِي',
    reducedVoweled: 'في',
    root: 'حرف جر (غير جذري)',
    rootRadicals: [],
    wazn: 'حرف مبنى',
    prefixes: [],
    suffixes: [],
    morphParts: [{ segment: 'فِي', role: 'pattern_infix', labelAr: 'حرف جر متداول في الفصحى والمحكية' }],
    syllables: ['فِي'],
    rootFamily: [],
    meaningAr: 'حرف جر يفيد الظرفية المكانية أو الزمانية.',
    diglossiaTier: 'shared_everyday',
    morphologicalComplexity: 'simple',
    isMorphologicallyComplex: false,
  },
  [normalizeForMatching('الصَّبَاحِ')]: {
    fullVoweled: 'الصَّبَاحِ',
    selectiveVoweled: 'الصَّباح',
    reducedVoweled: 'الصباح',
    root: 'ص - ب - ح',
    rootRadicals: ['ص', 'ب', 'ح'],
    wazn: 'الْفَعَالِ',
    prefixes: ['الـ'],
    suffixes: [],
    morphParts: [
      { segment: 'الـ', role: 'pattern_prefix', labelAr: 'أل التعريف الشمسية (تدغم في الصاد)' },
      { segment: 'صَّ', role: 'root_radical', labelAr: 'فاء الجذر (الحرف الأول)' },
      { segment: 'بَا', role: 'root_radical', labelAr: 'عين الجذر + ألف مد' },
      { segment: 'حِ', role: 'root_radical', labelAr: 'لام الجذر (الحرف الثالث)' },
    ],
    syllables: ['اصْ', 'صَ', 'بَا', 'حِ'],
    rootFamily: ['صُبْحٌ', 'أَصْبَحَ', 'مِصْبَاحٌ'],
    meaningAr: 'أوّل ساعات النهار؛ مفردة مألوفة ومشتركة بين الفصحى والمحكية.',
    diglossiaTier: 'shared_everyday',
    morphologicalComplexity: 'simple',
    isMorphologicallyComplex: false,
  },
  [normalizeForMatching('تَتَفَتَّحُ')]: {
    fullVoweled: 'تَتَفَتَّحُ',
    selectiveVoweled: 'تَتَفَتَّحُ',
    reducedVoweled: 'تتفتح',
    root: 'ف - ت - ح',
    rootRadicals: ['ف', 'ت', 'ح'],
    wazn: 'تَتَفَعَّلُ',
    tenseMarker: 'تَـ (الأولى): علامة المضارع',
    verbFormStem: 'تَفَعَّلَ (بنية الفعل المزيد بالتاء وتضعيف العين)',
    radicalNotesAr: 'ف = الحرف الأول · ت = الحرف الثاني (مشدّد في الصيغة: تَّ) · ح = الحرف الثالث. التاء الأولى للمضارعة والثانية جزء من صيغة الزيادة «تَفَعَّلَ».',
    prefixes: ['تَـ (مضارع)', 'تَـ (تَفَعَّلَ)'],
    suffixes: [],
    morphParts: [
      { segment: 'تَـ', role: 'tense_prefix', labelAr: 'علامة المضارع' },
      { segment: 'تَـ', role: 'pattern_prefix', labelAr: 'تاء بنية الفعل المزيد (تَفَعَّلَ)' },
      { segment: 'فَ', role: 'root_radical', labelAr: 'فاء الجذر (الحرف الأول)' },
      { segment: 'تَّ', role: 'root_radical', labelAr: 'عين الجذر (الحرف الثاني — مشدّد في الصيغة)' },
      { segment: 'حُ', role: 'root_radical', labelAr: 'لام الجذر (الحرف الثالث)' },
    ],
    syllables: ['تَ', 'تَ', 'فَتْ', 'تَ', 'حُ'],
    rootFamily: ['فَتَحَ', 'انْفَتَحَ', 'مِفْتَاحٌ'],
    meaningAr: 'تنبسط أوراق الزهرة وتظهر تدريجيًا.',
    contextQuestionAr: {
      promptAr: 'ما معنى «تَتَفَتَّحُ النَّبَاتَاتُ» في جملة «فِي الصَّبَاحِ تَتَفَتَّحُ النَّبَاتَاتُ»؟',
      correctMeaning: 'تنفتح أزهارها وأوراقها وتنمو في النور',
      distractors: ['تجفّ وتذبل في الظلام', 'تُجمَع داخل الأكياس'],
    },
    diglossiaTier: 'phonetic_morph_gap',
    colloquialBridgeHint: 'الفعل المزيد على وزن «تَتَفَعَّلُ» يختلف صوتيًا عن صيغة الدارجة («تتبطّل/تتفتّح» بتسكين التاء) مع اشتراك الجذر (ف ت ح).',
    morphologicalComplexity: 'complex',
    isMorphologicallyComplex: true,
  },
  [normalizeForMatching('النَّبَاتَاتُ')]: {
    fullVoweled: 'النَّبَاتَاتُ',
    selectiveVoweled: 'النَّباتات',
    reducedVoweled: 'النباتات',
    root: 'ن - ب - ت',
    rootRadicals: ['ن', 'ب', 'ت'],
    wazn: 'الْفَعَالَاتُ',
    prefixes: ['الـ'],
    suffixes: ['اتُ'],
    morphParts: [
      { segment: 'الـ', role: 'pattern_prefix', labelAr: 'أل التعريف الشمسية' },
      { segment: 'نَّ', role: 'root_radical', labelAr: 'فاء الجذر' },
      { segment: 'بَا', role: 'root_radical', labelAr: 'عين الجذر + ألف مد' },
      { segment: 'تَ', role: 'root_radical', labelAr: 'لام الجذر' },
      { segment: 'اتُ', role: 'suffix', labelAr: 'ألف وتاء جمع المؤنث السالم' },
    ],
    syllables: ['انْ', 'نَ', 'بَا', 'تَا', 'تُ'],
    rootFamily: ['نَبَتَ', 'نَبَاتٌ', 'مَنْبِتٌ'],
    meaningAr: 'الكائنات الخضراء التي تنبت في الأرض.',
    diglossiaTier: 'shared_everyday',
    morphologicalComplexity: 'moderate',
    isMorphologicallyComplex: false,
  },
  [normalizeForMatching('الْبَسَاتِينِ')]: {
    fullVoweled: 'الْبَسَاتِينِ',
    selectiveVoweled: 'البَسَاتين',
    reducedVoweled: 'البساتين',
    root: 'ب - س - ت - ن',
    rootRadicals: ['ب', 'س', 'ت', 'ن'],
    wazn: 'الْفَعَالِيلِ (جذر رباعي)',
    prefixes: ['الْـ'],
    suffixes: [],
    morphParts: [
      { segment: 'الْـ', role: 'pattern_prefix', labelAr: 'أل التعريف القمرية' },
      { segment: 'بَ', role: 'root_radical', labelAr: 'الجذر 1' },
      { segment: 'سَا', role: 'root_radical', labelAr: 'الجذر 2 + ألف تكسير' },
      { segment: 'تِي', role: 'root_radical', labelAr: 'الجذر 3 + ياء تكسير' },
      { segment: 'نِ', role: 'root_radical', labelAr: 'الجذر 4' },
    ],
    syllables: ['الْ', 'بَ', 'سَا', 'تِي', 'نِ'],
    rootFamily: ['بُسْتَانٌ', 'بَسْتَنَةٌ', 'بُسْتَانِيٌّ'],
    meaningAr: 'الحدائق المزروعة بالأشجار والثمار.',
    contextQuestionAr: {
      promptAr: 'ما المقصود بكلمة «الْبَسَاتِينِ» في النص؟',
      correctMeaning: 'الحدائق والمزارع الخضراء ذات الأشجار',
      distractors: ['الشوارع المعبّدة بالحجارة', 'الأدوات الطبية في المختبر'],
    },
    diglossiaTier: 'formal_academic',
    colloquialBridgeHint: 'مفردة فصيحة/أدبية أقل تداولًا في المحكية اليومية (تُستعمل بدلها عادةً: الحدائق / المزارع / الجناين).',
    morphologicalComplexity: 'complex',
    isMorphologicallyComplex: true,
  },
  [normalizeForMatching('وَيَسْتَخْرِجُ')]: {
    fullVoweled: 'وَيَسْتَخْرِجُ',
    selectiveVoweled: 'وَيَستَخرِجُ',
    reducedVoweled: 'ويستخرج',
    root: 'خ - ر - ج',
    rootRadicals: ['خ', 'ر', 'ج'],
    wazn: 'وَيَسْتَفْعِلُ (عطف + استفعال)',
    tenseMarker: 'يَـ: علامة المضارع (تليها واو العطف وَـ)',
    verbFormStem: 'اسْتَفْعَلَ (بنية الفعل المزيد بالسين والتاء للطلب/الإخراج)',
    prefixes: ['وَـ (عطف)', 'يَـ (مضارع)', 'سْتَـ (استفعال)'],
    suffixes: [],
    morphParts: [
      { segment: 'وَ', role: 'conjunction', labelAr: 'واو العطف' },
      { segment: 'يَـ', role: 'tense_prefix', labelAr: 'علامة المضارع' },
      { segment: 'سْتَـ', role: 'pattern_prefix', labelAr: 'سين وتاء وزن «اسْتَفْعَلَ»' },
      { segment: 'خْ', role: 'root_radical', labelAr: 'فاء الجذر (الحرف الأول)' },
      { segment: 'رِ', role: 'root_radical', labelAr: 'عين الجذر (الحرف الثاني)' },
      { segment: 'جُ', role: 'root_radical', labelAr: 'لام الجذر (الحرف الثالث)' },
    ],
    syllables: ['وَ', 'يَسْ', 'تَخْ', 'رِ', 'جُ'],
    rootFamily: ['خَرَجَ', 'مَخْرَجٌ', 'اسْتِخْرَاجٌ'],
    meaningAr: 'يستخلص ويُطْلِع المادة المفيدة من النبات بجهد علمي.',
    contextQuestionAr: {
      promptAr: 'ماذا تعني «يَسْتَخْرِجُ الْبَاحِثُونَ مَوَادَّ نَافِعَةً»؟',
      correctMeaning: 'يفصلون ويحصلون على مواد مفيدة من داخل النباتات',
      distractors: ['يغسلون أوراق الشجر بالماء', 'يبيعون الكتب في السوق'],
    },
    diglossiaTier: 'formal_academic',
    colloquialBridgeHint: 'مفردة علمية-كتابية بصيغة «يَسْتَفْعِلُ» المركّبة (البديل اليومي الشائع: يطلّع / يستخلص).',
    morphologicalComplexity: 'complex',
    isMorphologicallyComplex: true,
  },
  [normalizeForMatching('الْبَاحِثُونَ')]: {
    fullVoweled: 'الْبَاحِثُونَ',
    selectiveVoweled: 'البَاحِثونَ',
    reducedVoweled: 'الباحثون',
    root: 'ب - ح - ث',
    rootRadicals: ['ب', 'ح', 'ث'],
    wazn: 'الْفَاعِلُونَ',
    prefixes: ['الْـ'],
    suffixes: ['ونَ'],
    morphParts: [
      { segment: 'الْـ', role: 'pattern_prefix', labelAr: 'أل التعريف القمرية' },
      { segment: 'بَا', role: 'root_radical', labelAr: 'فاء الجذر + ألف صيغة فاعل' },
      { segment: 'حِ', role: 'root_radical', labelAr: 'عين الجذر' },
      { segment: 'ثُ', role: 'root_radical', labelAr: 'لام الجذر (الحرف بين-الأسناني ث)' },
      { segment: 'ونَ', role: 'suffix', labelAr: 'واو ونون جمع المذكر السالم' },
    ],
    syllables: ['الْ', 'بَا', 'حِ', 'ثُو', 'نَ'],
    rootFamily: ['بَحَثَ', 'بَحْثٌ', 'مَبْحَثٌ'],
    meaningAr: 'العلماء والدارسون الذين يفتّشون عن الحقائق العلمية.',
    diglossiaTier: 'phonetic_morph_gap',
    colloquialBridgeHint: 'حرف «ث» في الفصحى قد يُنطق في بعض البيئات الدارجة «ت» أو «س»، مع ألفة المعنى.',
    morphologicalComplexity: 'moderate',
    isMorphologicallyComplex: false,
  },
  [normalizeForMatching('مَوَادَّ')]: {
    fullVoweled: 'مَوَادَّ',
    selectiveVoweled: 'مَوادَّ',
    reducedVoweled: 'مواد',
    root: 'م - د - د',
    rootRadicals: ['م', 'د', 'د'],
    wazn: 'مَفَاعِلَّ (مضعّف)',
    prefixes: [],
    suffixes: [],
    morphParts: [
      { segment: 'مَ', role: 'pattern_prefix', labelAr: 'ميم مفاعِل' },
      { segment: 'وَ', role: 'root_radical', labelAr: 'واو التكسير + ألف' },
      { segment: 'ادَّ', role: 'root_radical', labelAr: 'دال الجذر المشدّدة (فك التضعيف في الجذر م-د-د)' },
    ],
    syllables: ['مَ', 'وَادْ', 'دَ'],
    rootFamily: ['مَادَّةٌ', 'مَدَّ', 'إِمْدَادٌ'],
    meaningAr: 'عناصر وأجزاء تدخل في تركيب الدواء.',
    contextQuestionAr: {
      promptAr: 'ما المقصود بـ «مَوَادَّ نَافِعَةً»؟',
      correctMeaning: 'عناصر ومكوّنات صالحة ومفيدة لصناعة الدواء',
      distractors: ['أحجار ثقيلة لا تذوب', 'كلمات غامضة'],
    },
    diglossiaTier: 'formal_academic',
    colloquialBridgeHint: 'جمع علمي مضعّف الآخر («مَوادَّ» بتشديد الدال) نادر النطق المشدد في الكلام الدارج.',
    morphologicalComplexity: 'moderate',
    isMorphologicallyComplex: true,
  },
  [normalizeForMatching('نَافِعَةً')]: {
    fullVoweled: 'نَافِعَةً',
    selectiveVoweled: 'نافِعَةً',
    reducedVoweled: 'نافعة',
    root: 'ن - ف - ع',
    rootRadicals: ['ن', 'ف', 'ع'],
    wazn: 'فَاعِلَةً',
    prefixes: [],
    suffixes: ['ةً'],
    morphParts: [
      { segment: 'نَا', role: 'root_radical', labelAr: 'فاء الجذر + ألف اسم الفاعل' },
      { segment: 'فِ', role: 'root_radical', labelAr: 'عين الجذر' },
      { segment: 'عَ', role: 'root_radical', labelAr: 'لام الجذر' },
      { segment: 'ةً', role: 'suffix', labelAr: 'تاء مربوطة للتأنيث + تنوين الفتح' },
    ],
    syllables: ['نَا', 'فِ', 'عَ', 'ةً'],
    rootFamily: ['نَفَعَ', 'نَفْعٌ', 'مَنْفَعَةٌ'],
    meaningAr: 'مفيدة ومجدية.',
    diglossiaTier: 'formal_academic',
    colloquialBridgeHint: 'قريبة في الكلام اليومي من «مفيدة / تنفع».',
    morphologicalComplexity: 'simple',
    isMorphologicallyComplex: false,
  },
  [normalizeForMatching('تَصْنَعُ')]: {
    fullVoweled: 'تَصْنَعُ',
    selectiveVoweled: 'تَصنَعُ',
    reducedVoweled: 'تصنع',
    root: 'ص - ن - ع',
    rootRadicals: ['ص', 'ن', 'ع'],
    wazn: 'تَفْعَلُ',
    tenseMarker: 'تَـ: علامة المضارع',
    prefixes: ['تَـ'],
    suffixes: [],
    morphParts: [
      { segment: 'تَـ', role: 'tense_prefix', labelAr: 'علامة المضارع' },
      { segment: 'صْ', role: 'root_radical', labelAr: 'فاء الجذر (صاد مفخّمة)' },
      { segment: 'نَ', role: 'root_radical', labelAr: 'عين الجذر' },
      { segment: 'عُ', role: 'root_radical', labelAr: 'لام الجذر' },
    ],
    syllables: ['تَصْ', 'نَ', 'عُ'],
    rootFamily: ['صَنَعَ', 'مَصْنَعٌ', 'صِنَاعَةٌ'],
    meaningAr: 'تكوّن وتنتج الدواء.',
    diglossiaTier: 'shared_everyday',
    morphologicalComplexity: 'simple',
    isMorphologicallyComplex: false,
  },
  [normalizeForMatching('الدَّوَاءَ')]: {
    fullVoweled: 'الدَّوَاءَ',
    selectiveVoweled: 'الدَّواء',
    reducedVoweled: 'الدواء',
    root: 'د - و - ي',
    rootRadicals: ['د', 'و', 'ي'],
    wazn: 'الْفَعَالَ',
    prefixes: ['الـ'],
    suffixes: [],
    morphParts: [
      { segment: 'الـ', role: 'pattern_prefix', labelAr: 'أل التعريف الشمسية' },
      { segment: 'دَّ', role: 'root_radical', labelAr: 'فاء الجذر' },
      { segment: 'وَاءَ', role: 'root_radical', labelAr: 'عين الجذر + ألف مد وهمزة متطرفة' },
    ],
    syllables: ['ادْ', 'دَ', 'وَا', 'ءَ'],
    rootFamily: ['دَاوَى', 'تَدَاوٍ', 'دَوَائِيٌّ'],
    meaningAr: 'العلاج الذي يُعطى للمريض ليشفى بإذن الله؛ مألوفة يوميًا في الفصحى والمحكية.',
    diglossiaTier: 'shared_everyday',
    morphologicalComplexity: 'simple',
    isMorphologicallyComplex: false,
  },
  [normalizeForMatching('بِثَبَاتٍ')]: {
    fullVoweled: 'بِثَبَاتٍ',
    selectiveVoweled: 'بِثَباتٍ',
    reducedVoweled: 'بثبات',
    root: 'ث - ب - ت',
    rootRadicals: ['ث', 'ب', 'ت'],
    wazn: 'بِفَعَالٍ',
    prefixes: ['بِـ'],
    suffixes: [],
    morphParts: [
      { segment: 'بِـ', role: 'pattern_prefix', labelAr: 'باء الجر المتصلة' },
      { segment: 'ثَ', role: 'root_radical', labelAr: 'فاء الجذر (ثاء بين-أسنانية)' },
      { segment: 'بَا', role: 'root_radical', labelAr: 'عين الجذر + ألف مد' },
      { segment: 'تٍ', role: 'root_radical', labelAr: 'لام الجذر + تنوين كسر' },
    ],
    syllables: ['بِ', 'ثَ', 'بَا', 'تٍ'],
    rootFamily: ['ثَبَتَ', 'ثَابِتٌ', 'إِثْبَاتٌ'],
    meaningAr: 'بانتظام واستقرار وفاعلية ثابتة.',
    contextQuestionAr: {
      promptAr: 'ما معنى «تَصْنَعُ الدَّوَاءَ بِثَبَاتٍ»؟',
      correctMeaning: 'بانتظام واستقرار ودقة عالية',
      distractors: ['بسرعة عشوائية دون قياس', 'بتوقّف مستمر'],
    },
    diglossiaTier: 'formal_academic',
    colloquialBridgeHint: 'عبارة فصيحة («بِثَبَاتٍ») قليلة التداول بهذا التركيب في المحكية، وتتضمن صوت «ث» المتباين لهجيًا.',
    morphologicalComplexity: 'moderate',
    isMorphologicallyComplex: false,
  },
  [normalizeForMatching('طَارِقٌ')]: {
    fullVoweled: 'طَارِقٌ',
    selectiveVoweled: 'طارِقٌ',
    reducedVoweled: 'طارق',
    root: 'ط - ر - ق',
    rootRadicals: ['ط', 'ر', 'ق'],
    wazn: 'فَاعِلٌ',
    prefixes: [],
    suffixes: [],
    morphParts: [
      { segment: 'طَا', role: 'root_radical', labelAr: 'فاء الجذر المفخم (ط)' },
      { segment: 'رِ', role: 'root_radical', labelAr: 'عين الجذر' },
      { segment: 'قٌ', role: 'root_radical', labelAr: 'لام الجذر' },
    ],
    syllables: ['طَا', 'رِ', 'قٌ'],
    rootFamily: ['طَرَقَ', 'طَرِيقٌ', 'مِطْرَقَةٌ'],
    meaningAr: 'اسم علم.',
    diglossiaTier: 'shared_everyday',
    morphologicalComplexity: 'simple',
    isMorphologicallyComplex: false,
  },
  [normalizeForMatching('كُتُبًا')]: {
    fullVoweled: 'كُتُبًا',
    selectiveVoweled: 'كُتُبًا',
    reducedVoweled: 'كتبًا',
    root: 'ك - ت - ب',
    rootRadicals: ['ك', 'ت', 'ب'],
    wazn: 'فُعُلًا (جمع تكسير)',
    prefixes: [],
    suffixes: ['ـًا'],
    morphParts: [
      { segment: 'كُ', role: 'root_radical', labelAr: 'فاء الجذر بالضمة (فارقة عن كَتَبَ)' },
      { segment: 'تُ', role: 'root_radical', labelAr: 'عين الجذر بالضمة' },
      { segment: 'بًا', role: 'root_radical', labelAr: 'لام الجذر + تنوين فتح' },
    ],
    syllables: ['كُ', 'تُ', 'بًا'],
    rootFamily: ['كَتَبَ', 'كِتَابٌ', 'مَكْتَبٌ'],
    meaningAr: 'جمع كتاب؛ يعتمد تمييزها عن الفعل «كَتَبَ» على الحركات القصيرة.',
    diglossiaTier: 'shared_everyday',
    morphologicalComplexity: 'moderate',
    isMorphologicallyComplex: false,
  },
  [normalizeForMatching('الْمَدْرَسَةِ')]: {
    fullVoweled: 'الْمَدْرَسَةِ',
    selectiveVoweled: 'المَدرَسَةِ',
    reducedVoweled: 'المدرسة',
    root: 'د - ر - س',
    rootRadicals: ['د', 'ر', 'س'],
    wazn: 'الْمَفْعَلَةِ (اسم مكان)',
    prefixes: ['الْـ', 'مَـ'],
    suffixes: ['ةِ'],
    morphParts: [
      { segment: 'الْـ', role: 'pattern_prefix', labelAr: 'أل التعريف' },
      { segment: 'مَـ', role: 'pattern_prefix', labelAr: 'ميم اسم المكان' },
      { segment: 'دْرَ', role: 'root_radical', labelAr: 'فاء وعين الجذر' },
      { segment: 'سَ', role: 'root_radical', labelAr: 'لام الجذر' },
      { segment: 'ةِ', role: 'suffix', labelAr: 'تاء مربوطة' },
    ],
    syllables: ['الْ', 'مَدْ', 'رَ', 'سَ', 'ةِ'],
    rootFamily: ['دَرَسَ', 'دَرْسٌ', 'دِرَاسَةٌ'],
    meaningAr: 'المكان المخصّص لتعلّم الطلبة.',
    diglossiaTier: 'shared_everyday',
    morphologicalComplexity: 'moderate',
    isMorphologicallyComplex: false,
  },
  [normalizeForMatching('مَكْتَبَةِ')]: {
    fullVoweled: 'مَكْتَبَةِ',
    selectiveVoweled: 'مَكتَبَةِ',
    reducedVoweled: 'مكتبة',
    root: 'ك - ت - ب',
    rootRadicals: ['ك', 'ت', 'ب'],
    wazn: 'مَفْعَلَةِ (اسم مكان)',
    prefixes: ['مَـ'],
    suffixes: ['ةِ'],
    morphParts: [
      { segment: 'مَـ', role: 'pattern_prefix', labelAr: 'ميم اسم المكان' },
      { segment: 'كْتَ', role: 'root_radical', labelAr: 'فاء وعين الجذر' },
      { segment: 'بَ', role: 'root_radical', labelAr: 'لام الجذر' },
      { segment: 'ةِ', role: 'suffix', labelAr: 'تاء مربوطة' },
    ],
    syllables: ['مَكْ', 'تَ', 'بَ', 'ةِ'],
    rootFamily: ['كَتَبَ', 'كِتَابٌ', 'مَكْتُوبٌ'],
    meaningAr: 'مكان حفظ الكتب والمطالعة.',
    diglossiaTier: 'shared_everyday',
    morphologicalComplexity: 'simple',
    isMorphologicallyComplex: false,
  },
};

export const TEXTBOOK_PASSAGES: TextbookPassagePreset[] = [
  {
    id: 'grade4-science-botany',
    titleAr: 'نص علوم (الصف الرابع): أسرار البساتين',
    gradeLabel: 'الصف الرابع الابتدائي',
    focusSummaryAr: 'تداخل بنية الفعل المزيد (تَتَفَتَّحُ، وَيَسْتَخْرِجُ) + مخارج (ص/س، ث/ت) + تمييز الإبدال عن الحذف والتبديل.',
    text: 'فِي الصَّبَاحِ تَتَفَتَّحُ النَّبَاتَاتُ فِي الْبَسَاتِينِ، وَيَسْتَخْرِجُ الْبَاحِثُونَ مَوَادَّ نَافِعَةً تَصْنَعُ الدَّوَاءَ بِثَبَاتٍ.',
    comprehensionQuestions: {
      full: {
        promptAr: 'ما الذي يستخرجه الباحثون من النباتات حسب الفقرة؟',
        options: [
          { text: 'مواد نافعة تصنع الدواء', isCorrect: true },
          { text: 'أخشابًا لبناء الجسور', isCorrect: false },
        ],
      },
      selective: {
        promptAr: 'متى تتفتح النباتات في البساتين كما ورد في النص؟',
        options: [
          { text: 'في الصباح', isCorrect: true },
          { text: 'عند منتصف الليل', isCorrect: false },
        ],
      },
      reduced: {
        promptAr: 'ما الفائدة النهائية من المواد المستخرجة في الجملة؟',
        options: [
          { text: 'صناعة الدواء بثبات', isCorrect: true },
          { text: 'تلوين الرمال', isCorrect: false },
        ],
      },
    },
    demos: [
      {
        id: 'demo-visual-dot-and-morph',
        label: 'حالة أ: العينة المعيارية (حذف التاء/الواو + تبديل ن/ب + إبدالات صوتية)',
        description: 'تعرض التصنيف العلمي الدقيق: حذف تاء تَتَفَتَّحُ، تبديل ن/ب في النَّبَاتَاتُ، حذف واو وَيَسْتَخْرِجُ مع توقّف 1.6ث، وإبدال س/ث و ص/س و ث/ت.',
        spokenTokens: [
          { text: 'فِي', confidence: 0.96, offsetMs: 100, durationMs: 250, observedPhonemes: ['f', 'ii'] },
          { text: 'الصَّبَاحِ', confidence: 0.94, offsetMs: 420, durationMs: 420, observedPhonemes: ['S', 'S', 'a', 'b', 'aa', 'H', 'i'] },
          { text: 'تفتح', confidence: 0.88, offsetMs: 950, durationMs: 520, observedPhonemes: ['t', 'a', 'f', 'tt', 'a', 'H', 'u'] },
          { text: 'البناتات', confidence: 0.85, offsetMs: 1620, durationMs: 650, observedPhonemes: ['b', 'a', 'n', 'aa', 't', 'aa', 't', 'u'] },
          { text: 'فِي', confidence: 0.95, offsetMs: 2350, durationMs: 240, observedPhonemes: ['f', 'ii'] },
          { text: 'البثاتين', confidence: 0.86, offsetMs: 2700, durationMs: 620, observedPhonemes: ['l', 'b', 'a', '^', 'aa', 't', 'ii', 'n', 'i'] },
          { text: 'يستخرج', confidence: 0.83, offsetMs: 4950, durationMs: 740, observedPhonemes: ['y', 'a', 's', 't', 'a', 'x', 'r', 'i', 'j', 'u'] },
          { text: 'الْبَاحِثُونَ', confidence: 0.91, offsetMs: 5850, durationMs: 680, observedPhonemes: ['l', 'b', 'aa', 'H', 'i', '^', 'uu', 'n', 'a'] },
          { text: 'مَوَادَّ', confidence: 0.89, offsetMs: 6650, durationMs: 450, observedPhonemes: ['m', 'a', 'w', 'aa', 'dd', 'a'] },
          { text: 'نَافِعَةً', confidence: 0.92, offsetMs: 7200, durationMs: 520, observedPhonemes: ['n', 'aa', 'f', 'i', 'E', 'a', 't', 'a', 'n'] },
          { text: 'تسنع', confidence: 0.87, offsetMs: 7850, durationMs: 480, observedPhonemes: ['t', 'a', 's', 'n', 'a', 'E', 'u'] },
          { text: 'الدَّوَاءَ', confidence: 0.93, offsetMs: 8420, durationMs: 500, observedPhonemes: ['dd', 'a', 'w', 'aa', '<', 'a'] },
          { text: 'بتبات', confidence: 0.84, offsetMs: 9050, durationMs: 510, observedPhonemes: ['b', 'i', 't', 'a', 'b', 'aa', 't', 'i', 'n'] },
        ],
      },
      {
        id: 'demo-short-vowel-struggle',
        label: 'حالة ب: أخطاء حركات قصيرة (تَشكيل/كُتُب مقابل كَتَبَ) لاختبار التشكيل',
        description: 'أخطاء صريحة في الحركات القصيرة (تُفُتِّحَ / مَودّ / نَفِعَةً) مع انخفاض ثقة الآلة على كلمة واحدة.',
        spokenTokens: [
          { text: 'فِي', confidence: 0.96, observedPhonemes: ['f', 'ii'] },
          { text: 'الصَّبَاحِ', confidence: 0.92, observedPhonemes: ['S', 'S', 'a', 'b', 'aa', 'H', 'i'] },
          { text: 'تُفَتَّحُ', confidence: 0.81, observedPhonemes: ['t', 'u', 'f', 'a', 'tt', 'a', 'H', 'u'] },
          { text: 'النَّبَاتَاتُ', confidence: 0.42 },
          { text: 'فِي', confidence: 0.95, observedPhonemes: ['f', 'ii'] },
          { text: 'الْبَسَاتِينِ', confidence: 0.91, observedPhonemes: ['l', 'b', 'a', 's', 'aa', 't', 'ii', 'n', 'i'] },
          { text: 'وَيَسْتَخْرِجُ', confidence: 0.89, observedPhonemes: ['w', 'a', 'y', 'a', 's', 't', 'a', 'x', 'r', 'i', 'j', 'u'] },
          { text: 'الْبَاحِثُونَ', confidence: 0.93, observedPhonemes: ['l', 'b', 'aa', 'H', 'i', '^', 'uu', 'n', 'a'] },
          { text: 'مَوَادُ', confidence: 0.84, observedPhonemes: ['m', 'a', 'w', 'aa', 'd', 'u'] },
          { text: 'نُفِعَةً', confidence: 0.82, observedPhonemes: ['n', 'u', 'f', 'i', 'E', 'a', 't', 'a', 'n'] },
          { text: 'تَصْنَعُ', confidence: 0.91, observedPhonemes: ['t', 'a', 'S', 'n', 'a', 'E', 'u'] },
          { text: 'الدَّوَاءَ', confidence: 0.94, observedPhonemes: ['dd', 'a', 'w', 'aa', '<', 'a'] },
          { text: 'بِثَبَاتُ', confidence: 0.85, observedPhonemes: ['b', 'i', '^', 'a', 'b', 'aa', 't', 'u'] },
        ],
      },
    ],
  },
  {
    id: 'grade3-school-library',
    titleAr: 'نص قراءة (الصف الثالث): في مكتبة المدرسة',
    gradeLabel: 'الصف الثالث الابتدائي',
    focusSummaryAr: 'اختلاف الحركات الفارقة (كُتُبًا vs كَتَبَ) + مخارج التفخيم (ط/ت، ص/س، ق/ك).',
    text: 'ذَهَبَ طَارِقٌ وَصَدِيقُهُ صَبَاحًا إِلَى مَكْتَبَةِ الْمَدْرَسَةِ فَقَرَأَ كُتُبًا مُفِيدَةً.',
    comprehensionQuestions: {
      full: {
        promptAr: 'إلى أين ذهب طارق وصديقه صباحًا؟',
        options: [
          { text: 'إلى مكتبة المدرسة', isCorrect: true },
          { text: 'إلى شاطئ البحر', isCorrect: false },
        ],
      },
      selective: {
        promptAr: 'ماذا فعل طارق داخل مكتبة المدرسة؟',
        options: [
          { text: 'قرأ كتبًا مفيدة', isCorrect: true },
          { text: 'لعب كرة السلة', isCorrect: false },
        ],
      },
      reduced: {
        promptAr: 'متى ذهب طارق وصديقه إلى المكتبة؟',
        options: [
          { text: 'صباحًا', isCorrect: true },
          { text: 'مساءً', isCorrect: false },
        ],
      },
    },
    demos: [
      {
        id: 'demo-phonological-emphatic',
        label: 'حالة أ: خلط التفخيم والترقيق + خلط كُتُبًا/كَتَبَ',
        description: 'يستبدل طارق <- تارك، صديقه <- سديقه، صباحًا <- سباحًا، وكُتُبًا <- كَتَبَ.',
        spokenTokens: [
          { text: 'ذَهَبَ', confidence: 0.95, observedPhonemes: ['*', 'a', 'h', 'a', 'b', 'a'] },
          { text: 'تَارِكٌ', confidence: 0.89, observedPhonemes: ['t', 'aa', 'r', 'i', 'k', 'u', 'n'] },
          { text: 'وَسَدِيقُهُ', confidence: 0.85, observedPhonemes: ['w', 'a', 's', 'a', 'd', 'ii', 'q', 'u', 'h', 'u'] },
          { text: 'سَبَاحًا', confidence: 0.86, observedPhonemes: ['s', 'a', 'b', 'aa', 'H', 'a', 'n'] },
          { text: 'إِلَى', confidence: 0.96, observedPhonemes: ['<', 'i', 'l', 'aa'] },
          { text: 'مَكْتَبَةِ', confidence: 0.91, observedPhonemes: ['m', 'a', 'k', 't', 'a', 'b', 'a', 't', 'i'] },
          { text: 'الْمَدْرَسَةِ', confidence: 0.93, observedPhonemes: ['l', 'm', 'a', 'd', 'r', 'a', 's', 'a', 't', 'i'] },
          { text: 'فَقَرَأَ', confidence: 0.92, observedPhonemes: ['f', 'a', 'q', 'a', 'r', 'a', '<', 'a'] },
          { text: 'كَتَبَ', confidence: 0.88, observedPhonemes: ['k', 'a', 't', 'a', 'b', 'a'] },
          { text: 'مُفِيدَةً', confidence: 0.94, observedPhonemes: ['m', 'u', 'f', 'ii', 'd', 'a', 't', 'a', 'n'] },
        ],
      },
    ],
  },
];

/**
 * Pure Rule-Based Arabic Morphological Pattern Analyzer (ZERO external LLM required).
 * Distinguishes tense prefixes (تَـ، يَـ، نَـ، أَـ) from derivational prefixes (تَفَعَّلَ، اسْتَفْعَلَ، انْفَعَلَ)
 * and derives morphological complexity from actual structural layering rather than naive length >= 6.
 */
export function buildRuleBasedMorphEntry(rawWord: string): MorphologicalWordEntry {
  const clean = rawWord.replace(/[.,!?،؟؛:«»"()[\]{}]/g, '').trim();
  const baseOnly = stripDiacritics(clean);
  const units = parseArabicLetterUnits(clean);
  const prefixes: string[] = [];
  const suffixes: string[] = [];
  const morphParts: MorphologicalPartBreakdown[] = [];

  let stem = baseOnly;
  let tenseMarker: string | undefined;
  let verbFormStem: string | undefined;
  let wazn = 'بنية أساسية ثلاثية';
  let morphologicalLayers = 0;

  if (stem.startsWith('و') && stem.length > 3) {
    prefixes.push('وَـ (عطف)');
    morphParts.push({ segment: 'وَ', role: 'conjunction', labelAr: 'واو العطف' });
    stem = stem.slice(1);
    morphologicalLayers++;
  }
  if ((stem.startsWith('ب') || stem.startsWith('ل') || stem.startsWith('ك') || stem.startsWith('ف')) && stem.startsWith(stem[0] + 'ال') && stem.length > 5) {
    prefixes.push(`${stem[0]}ـ`);
    morphParts.push({ segment: stem[0], role: 'pattern_prefix', labelAr: 'حرف متصل' });
    stem = stem.slice(1);
    morphologicalLayers++;
  }
  if (stem.startsWith('ال') && stem.length > 4) {
    prefixes.push('الـ');
    morphParts.push({ segment: 'الـ', role: 'pattern_prefix', labelAr: 'أل التعريف' });
    stem = stem.slice(2);
    morphologicalLayers++;
  }

  // Distinguish tense + derivational prefix carefully (e.g. يتفعّل / تتفعّل / يستفعل / تستفعل)
  if (/^[يتنأ]ست.{3,}$/.test(stem)) {
    const tChar = stem[0];
    tenseMarker = `${tChar}ـ: علامة المضارع`;
    verbFormStem = 'اسْتَفْعَلَ (بنية فعل مزيد بثلاثة أحرف)';
    wazn = `${tChar}َسْتَفْعِلُ`;
    prefixes.push(`${tChar}ـ (مضارع)`, 'سْتَـ (استفعال)');
    morphParts.push(
      { segment: tChar, role: 'tense_prefix', labelAr: 'علامة المضارع' },
      { segment: 'ست', role: 'pattern_prefix', labelAr: 'سين وتاء صيغة استفعل' }
    );
    stem = stem.slice(3);
    morphologicalLayers += 2;
  } else if (/^[يتنأ]ت.{3,}$/.test(stem)) {
    const tChar = stem[0];
    tenseMarker = `${tChar}ـ (الأولى): علامة المضارع`;
    verbFormStem = 'تَفَعَّلَ / تَفَاعَلَ (التاء الثانية جزء من صيغة الزيادة لا من المضارعة)';
    wazn = `${tChar}َتَفَعَّلُ`;
    prefixes.push(`${tChar}ـ (مضارع)`, 'تَـ (تَفَعَّلَ)');
    morphParts.push(
      { segment: tChar, role: 'tense_prefix', labelAr: 'علامة المضارع' },
      { segment: 'ت', role: 'pattern_prefix', labelAr: 'تاء بنية الفعل المزيد (تَفَعَّلَ)' }
    );
    stem = stem.slice(2);
    morphologicalLayers += 2;
  } else if (/^[يتنأ].{3,}$/.test(stem) && hasHasShortVerbMarks(units)) {
    const tChar = stem[0];
    tenseMarker = `${tChar}ـ: علامة المضارع`;
    prefixes.push(`${tChar}ـ (مضارع)`);
    morphParts.push({ segment: tChar, role: 'tense_prefix', labelAr: 'علامة المضارع' });
    stem = stem.slice(1);
    morphologicalLayers += 1;
  }

  if (stem.endsWith('ون') && stem.length > 4) {
    suffixes.push('ون');
    stem = stem.slice(0, -2);
    morphologicalLayers++;
  } else if (stem.endsWith('ات') && stem.length > 4) {
    suffixes.push('ات');
    stem = stem.slice(0, -2);
    morphologicalLayers++;
  } else if (stem.endsWith('ة') && stem.length > 3) {
    suffixes.push('ة');
    stem = stem.slice(0, -1);
    morphologicalLayers++;
  }

  const hasInternalShadda = units.some((u, idx) => idx > 0 && idx < units.length - 1 && u.marks.includes('\u0651'));
  if (hasInternalShadda) morphologicalLayers++;

  const consonants = [...stem].filter((ch) => !'اويى'.includes(ch));
  const rootRadicals = (consonants.length >= 3 ? consonants.slice(0, 3) : [...stem].slice(0, 3)).filter(Boolean);
  for (const r of rootRadicals) {
    morphParts.push({ segment: r, role: 'root_radical', labelAr: 'حرف أصلي من الجذر' });
  }
  for (const s of suffixes) {
    morphParts.push({ segment: s, role: 'suffix', labelAr: 'لاحقة تصريفية' });
  }

  const isQuadriliteral = consonants.length >= 4 && !prefixes.some((p) => p.includes('استفعال'));
  if (isQuadriliteral) morphologicalLayers++;

  const isMorphologicallyComplex = morphologicalLayers >= 2 || Boolean(verbFormStem);
  const morphologicalComplexity: MorphologicalWordEntry['morphologicalComplexity'] =
    isMorphologicallyComplex ? 'complex' : morphologicalLayers === 1 ? 'moderate' : 'simple';

  const isShared = SHARED_EVERYDAY_WORDS.has(normalizeForMatching(clean));
  const hasInterdentalOrQaf = /[ثذظق]/.test(baseOnly);
  const diglossiaTier: LexicalDiglossiaTier = isShared
    ? hasInterdentalOrQaf
      ? 'phonetic_morph_gap'
      : 'shared_everyday'
    : isMorphologicallyComplex
      ? 'phonetic_morph_gap'
      : 'formal_academic';

  return {
    word: clean,
    fullVoweled: clean,
    selectiveVoweled: units.map((u, idx) => u.baseChar + (idx === 0 || u.marks.includes('\u0651') ? u.marks : '')).join(''),
    reducedVoweled: baseOnly,
    root: rootRadicals.join(' - ') || stem,
    rootRadicals,
    wazn,
    tenseMarker,
    verbFormStem,
    prefixes,
    suffixes,
    morphParts,
    syllables: splitArabicSyllables(clean),
    rootFamily: [],
    meaningAr: 'تحليل بُنيوي وصرفي آلي مبني على قواعد الأوزان والزوائد العربية.',
    diglossiaTier,
    colloquialBridgeHint:
      diglossiaTier === 'shared_everyday'
        ? undefined
        : diglossiaTier === 'phonetic_morph_gap'
          ? 'تتضمن تباينًا صرفيًا أو صوتيًا بين الفصحى والمحكية — يُختبر أثره عبر فهم المعنى لا بالافتراض.'
          : 'مفردة رسمية أو مدرسية أقل تداولًا في المحكية اليومية — يُتحقق من معرفة الطفل لمعناها.',
    morphologicalComplexity,
    isMorphologicallyComplex,
    source: 'pattern-morph-analyzer',
  };
}

function hasHasShortVerbMarks(units: ReturnType<typeof parseArabicLetterUnits>): boolean {
  if (units.length === 0) return false;
  const firstMarks = units[0].marks;
  return HAS_DIACRITIC_RE.test(firstMarks) || units[0].baseChar === 'ي' || units[0].baseChar === 'ت';
}

export function lookupMorphologyEntry(
  rawWord: string,
  extraMap?: Record<string, MorphologicalWordEntry>
): MorphologicalWordEntry {
  const clean = rawWord.replace(/[.,!?،؟؛:«»"()[\]{}]/g, '').trim();
  const norm = normalizeForMatching(clean);

  if (extraMap?.[norm]) return extraMap[norm];
  if (CURATED_MORPH_LEXICON[norm]) {
    return {
      word: clean,
      ...CURATED_MORPH_LEXICON[norm],
      source: 'curated-morph-lexicon',
    };
  }
  if (norm.startsWith('و') && norm.length > 3) {
    const withoutWa = norm.slice(1);
    const baseEntry = extraMap?.[withoutWa] || CURATED_MORPH_LEXICON[withoutWa];
    if (baseEntry) {
      return {
        word: clean,
        ...baseEntry,
        fullVoweled: 'وَ' + baseEntry.fullVoweled,
        selectiveVoweled: 'وَ' + baseEntry.selectiveVoweled,
        reducedVoweled: 'و' + baseEntry.reducedVoweled,
        prefixes: ['وَـ (عطف)', ...baseEntry.prefixes],
        morphParts: [{ segment: 'وَ', role: 'conjunction', labelAr: 'واو العطف' }, ...baseEntry.morphParts],
        syllables: ['وَ', ...baseEntry.syllables],
        morphologicalComplexity: baseEntry.isMorphologicallyComplex || baseEntry.prefixes.length > 0 ? 'complex' : 'moderate',
        isMorphologicallyComplex: baseEntry.isMorphologicallyComplex || baseEntry.prefixes.length > 0,
        source: extraMap?.[withoutWa]?.source ?? 'curated-morph-lexicon',
      };
    }
  }
  return buildRuleBasedMorphEntry(clean);
}

/**
 * Selects among the 3 diacritization modes ONLY based on verified evidence:
 * - If all 3 modes were empirically tested on the child (accuracy, speed, errors, comprehension), picks the highest-performing mode!
 * - Otherwise NEVER imposes full Tashkeel just because of consonant/omission errors; treats initial selection as a provisional hypothesis requiring empirical A/B/C testing (Asadi, 2017).
 */
export function decideDiacriticPolicy(
  rasd: RasdAnalysisResult,
  _visualConfusionsConfirmed: boolean,
  trialMetrics?: DiacriticModeTrialMetrics[]
): DiacriticPolicyDecision {
  // 1. Empirical 3-mode comparison wins whenever all modes have measured performance!
  if (trialMetrics && trialMetrics.length >= 2) {
    const ranked = [...trialMetrics].sort((a, b) => {
      const scoreA = a.accuracyPercent * 0.5 + a.comprehensionScorePercent * 0.35 - a.errorsCount * 4 - a.readingTimeSec * 0.5;
      const scoreB = b.accuracyPercent * 0.5 + b.comprehensionScorePercent * 0.35 - b.errorsCount * 4 - b.readingTimeSec * 0.5;
      return scoreB - scoreA;
    });
    const best = ranked[0];
    const modeName = best.mode === 'full' ? 'التشكيل الكامل' : best.mode === 'selective' ? 'التشكيل الانتقائي' : 'التشكيل المخفّف';
    return {
      recommendedMode: best.mode,
      empiricallyTested: true,
      isProvisionalHypothesis: false,
      trialMetrics,
      reasonAr: `تم اختيار «${modeName}» استنادًا إلى نتائج الاختبار التجريبي للأوضاع الثلاثة: حقق دقة قراءة ${best.accuracyPercent}٪ في زمن ${best.readingTimeSec}ث (${best.errorsCount} أخطاء) وفهم ${best.comprehensionScorePercent}٪، متفوقًا على بقية الأوضاع لدى هذا القارئ (متوافقًا مع Asadi, 2017).`,
    };
  }

  // 2. Provisional recommendation when A/B/C empirical trial has NOT yet been completed:
  const verifiedShortVowelErrors = rasd.words.filter(
    (w) => w.acousticLayerVerified && (w.internalDiacriticMismatch || w.vowelLengthMismatch)
  ).length;

  if (verifiedShortVowelErrors >= 2) {
    return {
      recommendedMode: 'full',
      empiricallyTested: false,
      isProvisionalHypothesis: true,
      reasonAr: `رُصدت أخطاء صوتية صريحة في الحركات القصيرة والمدود (${verifiedShortVowelErrors} كلمات)؛ يُرشَّح «التشكيل الكامل» مبدئيًا، مع إلزامية مقارنته فعليًا بوضعي الانتقائي والمخفّف عبر اختبار القراءة والزمن والفهم أدناه.`,
    };
  }

  if (rasd.verifiedAccuracyRatio >= 0.92 && verifiedShortVowelErrors === 0) {
    return {
      recommendedMode: 'reduced',
      empiricallyTested: false,
      isProvisionalHypothesis: true,
      reasonAr: 'القراءة دقيقة ومستقرة دون تعثر حركي مؤكد؛ يُرشَّح «التشكيل المخفّف» مبدئيًا لحين توثيقه باختبار الأوضاع الثلاثة.',
      warningIfNoVowelEvidenceAr: 'لم تُسجَّل أخطاء في الحركات القصيرة، لذا لا يوجد مبرر علمي لفرض التشكيل الكامل.',
    };
  }

  return {
    recommendedMode: 'selective',
    empiricallyTested: false,
    isProvisionalHypothesis: true,
    reasonAr:
      'أخطاء العينة تتركز في مخارج الحروف الصامتة (مثل ص/س، ث/ت) أو الحذف أو الترتيب دون دليل مؤكد على أخطاء الحركات القصيرة؛ لذلك لا يُفرض التشكيل الكامل آليًا، بل يُقترح «التشكيل الانتقائي» كفرضية أولية لحين مقارنة الأوضاع الثلاثة عمليًا (دقة + زمن + فهم).',
    warningIfNoVowelEvidenceAr:
      'تنبيه منهجي (Asadi, 2017): أثر التشكيل يعتمد على مستوى القارئ وطبيعة المهمة؛ أخطاء الصوامت وحدها لا تبرّر فرض التشكيل الكامل دون اختبار مقارنة فعلي.',
  };
}

export function renderMorphologicalPassage(
  rasd: RasdAnalysisResult,
  mode: DiacriticMode,
  highlightVisualDots: boolean,
  extraMorphMap?: Record<string, MorphologicalWordEntry>
): RenderedMorphWord[] {
  return rasd.words.map((aligned) => {
    const entry = lookupMorphologyEntry(aligned.expectedWord, extraMorphMap);
    const hasWordError =
      aligned.kind === 'phonetic_substitution' || aligned.kind === 'omission' || aligned.kind === 'transposition';

    let displayedText = entry.selectiveVoweled;
    if (mode === 'full') {
      displayedText = entry.fullVoweled;
    } else if (mode === 'reduced') {
      displayedText = entry.reducedVoweled;
    } else {
      displayedText = hasWordError || aligned.isHesitation ? entry.fullVoweled : entry.selectiveVoweled;
    }

    const rootLetterIndices = locateInterleavedRootIndices(
      displayedText,
      entry.rootRadicals,
      entry.prefixes,
      entry.suffixes
    );

    const units = parseArabicLetterUnits(displayedText);
    const dotHighlightIndices: number[] = [];
    if (highlightVisualDots) {
      const confusedTargets = new Set(
        (aligned.letterDiffs ?? [])
          .filter((d) => Boolean(d.visualDotGroupLabel))
          .map((d) => d.expectedChar)
      );
      units.forEach((u, idx) => {
        if (confusedTargets.has(u.baseChar) || (hasWordError && DOT_CONFUSABLE_CHARS.has(u.baseChar))) {
          dotHighlightIndices.push(idx);
        }
      });
    }

    return {
      ...entry,
      displayedText,
      rootLetterIndices,
      dotHighlightIndices,
    };
  });
}
