import React, { useMemo, useState, useRef } from 'react';
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Edit3,
  Eye,
  FlaskConical,
  HelpCircle,
  Layers,
  Link2,
  Mic,
  Play,
  RefreshCw,
  ShieldCheck,
  Square,
  Timer,
  Volume2,
} from 'lucide-react';
import { parseArabicLetterUnits, cleanArabicToken, normalizeForMatching } from './engine/arabicLinguistics';
import { analyzeReadingWithRasd, type RasdAnalysisResult, type SpokenTokenInput } from './engine/rasdAligner';
import {
  renderMorphologicalPassage,
  TEXTBOOK_PASSAGES,
  type DiacriticMode,
  type DiacriticModeTrialMetrics,
  type HomeDialectId,
  type MorphologicalWordEntry,
  type RenderedMorphWord,
} from './engine/mishkahMorphology';
import {
  synthesizeMufakkikEvidence,
  type VisualVerificationOutcome,
} from './engine/mufakkikEvidence';
import { MorphologyCard } from './components/MorphologyCard';
import { VisualVerificationCard } from './components/VisualVerificationCard';
import { ScientificDisclosurePanel } from './components/ScientificDisclosurePanel';
import { speakArabicClear, startMicWavRecording, type WavRecordingController } from './utils/wavRecorder';

function renderTokenWithHighlights(
  word: RenderedMorphWord,
  showRootHighlight: boolean,
  showDotHighlight: boolean,
  showSyllables: boolean
) {
  if (showSyllables && word.syllables.length > 1) {
    return (
      <span className="inline-flex items-center gap-0.5">
        {word.syllables.map((syl, idx) => (
          <span key={`${syl}-${idx}`} className={idx % 2 === 0 ? 'text-slate-900' : 'text-teal-700'}>
            {syl}
            {idx < word.syllables.length - 1 ? <span className="text-slate-300 mx-0.5 text-lg">·</span> : null}
          </span>
        ))}
      </span>
    );
  }

  const units = parseArabicLetterUnits(word.displayedText);
  const rootSet = new Set(word.rootLetterIndices);
  const dotSet = new Set(word.dotHighlightIndices);

  return (
    <span>
      {units.map((u) => {
        const isRoot = showRootHighlight && rootSet.has(u.baseIndex);
        const isDot = showDotHighlight && dotSet.has(u.baseIndex);
        return (
          <span
            key={u.baseIndex}
            className={`${isRoot ? 'text-teal-700 underline decoration-teal-400/70 decoration-2 underline-offset-8' : 'text-slate-900'} ${
              isDot ? 'bg-amber-100 text-amber-950 rounded px-0.5' : ''
            }`}
          >
            {u.baseChar + u.marks}
          </span>
        );
      })}
    </span>
  );
}

const MISCUE_META: Record<string, { label: string; pill: string; badge: string }> = {
  match: {
    label: 'مطابق',
    pill: 'border-slate-200 bg-white text-slate-800 hover:border-teal-300',
    badge: 'text-emerald-700',
  },
  phonetic_substitution: {
    label: 'استبدال صوتي',
    pill: 'border-rose-300 bg-rose-50/90 text-rose-950',
    badge: 'text-rose-700',
  },
  substitution: {
    label: 'استبدال صوتي',
    pill: 'border-rose-300 bg-rose-50/90 text-rose-950',
    badge: 'text-rose-700',
  },
  omission: {
    label: 'حذف / إسقاط',
    pill: 'border-orange-300 bg-orange-50/90 text-orange-950',
    badge: 'text-orange-700',
  },
  transposition: {
    label: 'تبديل ترتيب',
    pill: 'border-purple-300 bg-purple-50/90 text-purple-950',
    badge: 'text-purple-700',
  },
  repetition: {
    label: 'تكرار',
    pill: 'border-sky-300 bg-sky-50/90 text-sky-950',
    badge: 'text-sky-700',
  },
  hesitation: {
    label: 'توقف وتردد',
    pill: 'border-indigo-300 bg-indigo-50/90 text-indigo-950',
    badge: 'text-indigo-700',
  },
  uncertain_asr: {
    label: 'غير محسوم آليًا',
    pill: 'border-amber-300 bg-amber-50/80 text-amber-950',
    badge: 'text-amber-700',
  },
};

function sanitizeRasdPayload(raw: RasdAnalysisResult): RasdAnalysisResult {
  const words = (Array.isArray(raw.words) ? raw.words : []).map((w) => ({
    ...w,
    kind: (w.kind as string) === 'substitution' ? ('phonetic_substitution' as const) : w.kind,
    letterDiffs: Array.isArray(w.letterDiffs) ? w.letterDiffs : [],
    transpositions: Array.isArray(w.transpositions) ? w.transpositions : [],
    deletedChars: Array.isArray(w.deletedChars) ? w.deletedChars : [],
    insertedChars: Array.isArray(w.insertedChars) ? w.insertedChars : [],
    vowelDiffs: Array.isArray(w.vowelDiffs) ? w.vowelDiffs : [],
  }));
  return {
    ...raw,
    words,
    insertions: Array.isArray(raw.insertions) ? raw.insertions : [],
    phoneticSubstitutionsCount: raw.phoneticSubstitutionsCount ?? raw.substitutionsCount ?? 0,
    transpositionsCount: raw.transpositionsCount ?? words.filter((w) => w.kind === 'transposition').length,
    acousticModelDisclosureAr:
      raw.acousticModelDisclosureAr || 'لا يُعدّ كل اختلاف بين النص ومخرج المحرك خطأً مؤكدًا من الطفل.',
  };
}

const MODES_LIST: Array<{ mode: DiacriticMode; label: string }> = [
  { mode: 'full', label: 'تشكيل كامل' },
  { mode: 'selective', label: 'تشكيل انتقائي' },
  { mode: 'reduced', label: 'تشكيل مخفّف' },
];

const STEPS = [
  { id: 1 as const, title: 'النص والقراءة', sub: 'رَصْد' },
  { id: 2 as const, title: 'تحليل الأدلة', sub: 'مُفَكِّك' },
  { id: 3 as const, title: 'التكييف والصرف', sub: 'مِشكاة' },
  { id: 4 as const, title: 'التدريب والتحقّق', sub: 'الانتقال' },
];

export default function App() {
  const [activeView, setActiveView] = useState<'loop' | 'science'>('loop');
  const [activeStep, setActiveStep] = useState<1 | 2 | 3 | 4>(1);
  const [step2Tab, setStep2Tab] = useState<'evidence' | 'visual' | 'diglossia'>('evidence');

  // Step 1 state
  const [selectedPresetId, setSelectedPresetId] = useState(TEXTBOOK_PASSAGES[0].id);
  const activePreset = useMemo(
    () => TEXTBOOK_PASSAGES.find((p) => p.id === selectedPresetId) || TEXTBOOK_PASSAGES[0],
    [selectedPresetId]
  );
  const [passageText, setPassageText] = useState(TEXTBOOK_PASSAGES[0].text);
  const [editingPassage, setEditingPassage] = useState(false);
  const [showManualSpoken, setShowManualSpoken] = useState(false);
  const [customSpokenText, setCustomSpokenText] = useState('');
  const [homeDialect, setHomeDialect] = useState<HomeDialectId>('egyptian');

  // Audio & Rasd state
  const [recordingMode, setRecordingMode] = useState<'idle' | 'recording' | 'analyzing'>('idle');
  const [rereadMode, setRereadMode] = useState<'idle' | 'recording' | 'analyzing'>('idle');
  const recorderRef = useRef<WavRecordingController | null>(null);
  const [recordedAudioUrl, setRecordedAudioUrl] = useState<string | null>(null);
  const [rawPhonemesDisplay, setRawPhonemesDisplay] = useState<string[]>([]);
  const [showPhonemesRaw, setShowPhonemesRaw] = useState(false);
  const [rasdError, setRasdError] = useState('');
  const [rasdResult, setRasdResult] = useState<RasdAnalysisResult | null>(() =>
    analyzeReadingWithRasd(TEXTBOOK_PASSAGES[0].text, TEXTBOOK_PASSAGES[0].demos[0].spokenTokens, {
      asrProvider: TEXTBOOK_PASSAGES[0].demos[0].label,
      hasPhoneticAcousticLayer: true,
    })
  );
  const [morphMap, setMorphMap] = useState<Record<string, MorphologicalWordEntry>>({});

  // Step 2: Visual & Diglossia
  const [visualOutcome, setVisualOutcome] = useState<VisualVerificationOutcome | null>(null);
  const [meaningAnswers, setMeaningAnswers] = useState<Record<string, number>>({});
  const [inspectedRasdIdx, setInspectedRasdIdx] = useState<number | null>(null);

  // Step 3: Mishkah + A/B/C probe
  const [manualDiacriticMode, setManualDiacriticMode] = useState<DiacriticMode | null>(null);
  const [showRootHighlight, setShowRootHighlight] = useState(true);
  const [showSyllables, setShowSyllables] = useState(false);
  const [wideCrowdingSpacing, setWideCrowdingSpacing] = useState(true);
  const [fontSizePx, setFontSizePx] = useState(30);
  const [selectedWordIndex, setSelectedWordIndex] = useState<number | null>(null);
  const [showAbcTestPanel, setShowAbcTestPanel] = useState(false);
  const [abcTimerMode, setAbcTimerMode] = useState<DiacriticMode | null>(null);
  const abcStartRef = useRef<number>(0);
  const [abcErrorsDraft, setAbcErrorsDraft] = useState<Record<DiacriticMode, number>>({ full: 2, selective: 1, reduced: 3 });
  const [abcCompDraft, setAbcCompDraft] = useState<Record<DiacriticMode, boolean | null>>({ full: null, selective: null, reduced: null });
  const [diacriticTrials, setDiacriticTrials] = useState<DiacriticModeTrialMetrics[]>([]);

  // Step 4: Drills + Transfer + Re-read
  const [drillAnswers, setDrillAnswers] = useState<Record<string, number>>({});
  const [transferAnswers, setTransferAnswers] = useState<Record<string, number>>({});
  const [rereadResult, setRereadResult] = useState<RasdAnalysisResult | null>(null);

  const evidenceReport = useMemo(() => {
    if (!rasdResult) return null;
    const baseReport = synthesizeMufakkikEvidence(rasdResult, visualOutcome, morphMap, {
      homeDialect,
      diacriticTrials: diacriticTrials.length >= 2 ? diacriticTrials : undefined,
      diglossiaComprehensionScore: undefined,
    });
    const probeMap = new Map(baseReport.diglossiaProfile.meaningProbes.map((p) => [p.id, p]));
    let answered = 0;
    let correct = 0;
    for (const [id, pickIdx] of Object.entries(meaningAnswers)) {
      const p = probeMap.get(id);
      if (p) {
        answered++;
        if (p.options[pickIdx]?.isCorrect) correct++;
      }
    }
    if (answered === 0) return baseReport;
    return synthesizeMufakkikEvidence(rasdResult, visualOutcome, morphMap, {
      homeDialect,
      diacriticTrials: diacriticTrials.length >= 2 ? diacriticTrials : undefined,
      diglossiaComprehensionScore: { answered, correct },
    });
  }, [rasdResult, visualOutcome, morphMap, homeDialect, diacriticTrials, meaningAnswers]);

  const effectiveDiacriticMode: DiacriticMode =
    manualDiacriticMode || evidenceReport?.diacriticDecision.recommendedMode || 'selective';

  const renderedWords = useMemo(() => {
    if (!rasdResult) return [];
    const allowVisualDotColors = Boolean(
      visualOutcome?.completed && visualOutcome.sufficientTrials && visualOutcome.visualConfusionVerified
    );
    return renderMorphologicalPassage(rasdResult, effectiveDiacriticMode, allowVisualDotColors, morphMap);
  }, [rasdResult, effectiveDiacriticMode, visualOutcome, morphMap]);

  const fetchMorphologyForText = async (text: string) => {
    const words = text.trim().split(/\s+/).filter(Boolean);
    if (words.length === 0) return;
    try {
      const resp = await fetch('/api/mishkah/morphology', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ words }),
      });
      if (resp.ok) {
        const data = (await resp.json()) as { morphologyMap?: Record<string, MorphologicalWordEntry> };
        if (data.morphologyMap) {
          setMorphMap((prev) => ({ ...prev, ...data.morphologyMap }));
        }
      }
    } catch {
      // Local rule-based morphology runs offline cleanly
    }
  };

  const applyNewAnalysis = (rawResult: RasdAnalysisResult, isReread = false, rawPhonemes?: string[]) => {
    const result = sanitizeRasdPayload(rawResult);
    if (isReread) {
      setRereadResult(result);
      return;
    }
    setRasdResult(result);
    setRawPhonemesDisplay(rawPhonemes || []);
    setVisualOutcome(null);
    setMeaningAnswers({});
    setManualDiacriticMode(null);
    setDiacriticTrials([]);
    setSelectedWordIndex(null);
    setInspectedRasdIdx(null);
    setDrillAnswers({});
    setTransferAnswers({});
    setRereadResult(null);
    setActiveStep(2);
    void fetchMorphologyForText(result.referenceWords.join(' '));
  };

  const handleSelectPreset = (presetId: string) => {
    const found = TEXTBOOK_PASSAGES.find((p) => p.id === presetId);
    if (!found) return;
    setSelectedPresetId(presetId);
    setPassageText(found.text);
    setEditingPassage(false);
    setRecordedAudioUrl(null);
    const demo = found.demos[0];
    setRasdResult(
      sanitizeRasdPayload(
        analyzeReadingWithRasd(found.text, demo.spokenTokens, {
          asrProvider: demo.label,
          hasPhoneticAcousticLayer: true,
        })
      )
    );
  };

  const runTokensAnalysis = async (
    spokenTokens: SpokenTokenInput[],
    providerLabel: string,
    isReread = false,
    hasPhoneticLayer?: boolean
  ) => {
    setRasdError('');
    try {
      const resp = await fetch('/api/rasd/analyze-tokens', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          referenceText: passageText,
          spokenTokens,
          providerLabel,
          hasPhoneticAcousticLayer: hasPhoneticLayer,
        }),
      });
      if (resp.ok) {
        const data = (await resp.json()) as { analysis: RasdAnalysisResult };
        applyNewAnalysis(data.analysis, isReread);
        return;
      }
    } catch {
      // Local fallback
    }
    applyNewAnalysis(
      analyzeReadingWithRasd(passageText, spokenTokens, {
        asrProvider: providerLabel,
        hasPhoneticAcousticLayer: hasPhoneticLayer,
      }),
      isReread
    );
  };

  const handleStartMic = async (isReread = false) => {
    setRasdError('');
    try {
      recorderRef.current = await startMicWavRecording();
      if (isReread) setRereadMode('recording');
      else setRecordingMode('recording');
    } catch (err) {
      setRasdError(err instanceof Error ? err.message : 'تعذّر فتح الميكروفون.');
    }
  };

  const handleStopMic = async (isReread = false) => {
    if (!recorderRef.current) return;
    if (isReread) setRereadMode('analyzing');
    else setRecordingMode('analyzing');
    setRasdError('');
    try {
      const { wavBase64, wavObjectUrl } = await recorderRef.current.stop();
      recorderRef.current = null;
      if (!isReread) {
        if (recordedAudioUrl) URL.revokeObjectURL(recordedAudioUrl);
        setRecordedAudioUrl(wavObjectUrl);
      }

      const resp = await fetch('/api/rasd/analyze-audio', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          referenceText: passageText,
          audioWavBase64: wavBase64,
          homeDialect,
        }),
      });
      const data = (await resp.json().catch(() => ({}))) as {
        analysis?: RasdAnalysisResult;
        rawPhonemes?: Array<{ token: string }>;
        error?: string;
      };
      if (!resp.ok || !data.analysis) {
        setRasdError(data.error || 'تعذّر تحليل الصوت؛ جرّب التسجيل مجددًا أو استخدم عينة جاهزة.');
      } else {
        const tokensOnly = Array.isArray(data.rawPhonemes) ? data.rawPhonemes.map((p) => p.token) : [];
        applyNewAnalysis(data.analysis, isReread, tokensOnly);
      }
    } catch {
      setRasdError('تعذّر الاتصال بخادم الفونيمات.');
    } finally {
      if (isReread) setRereadMode('idle');
      else setRecordingMode('idle');
    }
  };

  const handleAnalyzeCustomSpoken = () => {
    const tokens = customSpokenText
      .trim()
      .split(/\s+/)
      .map((w) => cleanArabicToken(w))
      .filter(Boolean)
      .map((text) => ({ text, confidence: 0.9 }));
    if (tokens.length === 0) return;
    setRecordedAudioUrl(null);
    void runTokensAnalysis(tokens, 'فحص نصي تفاعلي (بدون طبقة فونيمات صوتية)', false, false);
  };

  const handleToggleAbcModeTimer = (mode: DiacriticMode) => {
    if (abcTimerMode === mode) {
      const elapsedSec = Math.max(1.5, Number(((performance.now() - abcStartRef.current) / 1000).toFixed(1)));
      const wordCount = Math.max(1, rasdResult?.referenceWords.length || 13);
      const errCount = Math.max(0, Math.min(wordCount, abcErrorsDraft[mode] || 0));
      const acc = Math.round(((wordCount - errCount) / wordCount) * 100);
      const compOk = abcCompDraft[mode] === true ? 100 : abcCompDraft[mode] === false ? 0 : 75;
      setDiacriticTrials((prev) => {
        const filtered = prev.filter((x) => x.mode !== mode);
        return [
          ...filtered,
          {
            mode,
            accuracyPercent: acc,
            readingTimeSec: elapsedSec,
            errorsCount: errCount,
            comprehensionScorePercent: compOk,
          },
        ];
      });
      setAbcTimerMode(null);
    } else {
      setManualDiacriticMode(mode);
      abcStartRef.current = performance.now();
      setAbcTimerMode(mode);
    }
  };

  const firstStruggledIndex = rasdResult?.words.findIndex((w) =>
    ['phonetic_substitution', 'omission', 'transposition', 'hesitation'].includes(w.kind)
  );
  const inspectedWord =
    selectedWordIndex !== null
      ? renderedWords[selectedWordIndex]
      : firstStruggledIndex !== undefined && firstStruggledIndex >= 0
        ? renderedWords[firstStruggledIndex]
        : renderedWords[0];

  const inspectedRasdWord =
    rasdResult && inspectedRasdIdx !== null
      ? rasdResult.words[inspectedRasdIdx]
      : rasdResult && firstStruggledIndex !== undefined && firstStruggledIndex >= 0
        ? rasdResult.words[firstStruggledIndex]
        : null;

  const totalFlaggedErrors = rasdResult
    ? rasdResult.phoneticSubstitutionsCount + rasdResult.omissionsCount + rasdResult.transpositionsCount
    : 0;

  return (
    <div className="min-h-screen flex flex-col" dir="rtl">
      {/* Clean Minimal Navbar */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/95 backdrop-blur">
        <div className="mx-auto max-w-5xl px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-teal-700 text-white grid place-items-center font-black text-lg shadow-2xs">
              م
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base sm:text-lg font-black text-slate-900 tracking-tight">مُفَكِّك</h1>
                <span className="hidden sm:inline-block text-[11px] font-bold px-2 py-0.5 rounded-md bg-slate-100 text-slate-600">
                  ADC 2026
                </span>
              </div>
              <p className="text-[11px] text-slate-500 hidden sm:block">
                تحليل القراءة العربية وتكييف النص بالذكاء الاصطناعي الفونيمي
              </p>
            </div>
          </div>

          <nav className="inline-flex rounded-xl bg-slate-100 p-1 gap-1">
            <button
              type="button"
              onClick={() => setActiveView('loop')}
              className={`px-3.5 py-1.5 rounded-lg text-xs font-bold cursor-pointer transition-all ${
                activeView === 'loop' ? 'bg-white text-teal-800 shadow-2xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              التجربة التفاعلية
            </button>
            <button
              type="button"
              onClick={() => setActiveView('science')}
              className={`px-3.5 py-1.5 rounded-lg text-xs font-bold cursor-pointer transition-all ${
                activeView === 'science' ? 'bg-white text-indigo-800 shadow-2xs' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              الأساس العلمي والإفصاح
            </button>
          </nav>
        </div>
      </header>

      <main className="flex-1 mx-auto w-full max-w-5xl px-4 sm:px-6 py-6 sm:py-8 space-y-6">
        {activeView === 'science' ? (
          <ScientificDisclosurePanel />
        ) : (
          <>
            {/* Interactive 4-Step Progress Stepper */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
              {STEPS.map((step) => {
                const isActive = activeStep === step.id;
                const isDone = activeStep > step.id;
                return (
                  <button
                    key={step.id}
                    type="button"
                    onClick={() => setActiveStep(step.id)}
                    className={`flex items-center gap-2.5 rounded-2xl border px-3.5 py-2.5 text-right cursor-pointer transition-all ${
                      isActive
                        ? 'border-teal-600 bg-teal-700 text-white shadow-xs'
                        : isDone
                          ? 'border-teal-200 bg-white text-slate-800 hover:border-teal-400'
                          : 'border-slate-200 bg-white text-slate-500 hover:border-slate-300'
                    }`}
                  >
                    <span
                      className={`w-6 h-6 rounded-full text-xs font-black grid place-items-center shrink-0 ${
                        isActive
                          ? 'bg-white text-teal-800'
                          : isDone
                            ? 'bg-teal-100 text-teal-800'
                            : 'bg-slate-100 text-slate-500'
                      }`}
                    >
                      {isDone ? <Check className="w-3.5 h-3.5" /> : step.id}
                    </span>
                    <div className="min-w-0">
                      <div className="text-xs font-black truncate">{step.title}</div>
                      <div className={`text-[10px] font-semibold ${isActive ? 'text-teal-100' : 'text-slate-400'}`}>
                        {step.sub}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>

            {/* ==================== STEP 1: READING & CAPTURE ==================== */}
            {activeStep === 1 && (
              <section className="rounded-3xl border border-slate-200 bg-white p-6 sm:p-8 shadow-xs space-y-6">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-xl font-black text-slate-900">اقرأ الفقرة المدرسية بصوتك</h2>
                    <p className="text-xs text-slate-500 mt-0.5">
                      يستمع محرّك «رَصْد» الفونيمي إلى القراءة ويقيس المخارج والحركات والتوقفات دون تصحيح تلقائي للأخطاء.
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {TEXTBOOK_PASSAGES.map((preset) => (
                      <button
                        key={preset.id}
                        type="button"
                        onClick={() => handleSelectPreset(preset.id)}
                        className={`px-3 py-1.5 rounded-xl text-xs font-bold border cursor-pointer transition-colors ${
                          selectedPresetId === preset.id
                            ? 'bg-teal-50 border-teal-500 text-teal-900'
                            : 'bg-slate-50 border-slate-200 text-slate-600 hover:bg-slate-100'
                        }`}
                      >
                        {preset.gradeLabel}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Calm Warm-Paper Reading Sheet */}
                <div className="rounded-2xl border border-amber-200/70 paper-surface p-6 sm:p-8 space-y-4">
                  <div className="flex items-center justify-between text-xs text-slate-500">
                    <span className="font-bold text-slate-700">{activePreset.titleAr}</span>
                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        onClick={() => void speakArabicClear(passageText, 'normal')}
                        className="inline-flex items-center gap-1 font-bold text-teal-700 hover:text-teal-900 cursor-pointer"
                      >
                        <Volume2 className="w-3.5 h-3.5" /> استماع
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditingPassage((v) => !v)}
                        className="inline-flex items-center gap-1 font-bold text-slate-500 hover:text-slate-800 cursor-pointer"
                      >
                        <Edit3 className="w-3.5 h-3.5" /> {editingPassage ? 'إنهاء التعديل' : 'تعديل النص'}
                      </button>
                    </div>
                  </div>

                  {editingPassage ? (
                    <textarea
                      rows={3}
                      value={passageText}
                      onChange={(e) => setPassageText(e.target.value)}
                      className="w-full rounded-xl border border-slate-300 bg-white p-4 text-2xl font-bold leading-relaxed arabic-reading-text text-slate-900 focus:outline-none focus:ring-2 focus:ring-teal-500"
                    />
                  ) : (
                    <p className="text-2xl sm:text-3xl font-bold leading-[2.3] text-slate-900 arabic-reading-text">
                      {passageText}
                    </p>
                  )}
                </div>

                {/* Primary Recording Action Bar */}
                <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl bg-slate-50 border border-slate-200 p-4">
                  <div className="flex flex-wrap items-center gap-3">
                    {recordingMode !== 'recording' ? (
                      <button
                        type="button"
                        disabled={recordingMode === 'analyzing'}
                        onClick={() => void handleStartMic(false)}
                        className="inline-flex items-center gap-2.5 px-6 py-3 rounded-xl bg-teal-700 hover:bg-teal-800 text-white text-sm font-black shadow-xs cursor-pointer disabled:opacity-60 transition-colors"
                      >
                        <Mic className="w-4 h-4" />
                        <span>{recordingMode === 'analyzing' ? 'جارٍ تحليل الصوتيات…' : 'ابدأ القراءة بالميكروفون'}</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => void handleStopMic(false)}
                        className="inline-flex items-center gap-2.5 px-6 py-3 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-sm font-black cursor-pointer animate-pulse"
                      >
                        <Square className="w-4 h-4" />
                        <span>إيقاف وتحليل القراءة</span>
                      </button>
                    )}

                    <label className="inline-flex items-center gap-2 text-xs font-bold text-slate-600 bg-white border border-slate-200 rounded-xl px-3 py-2">
                      <span>اللهجة:</span>
                      <select
                        value={homeDialect}
                        onChange={(e) => setHomeDialect(e.target.value as HomeDialectId)}
                        className="bg-transparent text-slate-900 font-bold focus:outline-none cursor-pointer"
                      >
                        <option value="egyptian">مصرية</option>
                        <option value="gulf">خليجية / الجزيرة</option>
                        <option value="levantine">شامية</option>
                        <option value="maghrebi">مغاربية</option>
                        <option value="general">فصحى عامة</option>
                      </select>
                    </label>
                  </div>

                  {recordedAudioUrl && (
                    <audio controls src={recordedAudioUrl} className="h-9 max-w-[240px]" />
                  )}
                </div>

                {rasdError && (
                  <p className="text-xs text-rose-700 font-bold bg-rose-50 border border-rose-200 rounded-xl px-4 py-2.5" role="alert">
                    {rasdError}
                  </p>
                )}

                {/* Compact Jury Preset Strip */}
                <div className="pt-2 border-t border-slate-100 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-bold text-slate-500">أو اختبر فورًا بعينة معيارية جاهزة للتحكيم:</span>
                    <button
                      type="button"
                      onClick={() => setShowManualSpoken((v) => !v)}
                      className="text-xs font-bold text-slate-500 hover:text-teal-700 inline-flex items-center gap-1 cursor-pointer"
                    >
                      <span>إدخال نطق يدوي</span>
                      {showManualSpoken ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                    </button>
                  </div>

                  <div className="grid sm:grid-cols-2 gap-2.5">
                    {activePreset.demos.map((demo) => (
                      <button
                        key={demo.id}
                        type="button"
                        onClick={() => {
                          setRecordedAudioUrl(null);
                          void runTokensAnalysis(demo.spokenTokens, demo.label, false, true);
                        }}
                        className="text-right rounded-xl border border-slate-200 bg-slate-50/70 hover:bg-teal-50/50 hover:border-teal-300 px-4 py-3 cursor-pointer transition-colors"
                      >
                        <div className="text-xs font-black text-slate-800">{demo.label}</div>
                        <div className="text-[11px] text-slate-500 mt-0.5 line-clamp-1">{demo.description}</div>
                      </button>
                    ))}
                  </div>

                  {showManualSpoken && (
                    <div className="flex gap-2 pt-1">
                      <input
                        type="text"
                        value={customSpokenText}
                        onChange={(e) => setCustomSpokenText(e.target.value)}
                        placeholder="اكتب القراءة كما نُطقت لاختبار مصفوفة التصنيف…"
                        className="flex-1 rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs focus:outline-none focus:ring-2 focus:ring-teal-500"
                      />
                      <button
                        type="button"
                        onClick={handleAnalyzeCustomSpoken}
                        className="px-4 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-xs font-bold cursor-pointer"
                      >
                        تحليل
                      </button>
                    </div>
                  )}
                </div>
              </section>
            )}

            {/* ==================== STEP 2: RASD & MUFAKKIK EVIDENCE ==================== */}
            {activeStep === 2 && rasdResult && evidenceReport && (
              <section className="space-y-5">
                {/* 4 Executive KPI Cards */}
                <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                  <div className="rounded-2xl border border-slate-200 bg-white p-4">
                    <div className="text-[11px] font-bold text-slate-500">الدقة المؤكدة</div>
                    <div className="text-2xl font-black text-teal-800 mt-1">
                      {Math.round(rasdResult.verifiedAccuracyRatio * 100)}٪
                    </div>
                    <div className="text-[11px] text-slate-500 mt-0.5">
                      {rasdResult.confirmedCorrectCount} من {rasdResult.words.length} كلمات
                    </div>
                  </div>

                  <div className="rounded-2xl border border-slate-200 bg-white p-4">
                    <div className="text-[11px] font-bold text-slate-500">الاختلافات المصنّفة</div>
                    <div className="text-2xl font-black text-slate-900 mt-1">{totalFlaggedErrors}</div>
                    <div className="text-[11px] text-slate-500 mt-0.5 flex flex-wrap gap-x-2">
                      {rasdResult.phoneticSubstitutionsCount > 0 && <span>استبدال: {rasdResult.phoneticSubstitutionsCount}</span>}
                      {rasdResult.omissionsCount > 0 && <span>حذف: {rasdResult.omissionsCount}</span>}
                      {rasdResult.transpositionsCount > 0 && <span>تبديل: {rasdResult.transpositionsCount}</span>}
                      {rasdResult.hesitationsCount > 0 && <span>توقف: {rasdResult.hesitationsCount}</span>}
                      {totalFlaggedErrors === 0 && rasdResult.hesitationsCount === 0 && <span>لا توجد أخطاء مؤكدة</span>}
                    </div>
                  </div>

                  <div className="rounded-2xl border border-slate-200 bg-white p-4">
                    <div className="text-[11px] font-bold text-slate-500">غير محسوم آليًا</div>
                    <div className="text-2xl font-black text-amber-700 mt-1">{rasdResult.uncertainCount}</div>
                    <div className="text-[11px] text-slate-500 mt-0.5">محميّة — لا تُحسب خطأً</div>
                  </div>

                  <div className="rounded-2xl border border-slate-200 bg-white p-4">
                    <div className="text-[11px] font-bold text-slate-500">موثوقية الصوت (CTC)</div>
                    <div className="text-2xl font-black text-indigo-800 mt-1">
                      {Math.round(rasdResult.asrReliabilityScore * 100)}٪
                    </div>
                    <div className="text-[11px] text-slate-500 mt-0.5 truncate" title={rasdResult.asrProvider}>
                      {rasdResult.audioMetrics ? `المدة ${rasdResult.audioMetrics.durationSec}ث` : 'عينة معيارية'}
                    </div>
                  </div>
                </div>

                {/* Clean Word Heatmap + Inspector Bar */}
                <div className="rounded-3xl border border-slate-200 bg-white p-5 sm:p-6 shadow-xs space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h2 className="text-base font-black text-slate-900">خريطة القراءة كلمةً بكلمة</h2>
                    <div className="flex items-center gap-2">
                      {recordedAudioUrl && <audio controls src={recordedAudioUrl} className="h-7 max-w-[190px]" />}
                      {rawPhonemesDisplay.length > 0 && (
                        <button
                          type="button"
                          onClick={() => setShowPhonemesRaw((v) => !v)}
                          className="px-2.5 py-1 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 text-[11px] font-bold text-slate-600 cursor-pointer"
                        >
                          {showPhonemesRaw ? 'إخفاء الفونيمات' : `الفونيمات الخام (${rawPhonemesDisplay.length})`}
                        </button>
                      )}
                    </div>
                  </div>

                  {showPhonemesRaw && rawPhonemesDisplay.length > 0 && (
                    <div className="font-mono text-[11px] bg-slate-50 border border-slate-200 rounded-xl p-2.5 text-left text-slate-600" dir="ltr">
                      {rawPhonemesDisplay.join(' ')}
                    </div>
                  )}

                  <div className="flex flex-wrap gap-2">
                    {rasdResult.words.map((w, idx) => {
                      const meta = MISCUE_META[w.kind] || MISCUE_META.match;
                      const isSelected = inspectedRasdIdx === idx;
                      const showObserved =
                        w.kind !== 'match' &&
                        w.observedWord &&
                        cleanArabicToken(w.observedWord) !== cleanArabicToken(w.expectedWord) &&
                        (normalizeForMatching(w.observedWord) !== normalizeForMatching(w.expectedWord) || w.diacriticMismatch);
                      return (
                        <button
                          key={`${w.expectedWord}-${idx}`}
                          type="button"
                          onClick={() => {
                            setInspectedRasdIdx(idx);
                            setSelectedWordIndex(idx);
                          }}
                          className={`rounded-xl border px-3.5 py-2 text-right cursor-pointer transition-all ${meta.pill} ${
                            isSelected ? 'ring-2 ring-teal-600' : ''
                          }`}
                        >
                          <div className="text-lg font-black arabic-reading-text leading-snug">{w.expectedWord}</div>
                          {w.kind === 'match' ? (
                            <div className="text-[10px] font-bold text-emerald-700 mt-0.5">
                              مطابق ✓ · {Math.round(w.asrConfidence * 100)}٪
                            </div>
                          ) : (
                            <div className={`text-[10px] font-bold mt-0.5 ${meta.badge}`}>
                              {meta.label}
                              {showObserved ? ` «${w.observedWord}»` : ''}
                              {w.isHesitation ? ` · ${(w.hesitationPauseMs / 1000).toFixed(1)}ث` : ''}
                            </div>
                          )}
                        </button>
                      );
                    })}
                  </div>

                  {inspectedRasdWord && (
                    <div className="rounded-xl bg-slate-50 border border-slate-200 px-4 py-3 text-xs flex flex-wrap items-center justify-between gap-2">
                      <div className="space-y-0.5">
                        <span className="font-black text-slate-900 arabic-reading-text text-sm">
                          «{inspectedRasdWord.expectedWord}»
                        </span>
                        <span className="text-slate-400 mx-2">|</span>
                        <span className="text-slate-700 font-semibold">{inspectedRasdWord.reasoningAr}</span>
                      </div>
                      <span className="text-[11px] font-bold text-slate-500">
                        ثقة: {Math.round(inspectedRasdWord.asrConfidence * 100)}٪
                        {typeof inspectedRasdWord.phonemeAccuracy === 'number'
                          ? ` · تطابق الفونيمات: ${Math.round(inspectedRasdWord.phonemeAccuracy * 100)}٪`
                          : ''}
                      </span>
                    </div>
                  )}
                </div>

                {/* Organized Sub-Tabs for Evidence, Visual Battery, and Diglossia (Zero Wall-of-Text!) */}
                <div className="rounded-3xl border border-slate-200 bg-white p-5 sm:p-6 shadow-xs space-y-5">
                  <div className="flex flex-wrap items-center gap-2 border-b border-slate-100 pb-3">
                    {(
                      [
                        ['evidence', 'الأدلة والفصل العلمي'],
                        ['visual', `التحقّق البصري (${visualOutcome?.completed ? 'مكتمل ✓' : '١٢ بندًا'})`],
                        ['diglossia', 'الازدواجية ومعنى المفردات'],
                      ] as const
                    ).map(([id, label]) => (
                      <button
                        key={id}
                        type="button"
                        onClick={() => setStep2Tab(id)}
                        className={`px-3.5 py-2 rounded-xl text-xs font-bold cursor-pointer transition-colors ${
                          step2Tab === id
                            ? 'bg-teal-700 text-white'
                            : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>

                  {step2Tab === 'evidence' && (
                    <div className="grid md:grid-cols-2 gap-4">
                      <div className="space-y-2.5">
                        <h3 className="text-xs font-black text-emerald-900 flex items-center gap-1.5">
                          <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                          <span>ما رصده النظام بدليل واضح</span>
                        </h3>
                        {evidenceReport.confirmedObservations.length === 0 ? (
                          <p className="text-xs text-slate-500 rounded-xl bg-slate-50 p-3">لم تُرصد اختلافات مؤكدة في هذه العينة.</p>
                        ) : (
                          evidenceReport.confirmedObservations.map((obs) => (
                            <div key={obs.id} className="rounded-xl bg-emerald-50/50 border border-emerald-200/80 p-3.5 text-xs space-y-1">
                              <strong className="text-slate-900 block">{obs.titleAr}</strong>
                              <p className="text-slate-600 leading-relaxed">{obs.detailAr}</p>
                            </div>
                          ))
                        )}
                      </div>

                      <div className="space-y-2.5">
                        <h3 className="text-xs font-black text-amber-900 flex items-center gap-1.5">
                          <HelpCircle className="w-4 h-4 text-amber-600" />
                          <span>حدود الاستنتاج (ما لم يُجزم به)</span>
                        </h3>
                        {evidenceReport.unconfirmedHypotheses.map((hyp) => (
                          <div key={hyp.id} className="rounded-xl bg-amber-50/50 border border-amber-200/80 p-3.5 text-xs space-y-1">
                            <strong className="text-slate-900 block">{hyp.titleAr}</strong>
                            <p className="text-slate-600 leading-relaxed">{hyp.detailAr}</p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {step2Tab === 'visual' && (
                    <VisualVerificationCard
                      probes={evidenceReport.visualProbes}
                      outcome={visualOutcome}
                      onComplete={(outcome) => setVisualOutcome(outcome)}
                    />
                  )}

                  {step2Tab === 'diglossia' && (
                    <div className="space-y-4">
                      <p className="text-xs text-slate-600 leading-relaxed">
                        {evidenceReport.diglossiaProfile.measuredNoteAr}
                      </p>

                      <div className="grid md:grid-cols-3 gap-3 text-xs">
                        <div className="rounded-xl bg-emerald-50/40 border border-emerald-200 p-3 space-y-1">
                          <strong className="text-emerald-900 block">مشتركة ومألوفة يوميًا</strong>
                          <p className="text-slate-800 font-bold arabic-reading-text">
                            {evidenceReport.diglossiaProfile.sharedEverydayWords.join(' · ') || '—'}
                          </p>
                        </div>
                        <div className="rounded-xl bg-amber-50/40 border border-amber-200 p-3 space-y-1">
                          <strong className="text-amber-950 block">فصيحة رسمية أقل تداولًا</strong>
                          <p className="text-slate-800 font-bold arabic-reading-text">
                            {evidenceReport.diglossiaProfile.formalAcademicWords.join(' · ') || '—'}
                          </p>
                        </div>
                        <div className="rounded-xl bg-sky-50/40 border border-sky-200 p-3 space-y-1">
                          <strong className="text-sky-900 block">تباين صوتي/صرفي</strong>
                          <p className="text-slate-800 font-bold arabic-reading-text">
                            {evidenceReport.diglossiaProfile.phoneticMorphGapWords.map((x) => x.word).join(' · ') || '—'}
                          </p>
                        </div>
                      </div>

                      {evidenceReport.diglossiaProfile.meaningProbes.length > 0 && (
                        <div className="grid md:grid-cols-3 gap-3 pt-1">
                          {evidenceReport.diglossiaProfile.meaningProbes.map((probe) => {
                            const picked = meaningAnswers[probe.id];
                            return (
                              <div key={probe.id} className="rounded-xl bg-slate-50 border border-slate-200 p-3 space-y-2 text-xs">
                                <p className="font-bold text-slate-800">{probe.promptAr}</p>
                                <div className="space-y-1">
                                  {probe.options.map((opt, idx) => (
                                    <button
                                      key={opt.text}
                                      type="button"
                                      onClick={() => setMeaningAnswers((prev) => ({ ...prev, [probe.id]: idx }))}
                                      className={`w-full text-right px-2.5 py-1.5 rounded-lg border text-xs font-bold cursor-pointer ${
                                        picked === idx
                                          ? opt.isCorrect
                                            ? 'bg-emerald-100 border-emerald-500 text-emerald-950'
                                            : 'bg-rose-100 border-rose-500 text-rose-950'
                                          : 'bg-white border-slate-200 hover:border-teal-400 text-slate-700'
                                      }`}
                                    >
                                      {opt.text}
                                    </button>
                                  ))}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </section>
            )}

            {/* ==================== STEP 3: MISHKAH ADAPTATION & MORPHOLOGY ==================== */}
            {activeStep === 3 && rasdResult && evidenceReport && (
              <section className="space-y-5">
                <div className="rounded-3xl border border-slate-200 bg-white p-5 sm:p-6 shadow-xs space-y-5">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <h2 className="text-lg font-black text-slate-900">النص المكيَّف «مِشكاة»</h2>
                        <span
                          className={`text-[11px] font-bold px-2.5 py-0.5 rounded-full border ${
                            evidenceReport.diacriticDecision.empiricallyTested
                              ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                              : 'bg-amber-50 border-amber-200 text-amber-900'
                          }`}
                        >
                          {evidenceReport.diacriticDecision.empiricallyTested ? 'مُثبَت تجريبيًا (A/B/C)' : 'فرضية أولية'}
                        </span>
                      </div>
                      <p className="text-xs text-slate-500 mt-1">{evidenceReport.diacriticDecision.reasonAr}</p>
                    </div>

                    <button
                      type="button"
                      onClick={() => setShowAbcTestPanel((v) => !v)}
                      className="px-3.5 py-2 rounded-xl bg-indigo-50 hover:bg-indigo-100 border border-indigo-200 text-indigo-900 text-xs font-bold cursor-pointer inline-flex items-center gap-1.5"
                    >
                      <Timer className="w-3.5 h-3.5" />
                      <span>{showAbcTestPanel ? 'إغلاق اختبار A/B/C' : 'مقارنة الأوضاع الثلاثة فعليًا'}</span>
                    </button>
                  </div>

                  {showAbcTestPanel && (
                    <div className="rounded-2xl border border-indigo-200 bg-indigo-50/40 p-4 grid md:grid-cols-3 gap-3 text-xs">
                      {MODES_LIST.map(({ mode, label }) => {
                        const isTiming = abcTimerMode === mode;
                        const compQ = activePreset.comprehensionQuestions[mode];
                        const recorded = diacriticTrials.find((t) => t.mode === mode);
                        return (
                          <div key={mode} className="rounded-xl bg-white border border-slate-200 p-3.5 space-y-2.5">
                            <div className="flex items-center justify-between">
                              <strong className="text-slate-900">{label}</strong>
                              {recorded && (
                                <span className="text-[10px] font-bold text-emerald-700">
                                  {recorded.accuracyPercent}٪ · {recorded.readingTimeSec}ث
                                </span>
                              )}
                            </div>
                            <div className="flex items-center gap-2">
                              <span className="text-[11px] text-slate-500">الأخطاء:</span>
                              <input
                                type="number"
                                min={0}
                                max={30}
                                value={abcErrorsDraft[mode]}
                                onChange={(e) => setAbcErrorsDraft((p) => ({ ...p, [mode]: Number(e.target.value) }))}
                                className="w-14 rounded-lg border border-slate-300 px-2 py-0.5 text-xs font-bold"
                              />
                            </div>
                            <div className="space-y-1">
                              <span className="text-[11px] font-semibold text-slate-600 block">{compQ.promptAr}</span>
                              <div className="flex flex-wrap gap-1">
                                {compQ.options.map((opt) => (
                                  <button
                                    key={opt.text}
                                    type="button"
                                    onClick={() => setAbcCompDraft((p) => ({ ...p, [mode]: opt.isCorrect }))}
                                    className={`px-2 py-1 rounded-lg border text-[11px] font-bold cursor-pointer ${
                                      abcCompDraft[mode] === opt.isCorrect
                                        ? opt.isCorrect
                                          ? 'bg-emerald-100 border-emerald-500 text-emerald-900'
                                          : 'bg-rose-100 border-rose-500 text-rose-900'
                                        : 'bg-slate-50 border-slate-200 text-slate-700'
                                    }`}
                                  >
                                    {opt.text}
                                  </button>
                                ))}
                              </div>
                            </div>
                            <button
                              type="button"
                              onClick={() => handleToggleAbcModeTimer(mode)}
                              className={`w-full py-1.5 rounded-lg text-xs font-bold cursor-pointer inline-flex items-center justify-center gap-1 ${
                                isTiming ? 'bg-rose-600 text-white animate-pulse' : 'bg-indigo-600 hover:bg-indigo-700 text-white'
                              }`}
                            >
                              <Play className="w-3 h-3" />
                              <span>{isTiming ? 'إيقاف وحفظ' : 'قياس الزمن'}</span>
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {/* Single Compact Control Bar */}
                  <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl bg-slate-50 border border-slate-200 p-3">
                    <div className="inline-flex rounded-xl bg-white border border-slate-200 p-1 gap-1">
                      {MODES_LIST.map(({ mode, label }) => {
                        const isRecommended = evidenceReport.diacriticDecision.recommendedMode === mode;
                        const active = effectiveDiacriticMode === mode;
                        return (
                          <button
                            key={mode}
                            type="button"
                            onClick={() => setManualDiacriticMode(mode)}
                            className={`px-3 py-1.5 rounded-lg text-xs font-bold cursor-pointer transition-colors ${
                              active ? 'bg-teal-700 text-white' : 'text-slate-600 hover:bg-slate-100'
                            }`}
                          >
                            {label}
                            {isRecommended ? ' ★' : ''}
                          </button>
                        );
                      })}
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5 text-xs font-bold">
                      <button
                        type="button"
                        onClick={() => setShowRootHighlight((v) => !v)}
                        className={`px-3 py-1.5 rounded-xl border cursor-pointer inline-flex items-center gap-1 ${
                          showRootHighlight ? 'bg-teal-50 border-teal-400 text-teal-900' : 'bg-white border-slate-200 text-slate-600'
                        }`}
                      >
                        <Layers className="w-3.5 h-3.5" /> الجذر
                      </button>
                      <button
                        type="button"
                        onClick={() => setShowSyllables((v) => !v)}
                        className={`px-3 py-1.5 rounded-xl border cursor-pointer inline-flex items-center gap-1 ${
                          showSyllables ? 'bg-sky-50 border-sky-400 text-sky-900' : 'bg-white border-slate-200 text-slate-600'
                        }`}
                      >
                        <BookOpen className="w-3.5 h-3.5" /> المقاطع
                      </button>
                      <button
                        type="button"
                        onClick={() => setWideCrowdingSpacing((v) => !v)}
                        className={`px-3 py-1.5 rounded-xl border cursor-pointer inline-flex items-center gap-1 ${
                          wideCrowdingSpacing ? 'bg-indigo-50 border-indigo-400 text-indigo-900' : 'bg-white border-slate-200 text-slate-600'
                        }`}
                      >
                        <Eye className="w-3.5 h-3.5" /> تباعد
                      </button>
                      <input
                        type="range"
                        min={24}
                        max={40}
                        step={2}
                        value={fontSizePx}
                        onChange={(e) => setFontSizePx(Number(e.target.value))}
                        aria-label="حجم الخط"
                        className="w-20 accent-teal-700 cursor-pointer"
                      />
                    </div>
                  </div>

                  {/* Calm Reading Paper */}
                  <div
                    className={`rounded-2xl border border-amber-200/80 paper-surface p-6 sm:p-8 arabic-reading-text transition-all ${
                      wideCrowdingSpacing ? 'leading-[2.6] tracking-wide' : 'leading-[2.1]'
                    }`}
                    style={{ fontSize: `${fontSizePx}px`, wordSpacing: wideCrowdingSpacing ? '0.45em' : '0.15em' }}
                  >
                    <div className="flex flex-wrap gap-x-4 gap-y-2.5">
                      {renderedWords.map((w, idx) => {
                        const aligned = rasdResult.words[idx];
                        const struggled =
                          aligned &&
                          ['phonetic_substitution', 'omission', 'transposition', 'hesitation'].includes(aligned.kind);
                        const isSelected = selectedWordIndex === idx || (selectedWordIndex === null && idx === (firstStruggledIndex ?? 0));
                        return (
                          <button
                            key={`${w.word}-${idx}`}
                            type="button"
                            onClick={() => setSelectedWordIndex(idx)}
                            className={`rounded-xl px-2.5 py-0.5 transition-all cursor-pointer font-bold ${
                              struggled ? 'bg-amber-100/70 border-b-2 border-amber-400' : 'hover:bg-slate-100/80'
                            } ${isSelected ? 'ring-2 ring-teal-600 bg-teal-50/70' : ''}`}
                          >
                            {renderTokenWithHighlights(
                              w,
                              showRootHighlight,
                              Boolean(visualOutcome?.completed && visualOutcome.sufficientTrials && visualOutcome.visualConfusionVerified),
                              showSyllables
                            )}
                          </button>
                        );
                      })}
                    </div>
                    <p className="text-[11px] font-sans text-slate-400 mt-4">
                      انقر على أي كلمة لعرض تفكيكها الصرفي والصوتي أدناه.
                    </p>
                  </div>
                </div>

                {inspectedWord && <MorphologyCard word={inspectedWord} />}
              </section>
            )}

            {/* ==================== STEP 4: TRACEABLE DRILLS & RE-READ ==================== */}
            {activeStep === 4 && rasdResult && evidenceReport && (
              <section className="space-y-5">
                <div className="grid md:grid-cols-2 gap-4">
                  {evidenceReport.microDrills.map((drill) => {
                    const pickedIdx = drillAnswers[drill.id];
                    return (
                      <div key={drill.id} className="rounded-3xl border border-slate-200 bg-white p-5 shadow-xs space-y-4 flex flex-col justify-between">
                        <div className="space-y-3">
                          <div className="flex items-center justify-between gap-2">
                            <span className="inline-flex items-center gap-1.5 text-xs font-bold text-teal-800">
                              <FlaskConical className="w-3.5 h-3.5" />
                              {drill.modality === 'morphological'
                                ? 'تدريب الوعي الصرفي'
                                : drill.modality === 'transposition'
                                  ? 'تدريب تتابع الحروف'
                                  : drill.modality === 'visual'
                                    ? 'تدريب التمييز البصري'
                                    : 'تدريب التمييز الصوتي'}
                            </span>
                            <span className="text-[10px] font-bold px-2.5 py-0.5 rounded-full bg-slate-100 text-slate-600">
                              {drill.traceability.evidenceTier === 'independent_or_repeated'
                                ? 'دليل مستقل'
                                : drill.traceability.evidenceTier === 'acoustic_phoneme_gop'
                                  ? 'دليل فونيمات CTC'
                                  : 'فرضية آلية'}
                            </span>
                          </div>

                          {/* Compact Traceability Ribbon */}
                          <div className="rounded-xl bg-slate-50 border border-slate-200/80 px-3 py-2 text-[11px] text-slate-600 flex items-start gap-2">
                            <Link2 className="w-3.5 h-3.5 text-teal-700 shrink-0 mt-0.5" />
                            <span>
                              <strong className="text-slate-800">الدليل:</strong> {drill.traceability.recordedEvidenceAr}
                              {' ← '}
                              <strong className="text-slate-800">{drill.traceability.targetSkillAr}</strong>
                            </span>
                          </div>

                          {drill.listenPairAr && (
                            <div className="flex items-center gap-2">
                              {drill.listenPairAr.map((w) => (
                                <button
                                  key={w}
                                  type="button"
                                  onClick={() => void speakArabicClear(w, 'slow')}
                                  className="px-3 py-1 rounded-lg bg-teal-50 border border-teal-200 text-teal-900 text-xs font-bold inline-flex items-center gap-1 cursor-pointer"
                                >
                                  <Volume2 className="w-3 h-3" /> {w}
                                </button>
                              ))}
                            </div>
                          )}

                          <p className="text-sm font-bold text-slate-900">{drill.promptAr}</p>
                          <div className="flex flex-wrap gap-2">
                            {drill.options.map((opt, oIdx) => {
                              const selected = pickedIdx === oIdx;
                              return (
                                <button
                                  key={`${opt.text}-${oIdx}`}
                                  type="button"
                                  onClick={() => setDrillAnswers((prev) => ({ ...prev, [drill.id]: oIdx }))}
                                  className={`px-4 py-2 rounded-xl border text-base font-black arabic-reading-text cursor-pointer transition-all ${
                                    selected
                                      ? opt.isCorrect
                                        ? 'bg-emerald-100 border-emerald-500 text-emerald-950'
                                        : 'bg-rose-100 border-rose-500 text-rose-950'
                                      : 'bg-slate-50 border-slate-200 hover:border-teal-400 text-slate-900'
                                  }`}
                                >
                                  {opt.text}
                                </button>
                              );
                            })}
                          </div>
                        </div>

                        {/* Transfer Check on Untrained Word */}
                        <div className="border-t border-slate-100 pt-3 space-y-2">
                          <span className="text-[11px] font-bold text-indigo-700 block">
                            تحقق الانتقال على كلمة جديدة غير متدرَّب عليها:
                          </span>
                          {drill.traceability.untrainedTransferItems.map((tr) => {
                            const trPicked = transferAnswers[tr.id];
                            return (
                              <div key={tr.id} className="rounded-xl bg-indigo-50/40 border border-indigo-100 p-3 space-y-2 text-xs">
                                <div className="flex items-center justify-between gap-2">
                                  <span className="font-bold text-slate-800">{tr.promptAr}</span>
                                  <button
                                    type="button"
                                    onClick={() => void speakArabicClear(tr.audioWord, 'slow')}
                                    className="p-1.5 rounded-lg bg-white border border-indigo-200 text-indigo-700 cursor-pointer shrink-0"
                                  >
                                    <Volume2 className="w-3.5 h-3.5" />
                                  </button>
                                </div>
                                <div className="flex flex-wrap gap-1.5">
                                  {tr.options.map((opt, idx) => (
                                    <button
                                      key={opt.text}
                                      type="button"
                                      onClick={() => setTransferAnswers((p) => ({ ...p, [tr.id]: idx }))}
                                      className={`px-3 py-1 rounded-lg border text-sm font-black arabic-reading-text cursor-pointer ${
                                        trPicked === idx
                                          ? opt.isCorrect
                                            ? 'bg-emerald-100 border-emerald-500 text-emerald-950'
                                            : 'bg-rose-100 border-rose-500 text-rose-950'
                                          : 'bg-white border-slate-200 hover:border-indigo-300 text-slate-900'
                                      }`}
                                    >
                                      {opt.text}
                                    </button>
                                  ))}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* Before vs After Re-Read Comparison Card */}
                <div className="rounded-3xl border border-emerald-200 bg-white p-6 shadow-xs space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h3 className="text-base font-black text-slate-900 flex items-center gap-2">
                        <Activity className="w-5 h-5 text-emerald-600" />
                        <span>إعادة القراءة على النص المكيَّف (قبل ↔ بعد)</span>
                      </h3>
                      <p className="text-xs text-slate-500 mt-0.5">
                        قارن الأداء الفوري داخل الجلسة بعد تطبيق تكييف «مِشكاة» والتدريب.
                      </p>
                    </div>

                    <div className="flex flex-wrap gap-2">
                      {rereadMode !== 'recording' ? (
                        <button
                          type="button"
                          disabled={rereadMode === 'analyzing'}
                          onClick={() => void handleStartMic(true)}
                          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-teal-700 hover:bg-teal-800 text-white text-xs font-bold cursor-pointer"
                        >
                          <Mic className="w-4 h-4" />
                          <span>{rereadMode === 'analyzing' ? 'جارٍ المقارنة…' : 'إعادة القراءة بالميكروفون'}</span>
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={() => void handleStopMic(true)}
                          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-rose-600 text-white text-xs font-bold cursor-pointer animate-pulse"
                        >
                          <Square className="w-4 h-4" />
                          <span>إيقاف ومقارنة</span>
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          const simulatedTokens = rasdResult.referenceWords.map((w) => ({
                            text: cleanArabicToken(w),
                            confidence: 0.94,
                          }));
                          void runTokensAnalysis(simulatedTokens, 'إعادة قراءة على العرض المكيَّف', true, true);
                        }}
                        className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-slate-100 hover:bg-slate-200 text-slate-800 text-xs font-bold cursor-pointer"
                      >
                        <RefreshCw className="w-3.5 h-3.5" />
                        <span>محاكاة إعادة القراءة</span>
                      </button>
                    </div>
                  </div>

                  {rereadResult && (
                    <div className="grid sm:grid-cols-3 gap-3 pt-1">
                      <div className="rounded-2xl bg-slate-50 border border-slate-200 p-4 text-center">
                        <span className="text-xs text-slate-500 block">الدقة الأولية</span>
                        <strong className="text-2xl font-black text-slate-800">
                          {Math.round(rasdResult.verifiedAccuracyRatio * 100)}٪
                        </strong>
                      </div>
                      <div className="rounded-2xl bg-emerald-50 border border-emerald-200 p-4 text-center">
                        <span className="text-xs text-emerald-800 block">الدقة بعد التكييف</span>
                        <strong className="text-2xl font-black text-emerald-700">
                          {Math.round(rereadResult.verifiedAccuracyRatio * 100)}٪
                        </strong>
                      </div>
                      <div className="rounded-2xl bg-slate-50 border border-slate-200 p-4 text-center">
                        <span className="text-xs text-slate-500 block">الاختلافات المتبقية</span>
                        <strong className="text-2xl font-black text-teal-800">
                          {rereadResult.phoneticSubstitutionsCount + rereadResult.omissionsCount + rereadResult.transpositionsCount}
                        </strong>
                      </div>
                    </div>
                  )}
                </div>
              </section>
            )}

            {/* Clean Stepper Footer Navigation */}
            <div className="flex items-center justify-between pt-2">
              <button
                type="button"
                disabled={activeStep === 1}
                onClick={() => setActiveStep((s) => (s > 1 ? ((s - 1) as 1 | 2 | 3 | 4) : s))}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 text-xs font-bold text-slate-700 disabled:opacity-40 cursor-pointer"
              >
                <ArrowRight className="w-3.5 h-3.5" />
                <span>الخطوة السابقة</span>
              </button>

              {activeStep < 4 && (
                <button
                  type="button"
                  onClick={() => setActiveStep((s) => (s < 4 ? ((s + 1) as 1 | 2 | 3 | 4) : s))}
                  className="inline-flex items-center gap-1.5 px-5 py-2.5 rounded-xl bg-teal-700 hover:bg-teal-800 text-white text-xs font-bold cursor-pointer shadow-2xs"
                >
                  <span>الانتقال إلى {STEPS[activeStep].title}</span>
                  <ArrowLeft className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </>
        )}
      </main>

      {/* Single Subtle Scientific & Technical Footer (Replaces 4 Repeated Warning Banners!) */}
      <footer className="border-t border-slate-200/80 bg-white py-3.5 px-4 mt-8">
        <div className="mx-auto max-w-5xl flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500">
          <span className="inline-flex items-center gap-1.5">
            <ShieldCheck className="w-3.5 h-3.5 text-teal-700" />
            <span>مُفَكِّك — أداة تعليمية مساندة لقراءة العربية، وليست أداة تشخيص طبي.</span>
          </span>
          <span>محرّك الفونيمات المحلي Wav2Vec2 CTC · صفر Gemini · صفر Azure</span>
        </div>
      </footer>
    </div>
  );
}
