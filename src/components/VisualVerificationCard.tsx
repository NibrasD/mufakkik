import React, { useState, useRef } from 'react';
import { CheckCircle2, Eye, AlertTriangle, Maximize2, Timer } from 'lucide-react';
import type { VisualProbeItem, VisualVerificationOutcome } from '../engine/mufakkikEvidence';

interface Props {
  probes: VisualProbeItem[];
  outcome: VisualVerificationOutcome | null;
  onComplete: (result: VisualVerificationOutcome) => void;
}

interface TrialRecord {
  probeKind: VisualProbeItem['probeKind'];
  spacingCondition: VisualProbeItem['spacingCondition'];
  target: string;
  correct: boolean;
  rtMs: number;
}

export const VisualVerificationCard: React.FC<Props> = ({ probes, outcome, onComplete }) => {
  const [started, setStarted] = useState(false);
  const [index, setIndex] = useState(0);
  const [records, setRecords] = useState<TrialRecord[]>([]);
  const itemStartRef = useRef<number>(performance.now());

  const activeProbe = probes[index];

  const handleStart = () => {
    setStarted(true);
    setIndex(0);
    setRecords([]);
    itemStartRef.current = performance.now();
  };

  const handlePick = (chosen: string) => {
    if (!activeProbe) return;
    const rtMs = Math.round(performance.now() - itemStartRef.current);
    const correct = chosen === activeProbe.target;
    const nextRecords: TrialRecord[] = [
      ...records,
      {
        probeKind: activeProbe.probeKind,
        spacingCondition: activeProbe.spacingCondition,
        target: activeProbe.target,
        correct,
        rtMs,
      },
    ];
    setRecords(nextRecords);

    if (index + 1 < probes.length) {
      setIndex(index + 1);
      itemStartRef.current = performance.now();
      return;
    }

    const totalItems = nextRecords.length;
    const sufficientTrials = totalItems >= 8;
    const correctCount = nextRecords.filter((r) => r.correct).length;
    const avgReactionMs = Math.round(nextRecords.reduce((s, r) => s + r.rtMs, 0) / Math.max(1, totalItems));

    const dotTrials = nextRecords.filter((r) => r.probeKind === 'dot_letter');
    const dotTotalCount = dotTrials.length;
    const dotCorrectCount = dotTrials.filter((r) => r.correct).length;
    const dotErrors = dotTrials.filter((r) => !r.correct).map((r) => r.target);

    const stdTrials = nextRecords.filter((r) => r.probeKind === 'crowding_word' && r.spacingCondition === 'standard');
    const wideTrials = nextRecords.filter((r) => r.probeKind === 'crowding_word' && r.spacingCondition === 'wide');

    const standardTotalCount = stdTrials.length;
    const standardCorrectCount = stdTrials.filter((r) => r.correct).length;
    const standardAvgMs = Math.round(stdTrials.reduce((s, r) => s + r.rtMs, 0) / Math.max(1, standardTotalCount));

    const wideTotalCount = wideTrials.length;
    const wideCorrectCount = wideTrials.filter((r) => r.correct).length;
    const wideAvgMs = Math.round(wideTrials.reduce((s, r) => s + r.rtMs, 0) / Math.max(1, wideTotalCount));

    const crowdingImproved =
      wideTotalCount > 0 &&
      standardTotalCount > 0 &&
      (wideCorrectCount > standardCorrectCount ||
        (wideCorrectCount === standardCorrectCount && standardAvgMs - wideAvgMs >= 450 && standardAvgMs >= 1600));

    const visualConfusionVerified = sufficientTrials && dotErrors.length >= 2;
    const crowdingSuspected = sufficientTrials && crowdingImproved;
    const confusedTargets = [...new Set(dotErrors)];

    const summaryAr =
      visualConfusionVerified || crowdingSuspected
        ? `تم رصد مؤشر بصري/تزاحم مستقل: النقاط (${dotCorrectCount}/${dotTotalCount}) · القياسي (${standardCorrectCount}/${standardTotalCount} · ${standardAvgMs}ms) مقابل الموسّع (${wideCorrectCount}/${wideTotalCount} · ${wideAvgMs}ms).`
        : `سلامة التمييز البصري عبر التباعدين: النقاط (${dotCorrectCount}/${dotTotalCount}) · القياسي (${standardCorrectCount}/${standardTotalCount}) مقابل الموسّع (${wideCorrectCount}/${wideTotalCount})؛ مما يرجّح أن منشأ الأخطاء صوتي لا بصري.`;

    onComplete({
      completed: true,
      spacingModeTested: 'ab_comparison',
      totalItems,
      correctCount,
      dotTotalCount,
      dotCorrectCount,
      standardTotalCount,
      standardCorrectCount,
      standardAvgMs,
      wideTotalCount,
      wideCorrectCount,
      wideAvgMs,
      avgReactionMs,
      sufficientTrials,
      confusedTargets,
      visualConfusionVerified,
      crowdingSuspected,
      summaryAr,
    });
    setStarted(false);
  };

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-4" dir="rtl">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-slate-900 font-bold text-sm">
          <Eye className="w-4 h-4 text-indigo-600" />
          <span>مهمة التحقّق البصري المستقلة ({probes.length} محاولة — تمييز النقاط والتزاحم)</span>
        </div>
        {outcome?.completed && (
          <span
            className={`text-xs font-bold px-2.5 py-0.5 rounded-full border ${
              outcome.visualConfusionVerified || outcome.crowdingSuspected
                ? 'bg-amber-50 text-amber-900 border-amber-200'
                : 'bg-emerald-50 text-emerald-900 border-emerald-200'
            }`}
          >
            {outcome.visualConfusionVerified || outcome.crowdingSuspected ? 'مؤشر بصري موثّق ✓' : 'تمييز بصري سليم ✓'}
          </span>
        )}
      </div>

      {!started && (
        <div className="space-y-3">
          <p className="text-xs text-slate-600 leading-relaxed">
            الصوت وحده لا يثبت خلطًا بصريًا. تقيس هذه المهمة المستقلة تمييز النقاط وتقارن الدقة وزمن الاستجابة بين <strong>التباعد القياسي</strong> و<strong>التباعد الموسّع</strong> (Alabdulkader et al., 2021).
          </p>

          {outcome?.completed && (
            <div
              className={`rounded-xl p-3.5 text-xs space-y-2 border ${
                outcome.visualConfusionVerified || outcome.crowdingSuspected
                  ? 'bg-amber-50/70 border-amber-200 text-amber-950'
                  : 'bg-emerald-50/70 border-emerald-200 text-emerald-950'
              }`}
            >
              <div className="flex items-start gap-2 font-bold">
                {outcome.visualConfusionVerified || outcome.crowdingSuspected ? (
                  <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-600" />
                ) : (
                  <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5 text-emerald-600" />
                )}
                <span>{outcome.summaryAr}</span>
              </div>
              <div className="grid grid-cols-3 gap-2 text-[11px] font-semibold">
                <div className="bg-white rounded-lg px-2.5 py-1.5 border border-slate-200 text-slate-700">
                  النقاط: {outcome.dotCorrectCount}/{outcome.dotTotalCount}
                </div>
                <div className="bg-white rounded-lg px-2.5 py-1.5 border border-slate-200 text-slate-700">
                  قياسي: {outcome.standardCorrectCount}/{outcome.standardTotalCount} ({outcome.standardAvgMs}ms)
                </div>
                <div className="bg-white rounded-lg px-2.5 py-1.5 border border-slate-200 text-slate-700">
                  موسّع: {outcome.wideCorrectCount}/{outcome.wideTotalCount} ({outcome.wideAvgMs}ms)
                </div>
              </div>
            </div>
          )}

          <button
            type="button"
            onClick={handleStart}
            className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-bold cursor-pointer transition-colors inline-flex items-center gap-2"
          >
            <Maximize2 className="w-3.5 h-3.5" />
            <span>{outcome?.completed ? 'إعادة التحقّق البصري' : `بدء التحقّق البصري (${probes.length} بندًا)`}</span>
          </button>
        </div>
      )}

      {started && activeProbe && (
        <div className="rounded-2xl bg-slate-50 border border-slate-200 p-6 space-y-5 text-center">
          <div className="flex items-center justify-between text-xs text-slate-500 font-semibold">
            <span>{activeProbe.groupLabel}</span>
            <span className="inline-flex items-center gap-1">
              <Timer className="w-3.5 h-3.5 text-indigo-600" />
              {index + 1} / {probes.length}
            </span>
          </div>

          <div className="w-full h-1.5 bg-slate-200 rounded-full overflow-hidden">
            <div
              className="h-full bg-indigo-600 transition-all duration-300"
              style={{ width: `${((index + 1) / probes.length) * 100}%` }}
            />
          </div>

          <div className="space-y-2">
            <p className="text-sm font-bold text-slate-700">{activeProbe.promptAr}</p>
            <div
              className={`inline-flex items-center justify-center rounded-2xl border-2 border-indigo-200 bg-white font-black text-indigo-950 arabic-reading-text shadow-2xs ${
                activeProbe.probeKind === 'dot_letter'
                  ? 'w-24 h-24 text-5xl'
                  : activeProbe.spacingCondition === 'wide'
                    ? 'px-8 py-4 text-3xl tracking-wider'
                    : 'px-5 py-3 text-xl'
              }`}
            >
              {activeProbe.target}
            </div>
          </div>

          <div className={`flex justify-center flex-wrap ${activeProbe.spacingCondition === 'wide' ? 'gap-6' : 'gap-2.5'}`}>
            {activeProbe.options.map((opt, idx) => (
              <button
                key={`${activeProbe.id}-${opt}-${idx}`}
                type="button"
                onClick={() => handlePick(opt)}
                className={`rounded-2xl border-2 border-slate-200 hover:border-indigo-500 hover:bg-indigo-50 bg-white font-black text-slate-900 arabic-reading-text cursor-pointer transition-all ${
                  activeProbe.probeKind === 'dot_letter'
                    ? 'w-20 h-20 text-4xl'
                    : activeProbe.spacingCondition === 'wide'
                      ? 'px-7 py-4 text-2xl tracking-wider'
                      : 'px-4 py-2.5 text-lg'
                }`}
              >
                {opt}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
