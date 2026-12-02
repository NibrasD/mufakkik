import React from 'react';
import { Layers, Volume2, X } from 'lucide-react';
import { parseArabicLetterUnits } from '../engine/arabicLinguistics';
import type { RenderedMorphWord } from '../engine/mishkahMorphology';
import { speakArabicClear } from '../utils/wavRecorder';

interface Props {
  word: RenderedMorphWord;
  onClose?: () => void;
}

const DIGLOSSIA_BADGE: Record<RenderedMorphWord['diglossiaTier'], { text: string; cls: string }> = {
  shared_everyday: { text: 'مفردة مشتركة يوميًا', cls: 'bg-emerald-50 text-emerald-800 border-emerald-200' },
  formal_academic: { text: 'فصيحة رسمية', cls: 'bg-amber-50 text-amber-900 border-amber-200' },
  phonetic_morph_gap: { text: 'تباين صوتي/صرفي', cls: 'bg-sky-50 text-sky-900 border-sky-200' },
};

export const MorphologyCard: React.FC<Props> = ({ word, onClose }) => {
  const units = parseArabicLetterUnits(word.fullVoweled || word.displayedText);
  const rootSet = new Set(word.rootLetterIndices);
  const dotSet = new Set(word.dotHighlightIndices);
  const badge = DIGLOSSIA_BADGE[word.diglossiaTier];
  const parts = Array.isArray(word.morphParts) ? word.morphParts : [];

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 sm:p-6 shadow-xs space-y-5" dir="rtl">
      {/* Compact Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-100">
        <div className="flex flex-wrap items-center gap-3">
          <h3 className="text-2xl sm:text-3xl font-black text-teal-800 arabic-reading-text">
            {word.fullVoweled}
          </h3>
          <span className="inline-flex items-center gap-1 text-xs font-bold px-2.5 py-1 rounded-full bg-teal-50 text-teal-800 border border-teal-200">
            <Layers className="w-3.5 h-3.5" />
            الجذر: {word.root}
          </span>
          <span className="text-xs font-bold px-2.5 py-1 rounded-full bg-slate-100 text-slate-700">
            الوزن: {word.wazn}
          </span>
          <span className={`text-[11px] font-bold px-2.5 py-1 rounded-full border ${badge.cls}`}>
            {badge.text}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void speakArabicClear(word.fullVoweled, 'slow')}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-teal-700 hover:bg-teal-800 text-white text-xs font-bold cursor-pointer transition-colors"
          >
            <Volume2 className="w-3.5 h-3.5" /> نطق مهل
          </button>
          <button
            type="button"
            onClick={() => void speakArabicClear(word.fullVoweled, 'normal')}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-slate-200 hover:bg-slate-50 text-slate-700 text-xs font-bold cursor-pointer transition-colors"
          >
            <Volume2 className="w-3.5 h-3.5" /> طبيعي
          </button>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label="إغلاق"
              className="p-1.5 rounded-xl border border-slate-200 text-slate-400 hover:text-slate-700 hover:bg-slate-50 cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>

      {/* Unified Non-Linear Root & Affix Visual Strip (Zero Repetition!) */}
      <div className="grid lg:grid-cols-[1.2fr_1fr] gap-5 items-start">
        <div className="space-y-3">
          <div className="flex flex-wrap justify-start gap-2">
            {units.map((unit) => {
              const isRoot = rootSet.has(unit.baseIndex);
              const isDot = dotSet.has(unit.baseIndex);
              return (
                <div
                  key={unit.baseIndex}
                  className={`min-w-12 px-3 py-2 rounded-xl border text-center transition-all ${
                    isRoot
                      ? 'border-teal-500 bg-teal-50/70 text-teal-950'
                      : 'border-slate-200 bg-slate-50 text-slate-500'
                  } ${isDot ? 'ring-2 ring-amber-400' : ''}`}
                >
                  <div className="text-2xl font-black arabic-reading-text leading-normal">
                    {unit.baseChar + unit.marks}
                  </div>
                  <div className="text-[10px] font-bold">
                    {isRoot ? 'جذر' : 'زائد/وزن'}
                  </div>
                </div>
              );
            })}
          </div>

          {parts.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {parts.map((part, idx) => (
                <span
                  key={`${part.segment}-${idx}`}
                  className={`text-[11px] font-semibold px-2.5 py-1 rounded-lg border ${
                    part.role === 'root_radical'
                      ? 'bg-teal-50/60 border-teal-200 text-teal-900'
                      : part.role === 'tense_prefix'
                        ? 'bg-indigo-50 border-indigo-200 text-indigo-900'
                        : 'bg-slate-50 border-slate-200 text-slate-600'
                  }`}
                >
                  <strong className="arabic-reading-text text-xs">{part.segment}</strong>: {part.labelAr}
                </span>
              ))}
            </div>
          )}

          <p className="text-xs text-slate-600 leading-relaxed">
            <strong className="text-slate-800">المعنى:</strong> {word.meaningAr}
          </p>
        </div>

        {/* Syllables + Root Family */}
        <div className="space-y-3.5 border-t lg:border-t-0 lg:border-r border-slate-100 pt-4 lg:pt-0 lg:pr-5">
          <div className="space-y-1.5">
            <span className="text-[11px] font-bold text-slate-500 block">المقاطع الصوتية (انقر للاستماع):</span>
            <div className="flex flex-wrap gap-1.5">
              {word.syllables.map((syl, idx) => (
                <button
                  key={`${syl}-${idx}`}
                  type="button"
                  onClick={() => void speakArabicClear(syl, 'slow')}
                  className="px-3.5 py-1.5 rounded-xl border border-sky-200 bg-sky-50/80 hover:bg-sky-100 text-sky-950 text-xl font-black arabic-reading-text cursor-pointer transition-colors"
                >
                  {syl}
                </button>
              ))}
            </div>
          </div>

          {word.rootFamily.length > 0 && (
            <div className="space-y-1.5">
              <span className="text-[11px] font-bold text-slate-500 block">عائلة الجذر ({word.root}):</span>
              <div className="flex flex-wrap gap-1.5">
                {word.rootFamily.map((sibling) => (
                  <button
                    key={sibling}
                    type="button"
                    onClick={() => void speakArabicClear(sibling, 'normal')}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-50 hover:bg-teal-50 border border-slate-200 hover:border-teal-300 text-slate-800 font-bold text-sm arabic-reading-text cursor-pointer transition-colors"
                  >
                    <Volume2 className="w-3 h-3 text-teal-600" />
                    <span>{sibling}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
