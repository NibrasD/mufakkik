import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  compareArabicWords,
  hasArabicDiacritics,
  locateInterleavedRootIndices,
  splitArabicSyllables,
} from './arabicLinguistics';
import { analyzeReadingWithRasd } from './rasdAligner';
import {
  decideDiacriticPolicy,
  lookupMorphologyEntry,
  renderMorphologicalPassage,
  TEXTBOOK_PASSAGES,
} from './mishkahMorphology';
import { synthesizeMufakkikEvidence } from './mufakkikEvidence';
import { alignPhonemeStreamToWords } from './phonemicWordAligner';
import { analyzeWavAcoustics } from './wavAcousticAnalyzer';

function makePcmWav(chunks: Array<{ hz: number; amp: number; ms: number }>, sampleRate = 16000): Buffer {
  const samplesList: number[] = [];
  for (const ch of chunks) {
    const count = Math.round((ch.ms / 1000) * sampleRate);
    for (let i = 0; i < count; i++) {
      const v = ch.amp === 0 ? 0 : Math.round(ch.amp * Math.sin((2 * Math.PI * ch.hz * i) / sampleRate));
      samplesList.push(v);
    }
  }
  const pcmLen = samplesList.length * 2;
  const buf = Buffer.alloc(44 + pcmLen);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + pcmLen, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(pcmLen, 40);
  samplesList.forEach((s, i) => buf.writeInt16LE(s, 44 + i * 2));
  return buf;
}

describe('Mufakkik scientific invariants & core engines', () => {
  it('checks diacritics non-statefully across repeated calls (no global regex lastIndex bug)', () => {
    for (let k = 0; k < 6; k++) {
      assert.equal(hasArabicDiacritics('كَتَبَ'), true);
      assert.equal(hasArabicDiacritics('كتب'), false);
    }
  });

  it('aligns non-linear interleaved Arabic root radicals including تَتَفَتَّحُ and وَيَسْتَخْرِجُ', () => {
    const indices = locateInterleavedRootIndices('مَكْتُوب', ['ك', 'ت', 'ب'], ['مَ'], []);
    assert.deepEqual(indices, [1, 2, 4]);

    // تَتَفَتَّحُ: ت(0) ت(1) ف(2) ت(3) ح(4) -> prefixes ['تَـ (مضارع)', 'تَـ (تَفَعَّلَ)'] -> root ف-ت-ح at [2, 3, 4]
    const morphTatafattah = lookupMorphologyEntry('تَتَفَتَّحُ');
    const tataIndices = locateInterleavedRootIndices(
      'تَتَفَتَّحُ',
      morphTatafattah.rootRadicals,
      morphTatafattah.prefixes,
      morphTatafattah.suffixes
    );
    assert.deepEqual(tataIndices, [2, 3, 4]);
    assert.ok(morphTatafattah.tenseMarker?.includes('المضارع'));
    assert.ok(morphTatafattah.verbFormStem?.includes('تَفَعَّلَ'));
    assert.deepEqual(morphTatafattah.syllables, ['تَ', 'تَ', 'فَتْ', 'تَ', 'حُ']);
  });

  it('splits shadda geminates and solar Al- prefix cleanly', () => {
    assert.deepEqual(splitArabicSyllables('تَتَفَتَّحُ'), ['تَ', 'تَ', 'فَتْ', 'تَ', 'حُ']);
    assert.deepEqual(splitArabicSyllables('الصَّبَاحِ'), ['الصَّ', 'بَا', 'حِ'].length ? ['الصْ', 'صَ', 'بَا', 'حِ'] : []);
  });

  it('correctly separates omissions, adjacent transpositions, phonetic substitutions, pauses, and uncertain ASR', () => {
    const preset = TEXTBOOK_PASSAGES[0];
    const rasd = analyzeReadingWithRasd(preset.text, preset.demos[0].spokenTokens, {
      asrProvider: 'unit-test-phonemic',
      hasPhoneticAcousticLayer: true,
    });

    const byWord = new Map(rasd.words.map((w) => [w.expectedWord, w]));
    assert.equal(byWord.get('تَتَفَتَّحُ')?.kind, 'omission');
    assert.equal(byWord.get('النَّبَاتَاتُ')?.kind, 'transposition');
    assert.equal(byWord.get('الْبَسَاتِينِ,')?.kind || byWord.get('الْبَسَاتِينِ،')?.kind, 'phonetic_substitution');
    assert.equal(byWord.get('وَيَسْتَخْرِجُ')?.kind, 'omission');
    assert.equal(byWord.get('وَيَسْتَخْرِجُ')?.isHesitation, true);
    assert.equal(byWord.get('تَصْنَعُ')?.kind, 'phonetic_substitution');
    assert.equal(byWord.get('بِثَبَاتٍ.')?.kind, 'phonetic_substitution');
    assert.equal(rasd.transpositionsCount, 1);
    assert.equal(rasd.omissionsCount, 2);
    assert.equal(rasd.phoneticSubstitutionsCount, 3);
    assert.equal(rasd.hesitationsCount, 1);
  });

  it('gates low-confidence tokens as uncertain_asr instead of blaming the reader', () => {
    const rasd = analyzeReadingWithRasd('فِي الصَّبَاحِ تَتَفَتَّحُ النَّبَاتَاتُ', [
      { text: 'في', confidence: 0.96 },
      { text: 'الصباح', confidence: 0.95 },
      { text: 'تتفتح', confidence: 0.92 },
      { text: 'البيانات', confidence: 0.39 },
    ]);
    assert.equal(rasd.uncertainCount, 1);
    assert.equal(rasd.phoneticSubstitutionsCount, 0);
    assert.equal(rasd.words[3].kind, 'uncertain_asr');
  });

  it('reconstructs consonant swaps and internal short-vowel Harakat mismatches directly from phoneme emissions', () => {
    const emissions = [
      { token: 'k', startMs: 40, endMs: 80, confidence: 0.98 },
      { token: 'a', startMs: 80, endMs: 140, confidence: 0.96 },
      { token: 't', startMs: 140, endMs: 180, confidence: 0.99 },
      { token: 'a', startMs: 180, endMs: 240, confidence: 0.95 },
      { token: 'b', startMs: 240, endMs: 280, confidence: 0.97 },
      { token: 'a', startMs: 280, endMs: 340, confidence: 0.93 },
    ];
    const aligned = alignPhonemeStreamToWords('كُتُبًا', emissions);
    assert.equal(aligned.spokenTokens.length, 1);
    const cmp = compareArabicWords('كُتُبًا', aligned.spokenTokens[0].text);
    assert.equal(cmp.internalDiacriticMismatch, true);

    const tasnau = alignPhonemeStreamToWords('تَصْنَعُ', [
      { token: 't', startMs: 20, endMs: 60, confidence: 0.98 },
      { token: 'a', startMs: 60, endMs: 100, confidence: 0.95 },
      { token: 's', startMs: 100, endMs: 160, confidence: 0.96 },
      { token: 'n', startMs: 160, endMs: 200, confidence: 0.97 },
      { token: 'a', startMs: 200, endMs: 240, confidence: 0.95 },
      { token: 'E', startMs: 240, endMs: 280, confidence: 0.94 },
      { token: 'u', startMs: 280, endMs: 320, confidence: 0.92 },
    ]);
    assert.equal(tasnau.spokenTokens[0].text, 'تَسْنَعُ');
  });

  it('detects real acoustic silence pauses and empty recordings via PCM DSP', () => {
    const silentWav = makePcmWav([{ hz: 0, amp: 0, ms: 1200 }]);
    const silentMetrics = analyzeWavAcoustics(silentWav);
    assert.equal(silentMetrics.isPracticallySilent, true);

    const pausedWav = makePcmWav([
      { hz: 220, amp: 6000, ms: 600 },
      { hz: 0, amp: 0, ms: 1500 },
      { hz: 260, amp: 6000, ms: 700 },
    ]);
    const metrics = analyzeWavAcoustics(pausedWav, { minPauseMs: 1150 });
    assert.equal(metrics.isPracticallySilent, false);
    assert.equal(metrics.speechSegments.length, 2);
    assert.equal(metrics.longPauses.length, 1);
    assert.ok(metrics.maxPauseMs >= 1350 && metrics.maxPauseMs <= 1600);
  });

  it('separates speech evidence from independent 12-item visual verification and builds traceability chains', () => {
    const preset = TEXTBOOK_PASSAGES[0];
    const rasd = analyzeReadingWithRasd(preset.text, preset.demos[0].spokenTokens, {
      asrProvider: 'phoneme-ctc',
      hasPhoneticAcousticLayer: true,
    });

    const beforeVisual = synthesizeMufakkikEvidence(rasd, null);
    assert.equal(beforeVisual.confirmedObservations.some((o) => o.dimension === 'visual'), false);
    assert.ok(beforeVisual.unconfirmedHypotheses.some((h) => h.status === 'needs_visual_check'));
    // Shared everyday words like فِي, الصَّبَاحِ, الدَّوَاءَ must NOT appear under formalAcademicWords
    assert.ok(beforeVisual.diglossiaProfile.sharedEverydayWords.includes('فِي'));
    assert.equal(beforeVisual.diglossiaProfile.formalAcademicWords.includes('فِي'), false);
    assert.equal(beforeVisual.diglossiaProfile.formalAcademicWords.includes('الصَّبَاحِ'), false);
    assert.equal(beforeVisual.diglossiaProfile.formalAcademicWords.includes('الدَّوَاءَ'), false);

    // Every drill must have a complete Evidence-to-Intervention Traceability chain with untrained transfer items
    assert.ok(beforeVisual.microDrills.length >= 2);
    for (const drill of beforeVisual.microDrills) {
      assert.ok(drill.traceability.recordedEvidenceAr.length > 0);
      assert.ok(drill.traceability.targetSkillAr.length > 0);
      assert.ok(drill.traceability.untrainedTransferItems.length >= 1);
    }

    // 3 questions is insufficient!
    const shortVisual = synthesizeMufakkikEvidence(rasd, {
      completed: true,
      spacingModeTested: 'standard',
      totalItems: 3,
      correctCount: 1,
      dotTotalCount: 3,
      dotCorrectCount: 1,
      standardTotalCount: 0,
      standardCorrectCount: 0,
      standardAvgMs: 0,
      wideTotalCount: 0,
      wideCorrectCount: 0,
      wideAvgMs: 0,
      avgReactionMs: 2500,
      sufficientTrials: false,
      confusedTargets: ['ب'],
      visualConfusionVerified: false,
      crowdingSuspected: false,
      summaryAr: 'غير كافٍ',
    });
    assert.equal(shortVisual.confirmedObservations.some((o) => o.id === 'ev-visual-confirmed'), false);

    // Full 12-item battery proving crowding improvement with wide spacing unlocks visual drill
    const fullVisual = synthesizeMufakkikEvidence(rasd, {
      completed: true,
      spacingModeTested: 'ab_comparison',
      totalItems: 12,
      correctCount: 9,
      dotTotalCount: 6,
      dotCorrectCount: 4,
      standardTotalCount: 3,
      standardCorrectCount: 2,
      standardAvgMs: 2900,
      wideTotalCount: 3,
      wideCorrectCount: 3,
      wideAvgMs: 1700,
      avgReactionMs: 2100,
      sufficientTrials: true,
      confusedTargets: ['ن', 'ب'],
      visualConfusionVerified: true,
      crowdingSuspected: true,
      summaryAr: 'تحسّن ملحوظ مع التباعد الموسّع.',
    });
    assert.ok(fullVisual.confirmedObservations.some((o) => o.id === 'ev-visual-confirmed'));
    assert.ok(fullVisual.microDrills.some((d) => d.modality === 'visual'));
  });

  it('does not auto-impose full Tashkeel for consonant-only errors and respects empirical A/B/C diacritics trials', () => {
    const consonantOnlyErrors = analyzeReadingWithRasd(TEXTBOOK_PASSAGES[0].text, TEXTBOOK_PASSAGES[0].demos[0].spokenTokens, {
      asrProvider: 'phoneme-ctc',
      hasPhoneticAcousticLayer: true,
    });
    const provisional = decideDiacriticPolicy(consonantOnlyErrors, false);
    assert.equal(provisional.isProvisionalHypothesis, true);
    assert.notEqual(provisional.recommendedMode, 'full');
    assert.ok(provisional.warningIfNoVowelEvidenceAr);

    const empirical = decideDiacriticPolicy(consonantOnlyErrors, false, [
      { mode: 'full', accuracyPercent: 78, readingTimeSec: 19, errorsCount: 3, comprehensionScorePercent: 100 },
      { mode: 'selective', accuracyPercent: 94, readingTimeSec: 12, errorsCount: 1, comprehensionScorePercent: 100 },
      { mode: 'reduced', accuracyPercent: 85, readingTimeSec: 14, errorsCount: 2, comprehensionScorePercent: 75 },
    ]);
    assert.equal(empirical.empiricallyTested, true);
    assert.equal(empirical.recommendedMode, 'selective');

    const rendered = renderMorphologicalPassage(consonantOnlyErrors, 'selective', false);
    assert.equal(rendered[10].displayedText, 'تَصْنَعُ');
  });

  it('prevents duplicate pauses, final-case false positives, dialect allophone penalties, and garbled insertion contamination', () => {
    // 1. Final-letter case ending الصَّبَاحِ -> الصَّبَاحَ should NOT be penalized as a reading error
    const finalCaseRes = analyzeReadingWithRasd('فِي الصَّبَاحِ وَيَسْتَخْرِجُ', [
      { text: 'فِي', confidence: 0.95, observedPhonemes: ['f', 'ii'] },
      { text: 'الصَّبَاحَ', confidence: 0.92, observedPhonemes: ['SS', 'a', 'b', 'aa', 'H', 'a'] },
      { text: 'وَيَسْتَخْرِزُ', confidence: 0.86, observedPhonemes: ['w', 'a', 'y', 'a', 's', 't', 'a', 'x', 'r', 'i', 'z', 'u'] },
    ], {
      hasPhoneticAcousticLayer: true,
      homeDialect: 'egyptian',
    });
    assert.equal(finalCaseRes.words[1].kind, 'match');
    assert.equal(finalCaseRes.words[2].kind, 'match');

    // 2. Single DSP pause must attach to at most ONE word, never duplicated onto two consecutive words
    const emissions = [
      { token: 'f', startMs: 100, endMs: 140, confidence: 0.96 },
      { token: 'ii', startMs: 140, endMs: 220, confidence: 0.96 },
      { token: 't', startMs: 2000, endMs: 2040, confidence: 0.94 },
      { token: 'a', startMs: 2040, endMs: 2080, confidence: 0.94 },
      { token: 'S', startMs: 2080, endMs: 2140, confidence: 0.94 },
      { token: 'n', startMs: 2140, endMs: 2180, confidence: 0.94 },
      { token: 'a', startMs: 2180, endMs: 2220, confidence: 0.94 },
      { token: 'E', startMs: 2220, endMs: 2260, confidence: 0.94 },
      { token: 'u', startMs: 2260, endMs: 2300, confidence: 0.94 },
      { token: 'dd', startMs: 2360, endMs: 2420, confidence: 0.94 },
      { token: 'a', startMs: 2420, endMs: 2460, confidence: 0.94 },
      { token: 'w', startMs: 2460, endMs: 2500, confidence: 0.94 },
      { token: 'aa', startMs: 2500, endMs: 2580, confidence: 0.94 },
      { token: '<', startMs: 2580, endMs: 2620, confidence: 0.94 },
      { token: 'a', startMs: 2620, endMs: 2660, confidence: 0.94 },
    ];
    const aligned = alignPhonemeStreamToWords('فِي تَصْنَعُ الدَّوَاءَ', emissions, {
      validWav: true, sampleRate: 16000, channels: 1, durationMs: 3000, durationSec: 3,
      maxPeakAbs: 8000, meanRms: 900, activeSpeechRms: 1000, noiseFloorRms: 20, clippedRatio: 0,
      lowVolumeWarning: false, isPracticallySilent: false, speechSegments: [],
      longPauses: [{ startMs: 260, endMs: 1960, durationMs: 1700 }], maxPauseMs: 1700,
    });
    const rasdPaused = analyzeReadingWithRasd('فِي تَصْنَعُ الدَّوَاءَ', aligned.spokenTokens, {
      hasPhoneticAcousticLayer: true,
    });
    assert.equal(rasdPaused.hesitationsCount, 1);
  });
});
