import React from 'react';
import { BookOpen, Cpu, Eye, Layers, ShieldAlert, Sparkles } from 'lucide-react';

export const ScientificDisclosurePanel: React.FC = () => (
  <div className="space-y-6" dir="rtl">
    <section className="rounded-3xl border border-slate-200 bg-white p-6 sm:p-8 shadow-xs space-y-4">
      <div className="flex items-center gap-3 text-teal-900">
        <BookOpen className="w-6 h-6 text-teal-700" />
        <h2 className="text-2xl font-black">الأساس العلمي والضوابط المنهجية المعتمدة</h2>
      </div>
      <p className="text-sm text-slate-600 leading-relaxed">
        صُممت منظومة <strong>«مُفَكِّك»</strong> لتجنّب التبسيط المضلّل والادعاءات غير المستندة إلى قياس، مع فصل الدليل الصوتي عن البصري وتتبع كل تدخل إلى دليله الفعلي، ودون اعتماد على نماذج Gemini أو Azure السحابية.
      </p>

      <div className="grid md:grid-cols-2 gap-4">
        <div className="rounded-2xl border border-teal-200 bg-teal-50/50 p-4 space-y-2">
          <h3 className="font-bold text-teal-950 text-sm">١. الفصل الصارم بين الصوت والتزاحم البصري</h3>
          <p className="text-xs text-slate-700 leading-relaxed">
            التحليل الصوتي قد يرصد نطق «ب» بدل «ت»، لكنه لا يستطيع إثبات وجود خلط بصري في شكل الحرف أو تزاحم بصري. لذلك تفرض القاعدة البرمجية إتمام <strong>بطارية بصرية مستقلة (١٢ محاولة)</strong> تقيس التمييز النقطي وتقارن <strong>التباعد القياسي بالموسّع</strong> وزمن الاستجابة (Alabdulkader et al., 2021).
          </p>
        </div>

        <div className="rounded-2xl border border-indigo-200 bg-indigo-50/50 p-4 space-y-2">
          <h3 className="font-bold text-indigo-950 text-sm">٢. اختبار الأوضاع الثلاثة للتشكيل بدل القواعد الثابتة</h3>
          <p className="text-xs text-slate-700 leading-relaxed">
            استنادًا إلى (<em>Asadi, 2017</em>)، يتوقف أثر التشكيل على مستوى القارئ وخصائص الكلمة والمهمة. لا يفرض المحرك التشكيل الكامل عند غياب أخطاء الحركات القصيرة، بل يقيس فعليًا <strong>الدقة والزمن والأخطاء والفهم</strong> عبر (كامل / انتقائي / مخفّف) ليختار العرض الأفضل عمليًا.
          </p>
        </div>

        <div className="rounded-2xl border border-emerald-200 bg-emerald-50/50 p-4 space-y-2">
          <h3 className="font-bold text-emerald-950 text-sm">٣. البنية الصرفية الحقيقية لا مجرد طول الأحرف</h3>
          <p className="text-xs text-slate-700 leading-relaxed">
            استنادًا إلى (<em>Saiegh-Haddad &amp; Taha, 2017</em>؛ ١٦٠ طفلًا من الصف الأول للرابع)، يميّز «مُفَكِّك» بين علامة المضارعة وبنية الفعل المزيد (مثل تَـ المضارعة + تَفَعَّلَ في «تَتَفَتَّحُ») ولا يحكم بالتعقيد الصرفي بناءً على طول الكلمة (٦+ أحرف) وحده.
          </p>
        </div>

        <div className="rounded-2xl border border-amber-200 bg-amber-50/50 p-4 space-y-2">
          <h3 className="font-bold text-amber-950 text-sm">٤. الازدواجية اللغوية واختبار المعنى وتتبّع الأدلة</h3>
          <p className="text-xs text-slate-700 leading-relaxed">
            يُفرّق النظام بين المفردات المشتركة والمألوفة يوميًا («فِي، الصَّبَاحِ، الدَّوَاءَ») وبين الرسمية والفجوات الصوتية/الصرفية (<em>Saiegh-Haddad, 2003</em>) مع ربطها بلهجة الطفل المنزلية واختبار فهم المعنى في السياق، وبسلسلة <strong>Evidence-to-Intervention Traceability</strong> وصولًا إلى كلمات جديدة لم يتدرب عليها.
          </p>
        </div>
      </div>
    </section>

    <section className="rounded-3xl border border-slate-200 bg-white p-6 sm:p-8 shadow-xs space-y-4">
      <div className="flex items-center gap-3 text-slate-900">
        <Cpu className="w-6 h-6 text-indigo-700" />
        <h2 className="text-xl font-black">الإفصاح التقني عن النماذج الصوتية وحدود أدائها (صفر Gemini / صفر Azure)</h2>
      </div>
      <div className="grid md:grid-cols-3 gap-4 text-xs leading-relaxed text-slate-700">
        <div className="rounded-2xl border border-slate-200 p-4 bg-slate-50 space-y-1.5">
          <strong className="text-slate-900 flex items-center gap-1.5"><Sparkles className="w-4 h-4 text-teal-700" /> ١. محرّك «رَصْد» الفونيمي المستقل</strong>
          <p><strong>النموذج المستخدم:</strong> نموذج CTC صوتي مفتوح الأوزان محلي (<code className="text-[11px]">MostafaMaroof/wav2vec2-arabic-phoneme-asr</code>، رخصة Apache-2.0 على بنية <code className="text-[11px]">wav2vec2-large-xlsr-53</code>، بدون نموذج لغة تصحيحي).</p>
          <p><strong>التحليل والقيود:</strong> يلتقط الفونيمات الصامتة والمفخّمة والحركات القصيرة والطويلة والشدة بالزمن الفعلي كل 20ms + تحليل RMS للصمت (&ge;١٫٢ث). متوسط الخطأ الفونيمي المعلن 3.41% في الفصحى القياسية و9.33% في العينات العامة، ولم يُعايَر بعدُ سريريًا على عينة أطفال عسر قراءة؛ لذلك يُبقي اختلافات التردد المنخفضة تحت «غير محسوم آليًا».</p>
        </div>
        <div className="rounded-2xl border border-slate-200 p-4 bg-slate-50 space-y-1.5">
          <strong className="text-slate-900 flex items-center gap-1.5"><Eye className="w-4 h-4 text-indigo-700" /> ٢. محرّك «مُفَكِّك» وتتبّع الأدلة</strong>
          <p><strong>التصنيف الدقيق:</strong> يفصل بين الاستبدال الصوتي المحتمل، الحذف/الإسقاط، تبديل الترتيب (Damerau transposition)، التكرار/الإضافة، التوقف والتردد الزمني، واختلاف التعرف غير المحسوم.</p>
          <p><strong>التتبّع:</strong> كل تمرين مربوط بدليل ومستواه المعرفي (فرضية آلية / دليل صوتي GOP / مهمة مستقلة) ويُختبر انتقاله على كلمات جديدة.</p>
        </div>
        <div className="rounded-2xl border border-slate-200 p-4 bg-slate-50 space-y-1.5">
          <strong className="text-slate-900 flex items-center gap-1.5"><Layers className="w-4 h-4 text-emerald-700" /> ٣. محرّك «مِشكاة» الصرفي</strong>
          <p><strong>التقنية:</strong> محلّل صرفي وأوزان عربية حتمي داخلي + خوارزمية G2P متوافقة مع أبجدية حلبي/إقرأ (<code className="text-[11px]">arabicG2P</code>).</p>
          <p><strong>المخرج:</strong> إعادة عرض تكيفية بثلاثة أوضاع قائمة على القياس الفعلي، مع تفكيك السوابق والمضارعة والجذر غير الخطي والمقاطع.</p>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-slate-50 p-4 text-xs text-slate-700 space-y-1.5">
        <strong className="text-slate-900 flex items-center gap-1.5"><ShieldAlert className="w-4 h-4 text-amber-600" /> المراجع العلمية المحكّمة والضابط الأخلاقي</strong>
        <ul className="list-disc pr-5 space-y-1">
          <li><strong>Saiegh-Haddad, E., &amp; Taha, H. (2017):</strong> دراسة على 160 طفلًا (الصفوف 1–4) أثبتت قصور الوعي الصوتي والصرفي وتفسير الوعي الصرفي لتباين إضافي فوق الوعي الصوتي في القراءة والتهجئة.</li>
          <li><strong>Saiegh-Haddad, E. (2003):</strong> أثر المسافة الصوتية والصرفية بين العربية المحكية والفصحى في المعالجة الفونيمية واكتساب القراءة المبكرة.</li>
          <li><strong>Alabdulkader, B., et al. (2021):</strong> دراسة شملت 20 طفلًا ذوي دسلكسيا و30 في المجموعة الضابطة حول أثر حجم الطباعة والتزاحم البصري في قراءة العربية.</li>
          <li><strong>Asadi, I. A. (2017):</strong> أثر التشكيل في الدقة والطلاقة يعتمد على مستوى القارئ وطبيعة المهمة والخصائص اللغوية للكلمة، لا على قاعدة ثابتة.</li>
          <li><strong>الضابط الأخلاقي وعدم التشخيص:</strong> لا تُحفظ أي بصمة صوتية أو ملف تسجيل خام على الخادم، ولا تُصدر الأداة تشخيصًا طبيًا بل وصفًا تعليميًا داعمًا للمعلم والمختص.</li>
        </ul>
      </div>
    </section>
  </div>
);
