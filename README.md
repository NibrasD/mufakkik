---
title: Mufakkik - Arabic Dyslexia AI
emoji: "📖"
colorFrom: teal
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
---

# مُفَكِّك (Mufakkik) — منظومة الذكاء الاصطناعي لتحليل القراءة العربية

نموذج أولي علمي للمشاركة في **مسابقة الابتكار في الذكاء الاصطناعي — ADC 2026 (الجمعية الكويتية للدسلكسيا)**.
يربط الحلقة الكاملة: **رَصْد** ← **مُفَكِّك** ← **مِشكاة** اعتمادًا على نموذج فونيمات عربي مفتوح الأوزان (`MostafaMaroof/wav2vec2-arabic-phoneme-asr` - Apache-2.0) دون الاعتماد على Gemini أو Azure.

---

## طريقتا النشر على رابط موقع عام (`HTTPS`) للجنة التحكيم

> ملاحظة: تمنع المتصفحات فتح الميكروفون (`getUserMedia`) إلا عبر `https://` أو `localhost`. كلا الخيارين التاليين يوفّر رابط `https://` جاهزًا للميكروفون.

### المسار ١ (الأسرع والأمجَن): Hugging Face Docker Space (حاوية شاملة 16 GB RAM مجانًا)
1. أنشئ Space جديدًا على [Hugging Face Spaces](https://huggingface.co/new-space) باختيار **Docker -> Blank**.
2. ارفع محتويات مجلد `c:\Users\User\mufakkik` إلى مستودع الـ Space (`git push`).
3. يقرأ Space ملف `Dockerfile` وهذا `README.md` تلقائيًا (`app_port: 7860`), ويبني الواجهة + خادم Node + نموذج `Wav2Vec2 CTC` معًا على `16 GB RAM` مجانًا، ويمنحك رابط `https://huggingface.co/spaces/<user>/<space>` أو رابط المباشر `https://<user>-<space>.hf.space` لعرضه على المحكّمين.

### المسار ٢ (نطاقكم الخاص + سرعة GPU): Render / Node + Modal T4 GPU
1. انشر خادم الصوت السريع على Modal GPU:
   ```bash
   pip install modal
   modal setup
   modal secret create mufakkik-phoneme-secret MUFAKKIK_PHONEME_SECRET=your-secret-token
   modal deploy python/modal_phoneme_app.py
   ```
2. انشر واجهة الموقع وخادم Node الخفيف (< 150 MB RAM) باستخدام `render.yaml` على Render (أو على نطاقكم `https://mufakkik.hayanaqra.com`) واضبط المتغيرين:
   - `MUFAKKIK_REMOTE_PHONEME_URL` = رابط خدمة Modal الناتج
   - `MUFAKKIK_PHONEME_SECRET` = `your-secret-token`
