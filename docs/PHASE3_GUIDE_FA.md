# راهنمای کامل فاز ۳ — از نصب تا commit، تست و رفع باگ

> این راهنما برای کسی نوشته شده که با پروژه آشنا نیست. هر دستور را **عیناً** کپی کنید. هر جا نوشته شده «خروجی مورد انتظار»، اگر چیز دیگری دیدید، به بخش ۹ (جدول رفع اشکال) بروید.
> دستورها برای macOS/Linux نوشته شده‌اند؛ تفاوت Windows هر جا لازم بود ذکر شده است.
> زمان‌های ذکرشده **تخمین تقریبی و اندازه‌گیری‌نشده‌اند** (به سخت‌افزار شما بستگی دارند).

---

## ۰. یک نگاه کلی (۵ دقیقه)

**پروژه چیست؟** تشخیص ۸ کلمه‌ی انگلیسی (`down, go, left, no, right, stop, up, yes`) از کلیپ‌های ۱ ثانیه‌ای صوتی.

**فاز ۳ چه کار می‌کند؟** چند مدل را روی **گویندگانی که مدل هرگز ندیده** مقایسه می‌کند و می‌پرسد: وقتی نویز اضافه شود، مدل عمیق (CNN) کمتر از مدل کلاسیک بد می‌شود یا نه؟

| واژه | معنی ساده |
|---|---|
| **baseline** | یک مدل ساده که باید از آن بهتر باشیم (اکثریت، حدس تصادفی، رگرسیون لجستیک، SVM) |
| **CNN** | یک شبکه‌ی عصبی کوچک که «تصویر صدا» (log-mel) را می‌خواند |
| **macro-F1** | معیار اصلی؛ میانگین کیفیت تشخیص هر ۸ کلمه (عدد ۱ عالی، ۰٫۱۲۵ ≈ حدس تصادفی) |
| **speaker-disjoint** | گویندگان train / val / test از هم جدا هستند (تقلب ناخواسته ممنوع) |
| **CV گروهی** | آزمایش چندتکه‌ای روی train که هیچ گوینده‌ای بین دو تکه تقسیم نمی‌شود |
| **bootstrap** | تکنیکی برای ساختن «فاصله‌ی اطمینان»: چقدر می‌شود به یک عدد اعتماد کرد |
| **قفل test** | مجموعه‌ی test فقط **یک بار** و در آخر باز می‌شود؛ برای انتخاب مدل ممنوع است |

**چهار قانون قرمز (نقض آن‌ها نمره را می‌برد):**
1. `configs/config.yaml` را **قبل از اولین اجرا** commit کنید و بعد از دیدن نتیجه دست نزنید.
2. `--stage test` را فقط **یک بار** اجرا کنید (برنامه بار دوم را رد می‌کند).
3. هیچ عددی را دستی در گزارش ننویسید؛ همه از خروجی برنامه می‌آیند.
4. هیچ مدل/نتیجه‌ی ضعیفی را بی‌گزارش حذف نکنید.

**ضرب‌الاجل:** طبق سند، فاز ۳ تا **۲۷ آذر ۱۴۰۵** است (≈ ۱۸ دسامبر ۲۰۲۶). تاریخ commit/tag ملاک بررسی است؛ پس زود شروع کنید. برنامه‌ی پیشنهادی: روز ۱: نصب + تست + commit ۱ و ۲ + ساخت ویژگی؛ روز ۲: tune و fit (چند ساعت، شبانه اجرا شود)؛ روز ۳: test، analyze، گزارش، commit ۳، tag، push.

---

## ۱. گذاشتن فایل‌ها در مخزن

```bash
cd مسیر/پوشه‌ی/مخزن/Data-Analysis-Project      # همان پوشه‌ای که .git دارد
git checkout main
git pull origin main
git status                                      # باید بنویسد: nothing to commit, working tree clean
```

فایل zip (`Speech_Analysis_Project_phase3.zip`) را باز کنید و محتوایش را روی مخزن کپی کنید:

```bash
# macOS / Linux
rm -rf /tmp/p3 && mkdir /tmp/p3
unzip ~/Downloads/Speech_Analysis_Project_phase3.zip -d /tmp/p3
cp -R /tmp/p3/. .
```
```powershell
# Windows PowerShell
Expand-Archive $HOME\Downloads\Speech_Analysis_Project_phase3.zip -DestinationPath $env:TEMP\p3 -Force
Copy-Item $env:TEMP\p3\* . -Recurse -Force
```

حالا ببینید چه چیزهایی تغییر کرده است:

```bash
git status
```

**خروجی مورد انتظار (دقیقاً همین‌ها، نه بیشتر):**

```
modified:   .gitignore
modified:   AI_USAGE.md
modified:   PROJECT_CARD.md
modified:   README.md
modified:   configs/config.yaml
modified:   requirements.txt
modified:   tools/build_report.py
Untracked:  docs/  figures/phase3/  main_phase3.py  reports/phase3/
            src/analysis3.py  src/p3_cnn.py  src/p3_data.py  src/p3_errors.py  src/p3_eval.py
            src/p3_models.py  src/phase3_figs.py  src/pipeline3.py
            tests/synthetic.py  tests/test_phase3.py  tools/check_phase3.py
```

اگر فایل **دیگری** (مثلاً `reports/phase2.pdf` یا `src/features.py`) modified بود، یعنی مخزن شما بعد از ساخت zip تغییر کرده. تفاوت را ببینید (`git diff --stat`) و با `git checkout -- نام/فایل` به نسخه‌ی خودتان برگردانید.

---

## ۲. ساخت محیط پایتون

```bash
python3 -m venv .venv                  # Windows: python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip

# اول PyTorch (نسخه‌ی CPU کافی است و کوچک‌تر)
pip install torch --index-url https://download.pytorch.org/whl/cpu      # Linux و Windows
# macOS: pip install torch

pip install -r requirements.txt
```

بررسی نصب:

```bash
python -c "import torch, librosa, soundfile, sklearn; print('torch', torch.__version__, '| sklearn', sklearn.__version__)"
```
**مورد انتظار:** یک خط با نسخه‌ها، بدون خطا. نسخه‌ی scikit-learn باید **کمتر از ۱٫۱۱** باشد.

**داده:** باید پوشه‌ی `data/mini_speech_commands/` (با ۸ زیرپوشه) از فاز ۱ و ۲ روی سیستم شما باشد:

```bash
ls data/mini_speech_commands
```
اگر نبود: `python main.py --skip-figures` (دانلود و بررسی داده). بعد از آن حتماً `git status` بزنید؛ اگر فایل‌های فاز ۱ تغییر کرده بودند: `git checkout -- reports/phase1 figures/phase1 configs/splits` (split قفل‌شده است و نباید عوض شود).

---

## ۳. (اختیاری) اگر کامپیوتر ضعیف است — **فقط قبل از commit ۱**

بعد از commit ۱ هیچ تغییری در config مجاز نیست. اگر RAM شما کمتر از ۸ گیگ است یا زمان کم دارید، می‌توانید **همین حالا** این مقادیر را در `configs/config.yaml` (زیر `phase3`) کم کنید: `cnn.fixed.max_epochs` (مثلاً ۱۵)، `cnn.seeds_main` (مثلاً `[42, 43]`). اگر عددی را عوض کردید، همان عدد را در `reports/phase3/report_template.md` هم عوض کنید (`grep -n "۲۵" reports/phase3/report_template.md`). اگر مطمئن نیستید، **دست نزنید**؛ مقدارهای پیش‌فرض استاندارد هستند.

---

## ۴. چک اولیه (قبل از هر commit)

```bash
python tools/check_phase3.py --pre
```

**خروجی مورد انتظار:** همه‌ی بخش‌ها PASS، به‌جز یک FAIL درباره‌ی `config.yaml has UNCOMMITTED changes` — این طبیعی است و با commit ۱ برطرف می‌شود. اگر `import ... FAIL` دیدید، بخش ۲ را دوباره بزنید. اگر `missing data folders` دیدید، داده را آماده کنید.

---

## ۵. commit شماره‌ی ۱ — «انجماد» پیکربندی (قبل از اولین اجرا)

این commit ثابت می‌کند تنظیمات پیش از دیدن نتیجه تعیین شده‌اند (همان کاری که در فاز ۲ کردید).

```bash
git add configs/config.yaml PROJECT_CARD.md
git commit -m "phase3: freeze config (model families, tuning grids, noise/gain conditions, test-once rule) before the first Phase-3 run"
git push origin main
```

---

## ۶. تست واحد (unit test)

```bash
python -m pytest tests -q
```

**خروجی مورد انتظار:** چیزی شبیه `NN passed` (و **صفر failed**). تست‌های فاز ۱ و ۲ هم در همین اجرا می‌آیند. تست `test_cnn_forward_and_train_smoke` باید **passed** باشد (نه skipped)؛ اگر skipped بود یعنی torch نصب نیست.

**این تست‌ها چه چیزی را ثابت می‌کنند؟**

| تست | چه خطایی را می‌گیرد |
|---|---|
| `test_speaker_folds_...` | هیچ گوینده‌ای بین دو fold تقسیم نمی‌شود |
| `test_scaler_is_fitted_on_training_rows_only` | نشت آماری پیش‌پردازش |
| `test_macro_f1_from_confusion_matches_sklearn` | درستی فرمول macro-F1 |
| `test_cluster_bootstrap_...` | درستی bootstrap و جفت‌بودن مقایسه‌ها |
| `test_split_gap_...` | پروتکل گروهی واقعاً گوینده‌ی مشترک ندارد |
| `test_gain_clips_and_logmel_norm_...` | clipping، کف −۸۰ dB، و اینکه آمار CNN فقط از train است |
| `test_error_taxonomy_...` | دسته‌بندی خطاها ناسازگار و کامل است |
| `test_end_to_end_synthetic_and_test_lock` | کل زنجیره (روی داده‌ی ساختگی)، **قفل test**، baseline تصادفی ≈ ۰٫۱۲۵ |
| `test_quick_run_does_not_consume_...` | اجرای آزمایشی قفل را نمی‌سوزاند؛ foldها ذخیره می‌شوند؛ tune پس از test علامت می‌خورد |
| `test_cnn_forward_and_train_smoke` | شکل ورودی/خروجی CNN و آموزش کوتاه |

اگر چیزی failed شد: **متن کامل خطا** را کپی کنید و جدول بخش ۹ را ببینید.

---

## ۷. commit شماره‌ی ۲ — کد

```bash
git add main_phase3.py src/p3_cnn.py src/p3_data.py src/p3_errors.py src/p3_eval.py src/p3_models.py \
        src/pipeline3.py src/analysis3.py src/phase3_figs.py tests/synthetic.py tests/test_phase3.py \
        tools/check_phase3.py tools/build_report.py requirements.txt .gitignore README.md docs \
        reports/phase3/report_template.md reports/phase3/tables/.gitkeep figures/phase3/.gitkeep
git commit -m "phase3: modelling pipeline (speaker-grouped CV, CNN, one-time test, cluster bootstrap, error analysis), tests, report template"
git push origin main
git status          # فقط AI_USAGE.md باید modified باقی مانده باشد
```

---

## ۸. اجرای پروژه

### ۸-۱. ساخت ویژگی‌ها (پرهزینه‌ترین مرحله‌ی آماده‌سازی)

```bash
python main_phase3.py --stage build --procs 2
```
زمان تقریبی: ۱۰ تا ۳۰ دقیقه. اگر کامپیوتر قوی دارید `--procs 4`؛ اگر خطای حافظه گرفتید `--procs 1`.

**خروجی مورد انتظار:** خط‌هایی مثل `clean features train (...)`, `train-augmented features`, `test condition white_20dB` … و در پایان `phase-3 feature build finished`. بعد بررسی کنید:

```bash
ls data/features3 | head -30
cat data/features3/consistency_with_phase2.json
```
مقدار هر کلید باید `"identical"` یا `"phase-2 cache not found (skipped)"` باشد. اگر `MISMATCH` دیدید، **متوقف شوید** (بخش ۹).

### ۸-۲. تست دودی سریع (`--quick`) — بررسی اینکه کل لوله‌کشی کار می‌کند

```bash
python main_phase3.py --stage all --quick
```
این اجرا فقط با شبکه‌ی خیلی کوچک و ۲ epoch است؛ **نتیجه‌ی آن بی‌ارزش است** و فقط نشان می‌دهد برنامه خطا نمی‌دهد. **قفل test را نمی‌سوزاند.**
**مورد انتظار:** بدون traceback تمام شود و `analysis finished` چاپ کند.

بعد خروجی‌های آزمایشی را **حتماً پاک کنید** (فقط فایل‌های untracked را پاک می‌کند):

```bash
git clean -nd reports/phase3 figures/phase3 configs/phase3_selection.json configs/phase3_cv_folds.csv   # پیش‌نمایش
git clean -fd reports/phase3 figures/phase3 configs/phase3_selection.json configs/phase3_cv_folds.csv   # حذف واقعی
git status        # باید فقط AI_USAGE.md را modified نشان دهد
```

### ۸-۳. اجرای واقعی — مرحله به مرحله

**الف) tune: انتخاب hyperparameter (فقط train و val)**
```bash
python main_phase3.py --stage tune
```
زمان تقریبی: ۳۰ دقیقه تا چند ساعت (SVM و CNN سنگین‌ترند). بعد:
```bash
cat configs/phase3_selection.json
```
بررسی کنید: `"quick_mode": false`، `"tuned_after_test_evaluation": false`، `"config_yaml_uncommitted_changes": false`، و `primary_baseline` یکی از `lr_mfcc` یا `svm_mfcc` باشد.

**ب) fit: آموزش مدل‌های نهایی (۲ رژیم آموزش، ۳ seed برای CNN)**
```bash
python main_phase3.py --stage fit
```
زمان تقریبی: ۱ تا ۳ ساعت.

**ج) دروازه‌ی اعتبارسنجی — پیش از مصرف قفل test**
```bash
python tools/check_phase3.py --val
```
**مورد انتظار:** همه‌ی مدل‌ها PASS و macro-F1 روی val «به‌وضوح بالاتر از ۰٫۱۲۵». اگر خط `did not learn: DO NOT run --stage test` دیدید، **test را اجرا نکنید**؛ اول باگ را پیدا کنید (بخش ۹).

**د) test: ارزیابی نهایی — فقط یک بار**
```bash
python main_phase3.py --stage test
```
اگر دوباره اجرا کنید، عمداً خطای `TEST ALREADY EVALUATED` می‌دهد. این رفتار **درست** است.

**هـ) analyze: بوت‌استرپ، جدول‌ها، شکل‌ها، خلاصه**
```bash
python main_phase3.py --stage analyze
```

### ۸-۴. چک کامل بعد از اجرا

```bash
python tools/check_phase3.py --post
```
**مورد انتظار:** `0 fail`. هشدارهای WARN درباره‌ی «TODO باز» و «PDF هنوز ساخته نشده» فعلاً طبیعی‌اند.

### ۸-۵. اثبات اینکه test فقط یک بار و آخر باز شد (برای دفاع)

```bash
ls -l --time-style=full-iso configs/phase3_selection.json reports/phase3/test_evaluation_record.json   # macOS: ls -lT
git log --format='%h %ad %s' --date=iso | head -5
```
زمان فایل انتخاب (`selection`) باید **قبل** از `test_evaluation_record.json` باشد، و commit «freeze config» باید قبل از هر نتیجه باشد.

---

## ۹. جدول رفع اشکال (علامت ← علت ← کار)

| علامت | علت محتمل | کار |
|---|---|---|
| `ModuleNotFoundError: librosa / torch / soundfile` | بسته نصب نیست یا venv فعال نیست | `source .venv/bin/activate` و بخش ۲ |
| `RuntimeError: PyTorch is required` | torch نصب نیست | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| `FileNotFoundError: ... meta.csv` یا `clean_train.npz` | ویژگی‌ها ساخته نشده | `python main_phase3.py --stage build` |
| ساخت ویژگی «Killed» / `MemoryError` | RAM کم | `--procs 1`، برنامه‌های دیگر را ببندید |
| `consistency ... MISMATCH` | ویژگی فاز ۳ با کش فاز ۲ فرق دارد (config فاز ۲ تغییر کرده یا کش قدیمی) | `git diff HEAD~3 -- configs/config.yaml` و بخش `phase2` را بررسی کنید؛ سپس `python main_phase3.py --stage build --force` |
| `ValueError: inconsistent numbers of samples` | کش قدیمی/ناقص | `rm -rf data/features3` و دوباره build |
| `FileNotFoundError: configs/phase3_selection.json` | tune اجرا نشده | `--stage tune` |
| `missing CNN weights ... run --stage fit` | fit کامل نشده | `--stage fit` (test دست‌نخورده است) |
| `TEST ALREADY EVALUATED` | بار دوم test | **عادی است.** فقط اگر باگ واقعی در کد test بود: `--allow-test-rerun` و در گزارش به‌عنوان انحراف از پروتکل بنویسید |
| `check_phase3 --val` : مدلی `did not learn` | ویژگی/برچسب/آموزش مشکل دارد | لاگ آموزش را ببینید (`reports/phase3/tables/cnn_history_*.csv`: آیا `val_macro_f1` بالا می‌رود؟)؛ `data/features3` را حذف و دوباره build کنید |
| CNN خیلی کند است | CPU ضعیف | `threads` در config (فقط قبل از freeze!) یا کم‌کردن epoch/seed (بخش ۳) |
| `check_phase3 --post`: `phase3 config CHANGED after tuning` | بعد از tune فایل config را عوض کرده‌اید | تغییر را `git checkout -- configs/config.yaml` برگردانید؛ اگر تغییر لازم بود، باید همه‌چیز را از tune دوباره و با گزارش «اکتشافی» انجام دهید |
| `build_report`: `Refusing to build a PDF from a smoke-test summary` | summary از اجرای `--quick`/ساختگی است | `--stage analyze` را روی اجرای واقعی دوباره بزنید |
| `placeholder(s) not found` | کلیدی در summary نیست | `python main_phase3.py --stage analyze` را دوباره بزنید؛ اگر ماند، متن خطا را بفرستید |
| `git push` رد شد (rejected) | مخزن راه دور جلوتر است | `git pull --rebase origin main` سپس `git push origin main` |
| `FutureWarning` از sklearn | هشدار بی‌خطر | نادیده بگیرید |
| روی Windows: `RuntimeError ... multiprocessing` | اجرا از داخل notebook/تعاملی | برنامه را از ترمینال با `python main_phase3.py ...` اجرا کنید |

اگر چیزی در این جدول نبود: ۴۰ خط آخر خروجی ترمینال + خروجی `python tools/check_phase3.py --post` را کپی کنید و بفرستید.

---

## ۱۰. بازبینی دستی نتیجه‌ها (۱۵ دقیقه، برای فهمیدن و دفاع)

1. **جدول اصلی:** `reports/phase3/tables/model_comparison_test_clean.csv` — اکثریت ≈ ۰٫۰۳، تصادفی ≈ ۰٫۱۲۵؛ baseline و CNN باید خیلی بالاتر باشند. اگر چیزی بالای ۰٫۹۹ بود مشکوک شوید (نشت).
2. **پیروزی CNN؟** `reports/phase3/tables/q1_summary_0dB.csv` — ستون آخر (`baseline drop - CNN drop`) و فاصله‌ی اطمینان. اگر بازه صفر را شامل شود، یعنی تفاوت قابل‌اتکا نیست؛ **این هم نتیجه‌ی معتبر است** و نباید «درستش» کنید.
3. **شکل‌ها:** `figures/phase3/fig07_noise_curves.png` (افت با نویز)، `fig08_q1...` (مقایسه‌ی CNN و baseline)، `fig05` (ماتریس درهم‌ریختگی).
4. **قفل test:** `reports/phase3/test_evaluation_record.json` باید `"quick": false` و `"was_rerun": false` داشته باشد.
5. **Q2:** `reports/phase3/tables/q2_random_vs_speaker_split.csv` — شکاف کوچک هم معتبر است؛ فقط بنویسید «در این زیرمجموعه اثر محدود بود».

---

## ۱۱. تکمیل دو TODO گزارش و ساخت PDF

1. فایل `reports/phase3/tables/worst_errors_clean.csv` را باز کنید. هر ردیف یک خطای مطمئن CNN است (نام فایل، برچسب واقعی، پیش‌بینی). حدود ۸ کلیپ را پیدا کنید و **گوش دهید**:
   ```bash
   find data/mini_speech_commands -name "نام_فایل.wav"
   afplay مسیر/فایل.wav          # macOS | Linux: aplay مسیر/فایل.wav | Windows: فایل را دوبار کلیک کنید
   ```
   برای هر کلیپ تعیین کنید: برچسب اشتباه داده؟ شباهت آوایی؟ کیفیت ضبط؟ خطای مدل؟
2. در `reports/phase3/report_template.md` دو بلوک `[[TODO: ...]]` (بخش ۱۰) را با **نتیجه‌ی خودتان** عوض کنید (مثلاً «از ۸ کلیپ، ۳ مورد برچسب مشکوک، ۴ مورد شباهت آوایی go/no …»). فقط چیزی بنویسید که واقعاً شنیده/دیده‌اید.
3. گزارش را بسازید:
   ```bash
   python tools/build_report.py --phase 3 --pdf
   ```
   اگر Chrome نصب نیست، فایل `reports/phase3/build/report.html` را در مرورگر باز کنید و Print → Save as PDF با نام `reports/phase3.pdf`.
4. PDF را **ورق بزنید**: شکل‌ها دیده شوند، جدول‌ها خالی نباشند، هیچ `MISSING` یا `TODO` نمانده باشد.
5. چک نهایی: `python tools/check_phase3.py --post` → `0 fail` و دیگر WARN درباره‌ی TODO/PDF نباید باشد.

بعد `AI_USAGE.md` (بخش «فاز ۳») را باز کنید و فقط مواردی را که **واقعاً انجام داده‌اید** با `[x]` تیک بزنید.

---

## ۱۲. commit شماره‌ی ۳ و tag

```bash
git add configs/phase3_selection.json configs/phase3_cv_folds.csv \
        reports/phase3 figures/phase3 reports/phase3.pdf AI_USAGE.md
git status                       # بازبینی: models/ و data/ نباید در فهرست باشند
git commit -m "phase3: benchmark (baselines + CNN) on unseen speakers, noise/gain robustness, uncertainty, error analysis, report"
git tag phase-3
git push origin main
git push origin phase-3
```
در GitHub بررسی کنید: تگ `phase-3` وجود دارد و `reports/phase3.pdf` باز می‌شود.

---

## ۱۳. چک‌لیست انطباق با سند (برای اطمینان نهایی)

| الزام سند فاز ۳ | کجا | ✓ |
|---|---|---|
| هدف پیش‌بینی، واحد، زمان در دسترس‌بودن ویژگی، کاربرد | گزارش بخش ۲ | ☐ |
| baseline ساده (اکثریت/تصادفی) و کلاسیک (LR/SVM روی MFCC) | بخش ۴ و ۶ | ☐ |
| طراحی ارزیابی گروهی (گوینده) | بخش ۳، `configs/splits/`، `configs/phase3_cv_folds.csv` | ☐ |
| جلوگیری از نشت در پیش‌پردازش | بخش ۳ + تست scaler | ☐ |
| حداقل ۳ خانواده‌ی مدل | اکثریت، LR، SVM، HistGB، CNN | ☐ |
| tuning فقط با train/val، test قفل، ثبت فضای جست‌وجو | بخش ۵، `configs/phase3_selection.json`، `test_evaluation_record.json` | ☐ |
| معیارهای چندگانه | macro-F1، precision/recall/F1، ROC-AUC، PR-AUC، ECE (بخش ۶) | ☐ |
| عدم قطعیت | bootstrap گروهی، پراکندگی fold، seed (بخش ۷) | ☐ |
| تحلیل خطا | بخش ۱۰ + `worst_errors_clean.csv` + بررسی دستی | ☐ |
| مسیر د: مدل صوتی اصلی (CNN) | `src/p3_cnn.py` | ☐ |
| مسیر د: recall هر کلیدواژه و confusion matrix | بخش ۶ | ☐ |
| مسیر د: ارزیابی نویز/gain و افت نسبت به تمیز | بخش ۸ | ☐ |
| خروجی: گزارش، جدول baseline/مدل، کد، پیکربندی، tag | `reports/phase3.pdf`، tables، `src/`، config، `phase-3` | ☐ |

---

## ۱۴. آمادگی برای دفاع — پرسش‌های محتمل

1. **چرا split بر پایه‌ی گوینده؟** چون صدای یک نفر در train و test باعث می‌شود مدل «آدم» را یاد بگیرد نه «کلمه» را؛ عدد خوش‌بینانه می‌شود (Q2 همین را می‌سنجد).
2. **چرا macro-F1 و نه accuracy؟** هر ۸ کلاس به یک اندازه مهم‌اند و در فرمان صوتی خطای هر کلمه هزینه‌ی خودش را دارد؛ accuracy کلاس‌های پرتکرار را بیشتر وزن می‌دهد.
3. **StandardScaler چرا داخل Pipeline است؟** تا در هر fold فقط روی داده‌ی آموزشی همان fold برازش شود (نشت آماری نداشته باشیم).
4. **test چه زمانی و چند بار باز شد؟** یک بار، بعد از freeze انتخاب؛ شاهد: `test_evaluation_record.json` + هش + commitها.
5. **چرا bootstrap روی گوینده نه روی کلیپ؟** کلیپ‌های یک گوینده مستقل نیستند؛ bootstrap کلیپ‌محور CI را بیش‌ازحد باریک می‌کند.
6. **چرا دو رژیم آموزش (clean+aug و clean-only)؟** در رژیم augment، نوع نویز آموزش با نویز test هم‌خانواده است؛ clean-only «نویز دیده‌نشده» را می‌سنجد.
7. **اگر CI اختلاف CNN و baseline صفر را شامل شد؟** یعنی با این داده نمی‌توان ادعای برتری کرد؛ همین را صادقانه گزارش می‌کنیم.
8. **آیا ادعای علّی دارید؟** خیر؛ فقط ارتباط پیش‌بینانه (بخش ۱۱ گزارش).
9. **ECE یعنی چه؟** اختلاف میانگین «اطمینان مدل» و «درستی واقعی»؛ زیاد یعنی مدل بیش‌اطمینان (در نویز مهم است).
10. **چرا کف −۸۰ dB برای log-mel؟** zero-padding مقدار −۱۰۰ dB می‌دهد و آمار نرمال‌سازی را خراب می‌کرد.
11. **یک نمونه خطا را توضیح دهید.** (از `worst_errors_clean.csv` و شنیدن خودتان.)
12. **اگر دوباره tune می‌کردید؟** هر تغییر پس از دیدن نتیجه «اکتشافی» است و باید اعلام شود.

---

## ۱۵. خلاصه‌ی یک‌صفحه‌ای دستورها

```bash
# ۱ فایل‌ها را کپی کنید و محیط را بسازید (بخش ۱ و ۲)
python tools/check_phase3.py --pre
git add configs/config.yaml PROJECT_CARD.md && git commit -m "phase3: freeze config ..." && git push origin main   # commit 1
python -m pytest tests -q
git add <فهرست بخش ۷> && git commit -m "phase3: modelling pipeline ..." && git push origin main                  # commit 2
python main_phase3.py --stage build --procs 2
python main_phase3.py --stage all --quick   &&  git clean -fd reports/phase3 figures/phase3 configs/phase3_selection.json configs/phase3_cv_folds.csv
python main_phase3.py --stage tune
python main_phase3.py --stage fit
python tools/check_phase3.py --val                       # فقط اگر همه PASS بود ادامه دهید
python main_phase3.py --stage test                       # فقط یک بار!
python main_phase3.py --stage analyze
python tools/check_phase3.py --post
# TODOهای گزارش را تکمیل کنید (بخش ۱۱)
python tools/build_report.py --phase 3 --pdf
git add configs/phase3_selection.json configs/phase3_cv_folds.csv reports/phase3 figures/phase3 reports/phase3.pdf AI_USAGE.md
git commit -m "phase3: benchmark ... report" && git tag phase-3 && git push origin main && git push origin phase-3   # commit 3
```
