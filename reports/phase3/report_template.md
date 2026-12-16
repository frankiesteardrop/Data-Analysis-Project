---
title: "گزارش فاز ۳: مدل‌سازی پیش‌بینانه و طراحی آزمایش (Google Speech Commands، مسیر د)"
---

**درس تحلیل داده، پاییز ۱۴۰۵** — فاطمه محرابی، شماره‌ی دانشجویی ۴۰۳۱۰۰۵۸۱
**مخزن:** https://github.com/frankiesteardrop/Data-Analysis-Project — **تگ:** `phase-3`

> اعداد، جدول‌ها و جمله‌های «یافته» در این گزارش به‌صورت خودکار از `reports/phase3/phase3_summary.json` و `reports/phase3/tables/*.csv` (خروجی `python main_phase3.py`) درج شده‌اند؛ جمله‌های مقایسه‌ای (برتری/عدم برتری) با قاعده‌ای ثابت از فاصله‌ی اطمینان bootstrap ساخته می‌شوند و از پیش نوشته نشده‌اند. شکل‌ها در `figures/phase3/` با همان اجرا ساخته می‌شوند. **مجموعه‌ی test دقیقاً یک بار ارزیابی شده است** ({{protocol.test_evaluated_at}}؛ ارزیابی مجدد: {{protocol.test_rerun}}). فقط بندهای علامت‌خورده با «بررسی دستی» نیاز به نگاه شخصی به شکل‌ها یا شنیدن کلیپ‌ها دارند.

# ۱. خلاصه و یافته‌های اصلی

فاز ۳ سؤال‌های ثبت‌شده در `PROJECT_CARD.md` را با یک طراحی ارزیابی معتبر جواب می‌دهد: چند خانواده‌ی مدل (قاعده‌ی اکثریت، رگرسیون لجستیک، SVM هسته‌ای، boosting درختی و CNN کوچک روی log-mel) روی **گویندگان دیده‌نشده** سنجیده می‌شوند؛ hyperparameterها فقط با train (CV گروهی بر پایه‌ی گوینده) و val انتخاب می‌شوند؛ test قفل بوده و یک‌بار باز شده است.

- **عملکرد روی گویندگان دیده‌نشده (test تمیز، macro-F1 با CI ۹۵٪ از bootstrap روی گوینده):** baseline کلاسیک انتخاب‌شده ({{selection.primary_baseline_label}}) {{test_clean.baseline.macro_f1_ci}}؛ CNN {{test_clean.cnn.macro_f1_ci}}؛ HistGB {{test_clean.hgb_mfcc_eng.macro_f1_ci}}. حدهای پایین: اکثریت {{test_clean.majority.macro_f1_ci}}، حدس تصادفی (میانگین ۲۰۰ تکرار) {{test_clean.uniform_random.macro_f1_ci}}.
- **Q1 (تمیز):** {{verdict.main_clean}}
- **Q1 (نویز سفید، ۰ dB):** {{verdict.main_white}}
- **Q1 (نویز صورتی، ۰ dB):** {{verdict.main_pink}}
- **Q1 (babble، ۰ dB):** {{verdict.main_babble}}
- **Q2 (شکاف تعمیم به گوینده):** با مدل {{q2.model}} روی ادغام train+val: macro-F1 با fold تصادفی کلیپ‌ها {{q2.random_mean}} و با fold مستقل از گوینده {{q2.speaker_mean}}؛ شکاف = {{q2.gap}} (بخش ۹).
- **Q3 (ساختار خطا):** بزرگ‌ترین خطای ترتیبی CNN روی test تمیز: {{errors.cnn.top_confusion}}؛ برای baseline: {{errors.baseline.top_confusion}} (بخش ۱۰).

همه‌ی ادعاها «پیش‌بینانه»اند، نه علّی؛ و فقط برای تک‌کلمه‌های انگلیسی ضبط‌شده با دستگاه‌های نامشخص معتبرند (بخش ۱۱ و ۱۲).

# ۲. هدف پیش‌بینی و تصمیم

| مورد | تعریف |
|---|---|
| متغیر هدف | برچسب کلیدواژه، ۸ کلاس: `down, go, left, no, right, stop, up, yes` (نام پوشه‌ی فایل). کلاس Silence/Unknown در این زیرمجموعه وجود ندارد (فاز ۱). |
| واحد پیش‌بینی | یک کلیپ WAV (۱ ثانیه، ۱۶ kHz، mono؛ کوتاه‌تر با zero-padding در انتها). |
| واحد split | **گوینده** (شناسه‌ی هش‌شده). واحد split با واحد پیش‌بینی فرق دارد. |
| ویژگی‌های ورودی (در زمان استنتاج در دسترس) | فقط محتوای صوتی همان کلیپ: خلاصه‌ی MFCC-۱۳ (۵۲ ویژگی)، ۱۶ ویژگی مهندسی‌شده‌ی فاز ۲ و log-mel ‏۶۴×۱۰۱ برای CNN. |
| ورودی‌های ممنوع | شناسه‌ی گوینده، نام فایل، اندیس `nohash`، برچسب کلاس‌های همسایه، و متغیرهای تشخیصی (`rms_dbfs`، طول معتبر، f0) که فقط برای تحلیل خطا استفاده می‌شوند. |
| کاربرد خروجی | مدل برای یک فرمان صوتی کوچک است: تصمیم می‌گیرد کدام فرمان گفته شده است. تصمیم پشتیبانی‌شده: **آیا مدل آموزش‌دیده روی گویندگان مشخص در برابر گوینده‌ی جدید و نویز، به‌قدر کافی قابل اتکاست و کدام نمایش/مدل نسبت به baseline ارزش افزوده دارد؟** |
| هزینه‌ی خطا | خطای نوع اول: اجرای فرمان نادرست (مثلاً `stop` به‌جای `go`) که پرهزینه‌تر است؛ خطای نوع دوم: ازدست‌رفتن فرمان درست (کاربر تکرار می‌کند). به همین دلیل علاوه بر macro-F1، recall هر کلیدواژه و precision هر کلیدواژه جدا گزارش می‌شود. |
| معیار اصلی | macro-F1 روی گویندگان دیده‌نشده؛ accuracy فقط تکمیلی است (۸ کلاس تقریباً متوازن ولی accuracy اکثریت و تصادفی را گمراه‌کننده می‌کند). |

# ۳. طراحی ارزیابی

![طراحی ارزیابی](../../figures/phase3/fig01_evaluation_design.png)

*شکل ۱ — جریان داده: split به‌سطح گوینده؛ CV گروهی روی train برای مدل‌های کلاسیک؛ val برای CNN؛ test قفل تا مرحله‌ی نهایی.*

**اندازه‌ها.** train: {{design.n_train}} کلیپ از {{design.n_train_speakers}} گوینده (به‌علاوه‌ی {{design.n_train}} نسخه‌ی augment‌شده → {{design.n_train_plus_aug}} نمونه‌ی آموزشی)؛ val: {{design.n_val}} کلیپ از {{design.n_val_speakers}} گوینده؛ test: {{design.n_test}} کلیپ از {{design.n_test_speakers}} گوینده. تقاطع گویندگان بین هر سه جفت split تهی است (آزمون `tests/test_split.py`).

**کنترل‌های نشت (قبل از هر نتیجه ثبت شده‌اند).**

| خطر نشت | کنترل | محل |
|---|---|---|
| هویت گوینده | split، CV و bootstrap همه بر پایه‌ی گوینده؛ نسخه‌ی augment‌شده‌ی هر کلیپ هم‌گروه با کلیپ مبدأ است | `speaker_folds`، `p3_eval.py` |
| آمار پیش‌پردازش | `StandardScaler` داخل `Pipeline` و در هر fold فقط روی بخش آموزشی برازش می‌شود؛ آمار نرمال‌سازی CNN (میانگین/انحراف هر باند mel) فقط از train تمیز | `make_estimator`، `LogMelNorm.fit` |
| augmentation | فقط train؛ ارزیابی همیشه روی کلیپ‌های تمیز (CV/val) یا شرایط نویز test | `assert_train_only` |
| نویز babble | از کلیپ‌های **همان split** ساخته می‌شود (babble test از کلیپ‌های test)، با seed جدا از فاز ۲ | `p3_data.build` |
| انتخاب ویژگی / vocabulary | انتخاب ویژگی انجام نمی‌شود (همه‌ی ویژگی‌های فاز ۲ ثابت‌اند)؛ vocabulary وجود ندارد (مسئله‌ی صوتی) | — |
| انتخاب مدل | فقط macro-F1 روی گویندگان دیده‌نشده‌ی train-CV/val؛ آستانه‌های تحلیل خطا از آمار train؛ «جفت‌های اشتباه‌شونده» از پیش‌بینی val نه test | `select_best`، `fixed_confusable_pairs` |
| استفاده‌ی دوباره از test | `--stage test` بدون `--allow-test-rerun` بار دوم اجرا نمی‌شود؛ هش sha256 انتخاب منجمد در `test_evaluation_record.json` ثبت می‌شود | `stage_test` |

**شواهد پیش‌ثبت‌نام.** commit محیط هنگام tuning: `{{protocol.git_head_at_tuning}}`؛ تغییر ثبت‌نشده در `configs/config.yaml` هنگام tuning: {{protocol.config_uncommitted_at_tuning}} (باید False باشد)؛ انتخاب منجمد پس از test تغییر نکرده است: {{protocol.selection_unchanged_since_test}}؛ هش انتخاب: `{{protocol.selection_sha256}}`؛ tuning پس از باز شدن test انجام شده است: {{protocol.tuned_after_test}} (باید False باشد). تخصیص foldهای CV (شناسه‌ی هش‌شده‌ی گوینده ← fold) در `configs/phase3_cv_folds.csv` ذخیره شده است.

**شرایط ارزیابی test (یک‌بار).** تمیز، سه نوع نویز (white، pink، babble) در SNR های ۲۰، ۱۰، ۵، ۰ dB، و تغییر gain به‌اندازه‌ی ‎−۲۰، ‎−۱۰، ‎+۱۰، ‎+۲۰ dB با clipping در ±۱ (جمعاً {{design.n_conditions_test}} شرط). SNR نسبت توان سیگنال معتبر به توان نویز است (فاز ۲).

# ۴. خانواده‌های مدل و baselineها

| خانواده | مدل | ورودی | چرا |
|---|---|---|---|
| قاعده‌ی ساده | اکثریت (کلاس پرتکرار train)؛ حدس تصادفی یکنواخت | — | کف عملکرد؛ نشان می‌دهد چرا accuracy تنها کافی نیست |
| خطی | `StandardScaler` + رگرسیون لجستیک چندکلاسه | MFCC-خلاصه (۵۲) | baseline کلاسیک سازگار با کارت پروژه |
| هسته‌ای (غیرخطی) | `StandardScaler` + SVM با هسته‌ی RBF | MFCC-خلاصه (۵۲) | baseline کلاسیک غیرخطی |
| ensemble درختی | `HistGradientBoostingClassifier` | MFCC + ۱۶ ویژگی مهندسی‌شده (۶۸) | ارزیابی ارزش ویژگی‌های دامنه‌ای و مدل ensemble |
| مدل صوتی اصلی | CNN کوچک روی log-mel ‏۶۴×۱۰۱ | log-mel | مدل اصلی KWS |

**معماری CNN.** چهار بلوک `Conv3×3 → BatchNorm → ReLU → MaxPool2×2` با کانال‌های `w, 2w, 4w, 4w`، سپس `AdaptiveAvgPool → Dropout → Linear(۸)`. تعداد پارامتر مدل انتخاب‌شده: {{selection.cnn.n_params}} (کوچک نسبت به ≈{{design.n_train_plus_aug}} نمونه‌ی آموزشی؛ تناسب پیچیدگی با اندازه‌ی داده). ورودی: log-mel با کف ‎−۸۰ dB نسبت به بیشینه‌ی همان کلیپ (zero-padding در فاز ۲ مقدار ‎−۱۰۰ dB می‌دهد و بدون کف، آمار نرمال‌سازی را خراب می‌کرد) و نرمال‌سازی هر باند با آمار train. سطح مطلق صدا حفظ می‌شود تا حساسیت به gain سنجیده شود (بخش ۸).

**دو رژیم آموزش.** (الف) `clean+aug` (رژیم اصلی): کلیپ‌های تمیز + یک نسخه‌ی augment‌شده‌ی train (gain ‎±۶ dB، shift ‎±۱۰۰ ms، با احتمال ۰٫۵ نویز white/pink/babble با SNR ∈ {۵، ۱۰، ۲۰})؛ (ب) `clean-only`: همان hyperparameterها فقط روی کلیپ‌های تمیز؛ برای دیدن اینکه نتیجه‌ی استحکام به augmentation وابسته است یا نه. نکته‌ی اعتبار: در رژیم الف نوع و بازه‌ی SNR نویز آموزش با نویز test **هم‌خانواده** است؛ پس فقط ۰ dB (خارج از بازه‌ی آموزش ۵–۲۰) و رژیم ب «نویز دیده‌نشده» را می‌سنجند.

# ۵. تنظیم hyperparameter

**قاعده‌ی ثابت (config).** مدل‌های کلاسیک: CV پنج‌تکه‌ی گروهی بر پایه‌ی گوینده روی train؛ معیار = میانگین macro-F1 روی گویندگان کنارگذاشته‌شده؛ در تساوی (اختلاف کمتر از `۱e-۴`) ورودی ساده‌تر (زودتر در فهرست). CNN: انتخاب با macro-F1 روی val و early stopping (patience=۵، حداکثر ۲۵ epoch). هیچ‌یک از این انتخاب‌ها از test استفاده نمی‌کنند.

| مدل | فضای جست‌وجو | انتخاب‌شده | CV macro-F1 (میانگین ± انحراف) |
|---|---|---|---|
| LR (MFCC) | C ∈ {۰٫۰۱، ۰٫۱، ۱، ۱۰} | {{selection.lr_mfcc.params}} | {{selection.lr_mfcc.cv}} |
| SVM-RBF (MFCC) | C ∈ {۱، ۱۰، ۱۰۰} × gamma ∈ {scale، ۰٫۰۱} | {{selection.svm_mfcc.params}} | {{selection.svm_mfcc.cv}} |
| HistGB (MFCC+eng) | lr ∈ {۰٫۰۵، ۰٫۱} × max_leaf_nodes ∈ {۱۵، ۳۱}؛ ثابت: ۲۰۰ تکرار، L2=۱ | {{selection.hgb_mfcc_eng.params}} | {{selection.hgb_mfcc_eng.cv}} |
| CNN (log-mel) | width ∈ {۱۶، ۳۲} × dropout ∈ {۰٫۲، ۰٫۴}؛ ثابت: AdamW، lr=۰٫۰۰۲، wd=۱e-۴، batch=۶۴ | {{selection.cnn.params}} | val macro-F1 = {{selection.cnn.val_f1}} (epoch {{selection.cnn.best_epoch}}) |

**baseline کلاسیک اصلی Q1.** طبق قاعده‌ی پیش‌ثبت‌شده، از بین LR و SVM مدلی که CV بالاتری دارد، baseline سؤال اصلی است: **{{selection.primary_baseline_label}}** (قبل از دیدن test تعیین شد).

![tuning](../../figures/phase3/fig02_tuning.png)

*شکل ۲ — نقطه‌های روشن: macro-F1 هر fold؛ نقطه‌ی تیره با میله‌ی خطا: میانگین ± انحراف معیار؛ خط‌چین عمودی: انتخاب. (g0، g1، … اندیس نقطه‌ی شبکه در `reports/phase3/tables/tuning_cv_*.csv`.)*

جدول کامل نتایج CV برای هر مدل در همان فایل‌ها ثبت شده است؛ نمونه — SVM:

{{@tuning_cv_svm_mfcc.csv|params,cv_macro_f1_mean,cv_macro_f1_sd,selected}}

![CNN](../../figures/phase3/fig03_cnn_training.png)

*شکل ۳ — منحنی آموزش CNN برای seedهای مختلف (خط پیوسته: train، خط‌چین: val).*

# ۶. نتایج روی گویندگان دیده‌نشده (test تمیز)

{{@model_comparison_test_clean.csv|model,train_regime,macro_f1_ci,accuracy,roc_auc,pr_auc,ece,cv_macro_f1,val_macro_f1}}

*جدول ۱ — macro-F1 با CI ۹۵٪ (bootstrap روی {{design.n_boot}} نمونه‌ی گوینده)؛ ستون‌های `cv_macro_f1` و `val_macro_f1` فقط برای مقایسه‌اند و در انتخاب نهایی بین خانواده‌ها نقش ندارند (خانواده‌ها روی test با CI مقایسه می‌شوند). val برای CNN خوش‌بینانه است چون early stopping با val انجام شد.*

![مقایسه](../../figures/phase3/fig04_model_comparison.png)

*شکل ۴ — مقایسه‌ی مدل‌ها؛ کم‌رنگ‌تر = رژیم clean-only.*

**مقایسه‌ی دوبه‌دوی خانواده‌ها (رژیم اصلی، اختلاف macro-F1 با CI زوجی روی همان گویندگان bootstrap‌شده):**

{{@pairwise_clean_test.csv|A,B,ci,excludes_zero}}

*قاعده‌ی تفسیر: اختلافی که CI آن صفر را شامل شود «قابل‌اتکا» گزارش نمی‌شود، حتی اگر نقطه‌ی برآورد مثبت باشد.*

**عملکرد هر کلیدواژه.** (معیارهای کلاس‌محور: precision، recall، F1 هر کلیدواژه؛ accuracy تنها کافی نیست.)

{{@per_class_test_clean.csv|model,class,precision,recall,f1}}

![per class](../../figures/phase3/fig06_per_class.png)

*شکل ۵ — recall و F1 هر کلیدواژه.*

![confusion](../../figures/phase3/fig05_confusion_clean.png)

*شکل ۶ — ماتریس درهم‌ریختگی (normalise بر حسب سطر) برای baseline و CNN. فایل‌های عددی: `reports/phase3/tables/confusion_*_clean.csv`.*

**کالیبراسیون.** ECE (روی ۱۵ bin) برای CNN {{calibration.cnn.ece}} با میانگین اطمینان {{calibration.cnn.mean_conf}} در برابر accuracy ‎{{calibration.cnn.acc}}؛ برای baseline {{calibration.baseline.ece}} (اطمینان {{calibration.baseline.mean_conf}}، accuracy {{calibration.baseline.acc}}). در babble ۰ dB برای CNN: ECE ‎{{calibration.cnn_babble0.ece}}، میانگین اطمینان {{calibration.cnn_babble0.mean_conf}} و accuracy ‎{{calibration.cnn_babble0.acc}} — اگر اطمینان از accuracy بزرگ‌تر باشد، مدل تحت نویز «بیش‌اطمینان» است و آستانه‌ی رد (reject) بر پایه‌ی احتمال خروجی در عمل ایمن نیست.

![reliability](../../figures/phase3/fig11_reliability.png)

*شکل ۷ — نمودار قابلیت اطمینان روی test تمیز.*

# ۷. عدم قطعیت و تغییرپذیری

سه منبع تغییر جدا گزارش می‌شود:

1. **تغییر ناشی از نمونه‌ی گویندگان test** — bootstrap خوشه‌ای ({{design.n_boot}} تکرار، گویندگان با جایگزینی بازنمونه می‌شوند): CIهای جدول ۱. bootstrap روی کلیپ‌ها استفاده نشد چون کلیپ‌های یک گوینده مستقل نیستند و CI را بیش‌ازحد باریک می‌کرد.
2. **تغییر ناشی از foldها (مدل‌های کلاسیک):** انحراف معیار macro-F1 بین ۵ fold گروهی — LR: {{fold_dispersion.lr_mfcc.sd}} (کمینه {{fold_dispersion.lr_mfcc.min}}، بیشینه {{fold_dispersion.lr_mfcc.max}})؛ SVM: {{fold_dispersion.svm_mfcc.sd}} ({{fold_dispersion.svm_mfcc.min}} تا {{fold_dispersion.svm_mfcc.max}})؛ HistGB: {{fold_dispersion.hgb_mfcc_eng.sd}} ({{fold_dispersion.hgb_mfcc_eng.min}} تا {{fold_dispersion.hgb_mfcc_eng.max}}).
3. **تغییر ناشی از seed (CNN):** {{cnn_seed.n_seeds}} seed؛ macro-F1 تمیز test: میانگین {{cnn_seed.clean_mean}}، انحراف معیار {{cnn_seed.clean_sd}}، دامنه {{cnn_seed.clean_range}}؛ بیشینه‌ی انحراف معیار seed در هر شرط ({{design.n_conditions_test}} شرط) برابر {{cnn_seed.max_sd_any_condition}} است. جدول: `cnn_seed_variability.csv`.

**نتیجه‌ی عملی:** اختلاف دو مدل را فقط وقتی «واقعی» می‌گوییم که (الف) CI زوجی bootstrap آن صفر را شامل نشود و (ب) بزرگ‌تر از تغییرپذیری seed/fold همان مدل باشد؛ در غیر این صورت «تفاوت قابل‌اتکا نیست».

# ۸. استحکام در برابر نویز و تغییر سطح صدا (سؤال Q1)

**جدول macro-F1 در همه‌ی شرایط (رژیم اصلی clean+aug):**

{{@robustness_pivot_clean_plus_aug.csv}}

**رژیم clean-only (همان hyperparameterها):**

{{@robustness_pivot_clean_only.csv}}

![noise curves](../../figures/phase3/fig07_noise_curves.png)

*شکل ۸ — منحنی افت macro-F1 بر حسب SNR (نوار سایه‌دار: CI ۹۵٪؛ خط‌چین‌های نقطه‌ای: اکثریت/تصادفی). ردیف بالا: آموزش با augmentation؛ ردیف پایین: فقط تمیز.*

**پاسخ به Q1 در ۰ dB (دشوارترین سطح، خارج از بازه‌ی SNR آموزش):**

{{@q1_summary_0dB.csv}}

*جدول ۲ — «baseline drop − CNN drop» مثبت یعنی CNN کمتر افت می‌کند؛ CI از bootstrap زوجی با همان گویندگان.*

**نتیجه‌ی رژیم اصلی (CNN با seed ۴۲؛ تفاوت seedها در بند «پایداری Q1 نسبت به seed» زیر آمده است):**

- {{verdict.main_white}}
- {{verdict.main_pink}}
- {{verdict.main_babble}}

**نتیجه‌ی رژیم clean-only (نویز دیده‌نشده):**

- {{verdict.clean_only_clean}}
- {{verdict.clean_only_white}}
- {{verdict.clean_only_pink}}
- {{verdict.clean_only_babble}}

![q1](../../figures/phase3/fig08_q1_cnn_vs_baseline.png)

*شکل ۹ — ردیف بالا: اختلاف macro-F1 مدل CNN و baseline در هر SNR؛ ردیف پایین: برتری در کمتر افت‌کردن. خط صفر = بدون تفاوت.*

**پایداری Q1 نسبت به seed (تحلیل اکتشافی؛ پس از دیدن نتایج test اضافه شد).** CIهای بالا فقط تغییر ناشی از نمونه‌ی گویندگان را برای مدل CNN با seed ۴۲ نشان می‌دهند. برای اینکه معلوم شود نتیجه به یک seed وابسته نیست، همان محاسبه‌ی «افت تا ۰ dB» برای هر {{cnn_seed.n_seeds}} seed جدا انجام شد (توصیفی و بدون CI؛ این تحلیل از قبل در طرح ثبت نشده و باید اکتشافی تلقی شود):

- {{verdict.seed_white}}
- {{verdict.seed_pink}}
- {{verdict.seed_babble}}

{{@seed_drop_0dB.csv}}

*جدول ۳ — «baseline drop − CNN drop» مثبت یعنی آن seed کمتر از baseline افت کرده است.*

**حساسیت به gain.** جدول بالا ستون‌های `gain-20dB … gain+20dB` را دارد (gain مثبت با clipping در ±۱ همراه است). چون log-mel سطح مطلق را حفظ می‌کند و MFCC-خلاصه به c0 وابسته است، انتظار می‌رود مدل‌ها به gain حساس باشند؛ مقدار واقعی در جدول و شکل ۱۰ آمده است.

![gain](../../figures/phase3/fig09_gain.png)

*شکل ۱۰ — macro-F1 بر حسب تغییر gain.*

**ملاحظات اعتبار Q1.** (۱) نویز مصنوعی و جمع‌پذیر است؛ نه نویز واقعی با بازتاب اتاق/ضبط. (۲) در رژیم اصلی، نوع نویز آموزش و test هم‌خانواده است؛ برای «نویز دیده‌نشده» به رژیم clean-only و ۰ dB تکیه کنید. (۳) hyperparameterها در رژیم اصلی انتخاب شده‌اند؛ رژیم clean-only از آن‌ها استفاده می‌کند و ممکن است برای آن رژیم بهینه نباشند. (۴) چهار سطح SNR و سه نوع نویز تعداد زیادی مقایسه‌اند؛ CIها تصحیح چندگانگی ندارند، پس یک CI که به‌سختی صفر را رد می‌کند نباید قطعی تلقی شود.

# ۹. شکاف تعمیم به گوینده (Q2)

روی ادغام train+val ({{q2.n_pooled}} کلیپ)، همان مدل ({{q2.model}}) با همان hyperparameter در دو پروتکل ۵-fold سنجیده شد: fold تصادفی کلیپ‌ها (نشت‌دار) و fold مستقل از گوینده. در پروتکل تصادفی {{q2.random_clips_speaker_in_train}} از کلیپ‌های کنارگذاشته‌شده گوینده‌شان در train بود؛ در پروتکل گروهی {{q2.speaker_clips_speaker_in_train}}.

| پروتکل | macro-F1 (میانگین ± sd روی foldها) |
|---|---|
| fold تصادفی کلیپ | {{q2.random_mean}} ± {{q2.random_sd}} |
| fold مستقل از گوینده | {{q2.speaker_mean}} ± {{q2.speaker_sd}} |
| شکاف (تصادفی − گروهی) | {{q2.gap}} |

![q2](../../figures/phase3/fig12_q2_split_gap.png)

*شکل ۱۱ — این عدد فقط یک تشخیص است و هرگز به‌عنوان عملکرد مدل گزارش نمی‌شود. اگر شکاف کوچک و در حد انحراف معیار foldها باشد، یعنی در این زیرمجموعه (میانگین چند کلیپ به‌ازای هر گوینده) نشت گوینده اثر محدودی دارد؛ ولی این دلیلی برای کنار گذاشتن split مستقل از گوینده نیست، چون پروتکل درست را بدون وابستگی به این نتیجه حفظ کرده‌ایم.*

# ۱۰. تحلیل خطا

**دسته‌بندی خطاها** (روی test تمیز؛ دسته‌ها دوبه‌دو ناسازگار با اولویت ثابت: کلیپ کوتاه ← سطح پایین ← خطای مطمئن ← جفت اشتباه‌شونده‌ی ثابت ← سایر). آستانه‌ها از train: «کوتاه» = طول معتبر < {{errors.thresholds.short_sec}} s؛ «سطح پایین» = RMS < {{errors.thresholds.low_level_dbfs}} dBFS (صدک ۱۰ train)؛ «مطمئن» = احتمال بیشینه ≥ {{errors.thresholds.confident_prob}}. جفت‌های اشتباه‌شونده از **val** تعیین شدند (CNN: {{errors.cnn.fixed_pairs_from_val.0}}، {{errors.cnn.fixed_pairs_from_val.1}}، {{errors.cnn.fixed_pairs_from_val.2}}، …).

{{@error_taxonomy_clean.csv|model,category,n_errors,share_of_errors,share_of_all_clips}}

![errors](../../figures/phase3/fig10_error_analysis.png)

*شکل ۱۲ — راست: نرخ خطا در زیرگروه‌های (غیرمنحصر) کلیپ؛ چپ: دسته‌بندی خطاها.*

**نرخ خطا بر حسب زیرگروه:**

{{@error_subgroups_clean.csv|model,subgroup,n_clips,error_rate,ratio_to_overall}}

**تمرکز خطا در گویندگان.** CNN: {{errors.cnn.n_errors}} خطا ({{errors.cnn.error_rate}} از کلیپ‌های test)؛ ۱۰٪ گویندگان با بیشترین نرخ خطا {{errors.cnn.speaker_concentration.share_errors_top10pct_speakers}} از خطاها و {{errors.cnn.speaker_concentration.share_clips_top10pct_speakers}} از کلیپ‌ها را دارند. baseline: {{errors.baseline.speaker_concentration.share_errors_top10pct_speakers}} از خطاها در ۱۰٪ بدترین گویندگان. اگر سهم خطا بسیار بیش از سهم کلیپ باشد، شکست به چند گوینده/کانال خاص تمرکز دارد (پیامد: برای کاربرد واقعی تطبیق با گوینده/کانال لازم است؛ ادعای هویت‌یابی در کار نیست).

**ساختار خطا و تغییر آن با نویز (Q3) — خلاصه‌ی خودکار.** پنج جفت (ترتیبی) پرخطای CNN روی test تمیز: {{q3.cnn.clean_top5}}. در ۰ dB: white → {{q3.cnn.white_top5}} (هم‌پوشانی با تمیز: {{q3.cnn.white_overlap_with_clean}} از ۵)؛ pink → {{q3.cnn.pink_top5}} ({{q3.cnn.pink_overlap_with_clean}} از ۵)؛ babble → {{q3.cnn.babble_top5}} ({{q3.cnn.babble_overlap_with_clean}} از ۵). سهم خطاهایی که در همان پنج جفت تمیز می‌افتند: تمیز {{q3.cnn.babble_share_errors_in_clean_top5_clean}} در برابر babble ۰ dB {{q3.cnn.babble_share_errors_in_clean_top5_noisy}} (تعداد خطا {{q3.cnn.babble_n_errors_clean}} → {{q3.cnn.babble_n_errors_noisy}}). هم‌پوشانی کم و افت سهم یعنی نویز خطاها را از جفت‌های «آوایی» به خطاهای پخش‌شده‌تر می‌برد؛ هم‌پوشانی زیاد یعنی ساختار خطا پایدار است. baseline: تمیز {{q3.baseline.clean_top5}}؛ babble ۰ dB: {{q3.baseline.babble_top5}} ({{q3.baseline.babble_overlap_with_clean}} از ۵).

جدول `top_confusions_by_condition.csv` بزرگ‌ترین خطاهای ترتیبی را در شرایط تمیز و ۰ dB (white، pink، babble) برای هر دو مدل نشان می‌دهد؛ ماتریس‌های درهم‌ریختگی تحت نویز:

![confusion noise](../../figures/phase3/fig13_confusion_under_noise.png)

*شکل ۱۳ — ماتریس درهم‌ریختگی CNN و baseline در تمیز، white ۰ dB و babble ۰ dB.*

**فهرست بدترین خطاها.** `reports/phase3/tables/worst_errors_clean.csv` ({{errors.cnn.n_errors}} خطای CNN؛ ۳۰ مورد با بیشترین اطمینان غلط) نام فایل، برچسب واقعی/پیش‌بینی، اطمینان، طول و سطح را دارد تا قابل شنیدن و بررسی باشد.

**بررسی شنیداری تمام خطاهای CNN (انجام‌شده به‌صورت دستی).** همه‌ی {{errors.cnn.n_errors}} کلیپی را که CNN روی test تمیز اشتباه پیش‌بینی کرد، شخصاً با `tools/listen_errors.py` شنیدم و هرکدام را در یکی از چهار دسته گذاشتم (جدول ۴؛ فایل `reports/phase3/tables/listening_notes.csv`):

- **C — واضح کلمه‌ی واقعی را می‌شنوم (خطای واقعی مدل): ۱۸ از ۲۳ (≈۷۸٪).**
- **D — مبهم، هر دو کلمه ممکن است: ۲ از ۲۳ (≈۹٪).**
- **B — نامفهوم (کم‌صدا/ناقص/غیرواضح): ۲ از ۲۳ (≈۹٪).** هر دو مورد از یک گوینده و با نام فایل یکسان (`nohash_4`) در دو پوشه‌ی کلاس متفاوت (`no` و `right`) هستند.
- **A — واضح کلمه‌ی پیش‌بینی‌شده را می‌شنوم (برچسب مشکوک به غلط): ۱ از ۲۳ (≈۴٪).**

{{@listening_notes.csv|n,true,predicted,confidence,judgement,note}}

*جدول ۴ — برچسب دیتاست (`true`)، پیش‌بینی مدل، اطمینان و قضاوت شنیداری من برای هر ۲۳ خطای CNN؛ نام فایل‌ها در `worst_errors_clean.csv` است.*

**نتیجه‌ی بررسی.** بیشتر خطاهای CNN خطای واقعی مدل است و نه برچسب غلط: فقط ۱ مورد (۴٪) برچسب مشکوک دارد و ۲ مورد نامفهوم است. حتی اگر هر ۳ مورد A و B را از ارزیابی حذف می‌کردیم، فقط ۳ کلیپ از {{design.n_test}} کلیپ test (کمتر از ۰٫۵٪) عوض می‌شد؛ این کار انجام نشد و عدد گزارش‌شده بدون هیچ حذفی است. دو خطای «مطمئن» (اطمینان ≥ ۰٫۹) در دسته‌بندی بالا را شنیدم: یکی C و یکی D؛ و بیشترین اطمینان در همه‌ی خطاها (۰٫۹۹۴) به کلیپی از کلاس `left` با سطح بسیار پایین (حدود ‎−۴۵ dBFS) تعلق داشت که واضح `left` شنیده می‌شد (C)، یعنی مدل روی آن کلیپ کم‌صدا بیش‌اطمینان بود. از ۵ خطای دسته‌ی «سطح پایین»، ۴ مورد C و ۱ مورد B بود: کلیپ‌های کم‌صدا برای شنونده‌ی انسانی قابل‌فهم‌اند ولی CNN را به اشتباه می‌اندازند؛ این با حساسیت به سطح صدا در آزمایش gain سازگار است (ستون‌های `gain-20dB` در `cnn_seed_variability.csv`)، ولی علت آن آزمایش علّی نشده است. خطاها روی تعداد کمی گوینده متمرکزند (نسبت‌ها در بند «تمرکز خطا در گویندگان» بالا آمده است). چون CNN فقط ۲۳ خطا دارد، سهم هر دسته (و جدول تحلیل خطای بالا) برآوردی ناپایدار است و نباید بیش‌ازحد تفسیر شود.

**جفت‌های پرخطا (فرضیه‌ی آوایی، ثابت‌نشده).** بیشترین خطاهای ترتیبی CNN سه جفت‌اند: `down→go`، `go→left` و `go→no` (هرکدام ۳ مورد از ۲۳)، و کلمه‌ی `go` در ۱۴ از ۲۳ خطا (به‌عنوان برچسب یا پیش‌بینی) حضور دارد؛ برای baseline SVM هم بزرگ‌ترین جفت `go→no` (۱۵ مورد) است، یعنی `go` و `no` هم در CNN و هم در baseline جزو جفت‌های پرخطا هستند (`top_confusions_by_condition.csv`). یک توضیح آوایی محتمل این است که `go` و `no` هم‌قافیه‌اند و فقط در همخوان آغازین فرق دارند؛ این فقط فرضیه است، با داده‌ی این پروژه آزمایش نشده و برای تأیید آن به آزمایش جداگانه (مثلاً تحلیل صوتی همخوان آغازین یا شنوندگان بیشتر) نیاز است.

# ۱۱. محدودیت‌ها و تهدیدهای اعتبار

- **داده:** فقط ۸ کلمه‌ی انگلیسی، تک‌کلمه‌ی خوانده‌شده، ضبط‌شده با دستگاه‌های ناشناس؛ هیچ ادعایی درباره‌ی گفتار پیوسته، فارسی یا محیط واقعی نمی‌شود. کلاس Silence/Unknown ندارد، پس مسئله‌ی «رد کردن ورودی نامربوط» (false-positive در KWS واقعی) در این فاز سنجیده نمی‌شود (بخش Unknown/Silence فاز ۴ در صورت وجود).
- **نویز:** مصنوعی و جمع‌پذیر؛ نویز واقعی غیرایستا/بازتابی را نمی‌سنجد. بخشی از اثر «استحکام» در رژیم augment‌شده به همخانواده‌بودن نویز آموزش و test برمی‌گردد.
- **گویندگان:** فراداده‌ی سن/جنسیت/لهجه موجود نیست؛ بنابراین عملکرد زیرگروه‌های جمعیتی قابل‌اندازه‌گیری نیست و ادعا نمی‌شود.
- **انتخاب مدل CNN** با یک split val و یک seed انجام شد (CV برای CNN گران بود)؛ شبکه‌ی کوچک‌تر/بزرگ‌تر یا معماری دیگر بررسی نشد. تفاوت CNN و مدل‌های کلاسیک را باید با مقدار تغییرپذیری seed و CI سنجید.
- **ویژگی‌های مهندسی‌شده** شامل `onset_s` و `active_dur_s` هستند که تا حدی نشانه‌ی پروتکل ضبط‌اند؛ سهم آن‌ها در HistGB با ablation در فاز ۴ سنجیده می‌شود.
- **چندگانگی مقایسه‌ها:** تعداد زیادی CI گزارش شده و تصحیح نشده است.
- **مجوز و اخلاق:** CC BY 4.0؛ هویت‌یابی گوینده انجام نشده؛ شناسه‌ی گوینده فقط برای split و bootstrap است و در هیچ شکلی نمایش داده نمی‌شود؛ مدل نباید برای نظارت یا تشخیص هویت صدا به کار رود. هیچ ادعای علّی مطرح نشده است: یافته‌ها فقط نشان می‌دهند کدام مدل روی این داده‌ی آزمون بهتر **پیش‌بینی** می‌کند.

# ۱۲. جمع‌بندی و گام بعد

یافته‌های فاز ۳ در بخش ۱ خلاصه شده‌اند و همگی مشروط به محدودیت‌های بخش ۱۱‌اند. گام فاز ۴: تفسیر کلی مدل (permutation importance / ضرایب)، نمونه‌های موردی، تحلیل حساسیت (MFCC در برابر log-mel، با/بدون augmentation، حذف c0 و ویژگی‌های پروتکلی)، عملکرد زیرگروه‌های گوینده و دو مؤلفه‌ی مسیر د (Noise robustness با منحنی چندسطحی و Speaker generalization).

## جدول انطباق با الزامات فاز ۳

| الزام سند | محل در گزارش / مخزن |
|---|---|
| تعریف هدف، واحد، زمان در دسترس‌بودن ویژگی‌ها و کاربرد | بخش ۲ |
| baseline ساده (اکثریت/تصادفی) | بخش ۴، ۶ (جدول ۱) |
| طراحی ارزیابی گروهی (split مستقل از گوینده، CV گروهی) | بخش ۳، `src/p3_models.py: speaker_folds` |
| جلوگیری از نشت در پیش‌پردازش (scaler داخل fold، آمار CNN از train) | بخش ۳ |
| حداقل سه خانواده‌ی مدل (شامل baseline) | بخش ۴: اکثریت، LR، SVM، HistGB، CNN |
| tuning فقط با train/val و قفل‌بودن test؛ ثبت فضای جست‌وجو و معیار | بخش ۳، ۵؛ `configs/phase3_selection.json`، `test_evaluation_record.json` |
| معیارهای چندگانه (macro-F1، precision/recall/F1، ROC-AUC، PR-AUC، ECE) | بخش ۶ |
| عدم قطعیت (bootstrap گروهی، پراکندگی fold، seed) | بخش ۷ |
| تحلیل خطا (taxonomy، زیرگروه، تمرکز گوینده، بدترین موارد) | بخش ۱۰ |
| مسیر د: split مستقل از گوینده و ذخیره‌ی شناسه‌ها و منطق تقسیم | `configs/splits/` (فاز ۱)، `configs/phase3_cv_folds.csv`، بخش ۳ |
| مسیر د: baseline کلاسیک روی MFCC | بخش ۴، ۶ |
| مسیر د: مدل صوتی اصلی (CNN روی log-mel) | بخش ۴، ۵، ۶ |
| مسیر د: F1-macro، recall هر کلیدواژه، ماتریس درهم‌ریختگی | بخش ۶ |
| مسیر د: ارزیابی کنترل‌شده‌ی نویز/gain و افت نسبت به تمیز | بخش ۸ |

## بازتولید

```bash
git add configs/config.yaml && git commit -m "phase3: freeze config"    # پیش از اولین اجرا
python main_phase3.py --stage all            # build -> tune -> fit -> test (یک‌بار) -> analyze
python -m pytest tests
python tools/build_report.py --phase 3 --pdf # -> reports/phase3.pdf
```

seed اصلی ۴۲؛ همه‌ی پارامترها در `configs/config.yaml` زیر کلید `phase3`؛ انتخاب منجمد در `configs/phase3_selection.json`.
