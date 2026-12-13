# Prediksi Konsentrasi PM2.5 Harian (`t+1`) Lintas 31 Kota Indonesia

**Hasil Deploy Bisa Diakses Melalui : ** https://pm25prediction.streamlit.app/


Prediksi rata-rata PM2.5 harian satu hari ke depan (`t+1`) pada 31 kota di Indonesia menggunakan pendekatan *tabular classical machine learning* dengan disiplin *strict anti-leakage* serta evaluasi ketahanan terhadap *distribution drift* ekstrem akibat kebakaran hutan dan lahan (karhutla) 2026.

---

## 1. Latar Belakang dan Rumusan Masalah

Target regresi didefinisikan per kota $c$ pada hari prediksi $t$ untuk nilai keesokan harinya:

```math
$$
y(c, t+1) = \text{pm2\_5\_mean}(c, t+1)
$$
```
Berdasarkan audit eksploratif pada dataset harian (`N = 48.515` *city-days*, Agu 2022 – Nov 2026; [air_quality_eda.ipynb](air_quality_eda.ipynb)), pemodelan menghadapi tiga tantangan struktural utama:

1. **Right-skewness ekstrem:** skewness `16,54` (`mean 21,28`, `median 13,57`, `P95 63,24 µg/m³`), dengan `44,3%` *city-days* melampaui ambang harian WHO (`15 µg/m³`) dan `0,88%` (`428` baris) berada pada segmen ekstrem `≥100 µg/m³`.
2. **Multikolinearitas antar-polutan:** korelasi Pearson PM10–PM2.5 mencapai $r = 0{,}98$ (diikuti CO $0{,}76$, NO₂ $0{,}62$, SO₂ $0{,}59$, O₃ $0{,}50$), sehingga regresi linear membutuhkan regularisasi L2 (*Ridge*).
3. **Distribution drift ekstrem pada 2026:** konsentrasi maksimum pada blok latih (2022–2025) hanya `278,13 µg/m³`, sedangkan periode karhutla Jun–Nov 2026 mencapai `1.228,37 µg/m³` (Palangka Raya, 25 Okt 2026). Model berbasis pohon keputusan tidak mampu mengekstrapolasi level absolut melampaui batas maksimum data latih.

Di bawah batasan **tanpa *deep learning*** dan **tanpa *massive preprocessing***, eksperimen dirancang untuk menjawab tiga pertanyaan penelitian (*Research Questions*):

| RQ | Fokus | Pertanyaan Operasional |
|---|---|---|
| **RQ1** | Model & Ensemble | Bagaimana performa Ridge, Random Forest, XGBoost, xRFM (Optuna), dan *OOF ensemble* (`Avg`, `Blend`, `Stack`) dibanding *persistence baseline*? |
| **RQ2** | Kontribusi Fitur | Seberapa besar kontribusi penambahan fitur *lag*, *rolling*, `pm2_5_max`, `uv_index`, sinyal *hourly* malam (`21:00–23:00`), *city encoding*, dan kalender? |
| **RQ3** | Out-of-Time & Drift | Seberapa tangguh model terhadap *level shift* karhutla OOD (Jun–Nov 2026) serta *rolling API test*, dan apakah representasi *local-level anchor* memperbaiki generalisasi OOD? |

---

## 2. Alur Eksperimen

```mermaid
flowchart TD
    A["Data Sumber: Hourly (1,16 jt x 14), Daily (48.515 x 11), Cities (31 x 5)"] --> B["Merge 1:1 -> Unified Daily (48.515 x 20) & Target Shift t+1 (48.484)"]
    B --> C["Split Kronologis Seragam 31 Kota (Gap 14 Hari): Train | Val | OOD Test"]
    C --> D["Tahap Fitur Absolut: e1 (11) -> e2 (18) -> e3 (27) -> e4 (35)"]
    D --> E["In-Distribution Val 2026: e4 Simple Average MAE 3,19 (-24,6% vs Persistence)"]
    D --> F["Stress Test OOD Karhutla: Model Nonlinear Absolut Gagal Ekstrapolasi (MAE 12,13-14,62)"]
    F --> G["e5 Local-Level Anchor: Prediksi Perubahan r(t+1) = y(t+1) - y(t), 34 Fitur"]
    G --> H["OOD Karhutla Membaik: e5 last Simple Average MAE 8,49 (+10,5% vs Persistence 9,49)"]
    G --> I["e6 Ablasi Fitur (11 Arm): dedup 32 Fitur OOD 8,496 | pruned_val_005 18 Fitur OOD 8,510"]
```

---

## 3. Dataset, Split Kronologis, dan Disiplin Anti-Leakage

Data bersumber dari [Indonesia Air Quality — Hourly PM2.5](https://www.kaggle.com/datasets/danielaijdkx/indonesia-air-quality-hourly-pm25) (model asimilasi atmosfer Open-Meteo/CAMS). Tabel harian gabungan (`48.515 × 20`) memiliki `0` duplikat, kecocokan *merge* 1:1 penuh, `99,94%` hari penuh 24 jam (`31` hari parsial hanya pada tanggal awal `2022-08-04`), dan *missing value* `0,064%` yang seluruhnya berada pada `us_aqi`. Kolom audit/turunan (`us_aqi_mean`, `us_aqi_max`, `exceeds_who_pm25`, `hours`, `hourly_rows`) dikeluarkan dari fitur prediktor.

Setelah pembentukan target `t+1` (membuang 1 hari terakhir per kota), tersisa `48.484` baris. Pemisahan ditetapkan pada `target_date` (`t+1`) secara identik untuk 31 kota dengan **jarak (*gap*) 14 hari** antar-blok:

| Split | Periode `target_date` | Baris Valid | Mean (`µg/m³`) | Max (`µg/m³`) | Peran |
|---|---|---:|---:|---:|---|
| **Train** (`e1`) | `2022-08-05` – `2025-12-31` | `38.595` | `19,09` | `278,13` | *Walk-forward CV*, *tuning*, *fitting* (`e1` tanpa warm-up) |
| **Train** (`e2`–`e5`) | `2022-08-19` – `2025-12-31` | `38.161` | `19,10` | `278,13` | *Tuning* & *fitting* setelah warm-up lag/rolling 14 hari (`-434` baris) |
| **Gap** | `2026-01-01`–`14` & `06-01`–`14` | `868` | — | — | Pemisah anti-autokorelasi (`2 × 434` baris) |
| **Validation** | `2026-01-15` – `2026-05-31` | `4.247` | `19,62` | `110,27` | Evaluasi *in-distribution* dan seleksi model |
| **OOD Test** | `2026-06-15` – `2026-11-15` | `4.774` | `40,56` | `1.228,37` | Evaluasi *out-of-distribution* (karhutla) |

**Aturan *anti-leakage*:**
- Seluruh fitur observasi, *lag*, *rolling*, dan sinyal malam (`21:00–23:00` waktu lokal) hanya memakai data hingga hari `t`.
- Fitur kalender memakai tanggal target `t+1` karena bersifat deterministik saat prediksi dibuat.
- *Scaling* fitur, *city target encoding*, statistik skala kota (`city_scale`), dan parameter standardisasi target di-*fit* hanya pada blok `train`.
- Blok `val` dan `OOD test` tidak pernah digunakan untuk *fitting* maupun optimasi hyperparameter.

---

## 4. Desain Model dan Progresi Eksperimen

### 4.1 Model, Tuning, dan Ensemble
- **Empat keluarga model:** **Ridge** (`StandardScaler` + L2), **Random Forest** (*bagging tree*; cuML GPU atau scikit-learn CPU), **XGBoost** (*gradient boosting*), dan **xRFM** (*tree-partitioned Recursive Feature Machine* dengan AGOP).
- **Tuning (`e1`–`e4`):** Optuna (10 trial, timeout 1.800 detik) menggunakan *expanding-window walk-forward CV* (`TimeSeriesSplit`, `4` fold, jendela validasi `120` hari, gap `14` hari) dengan objektif **MAE**.
- **Ensemble OOF (`e1`–`e4`):** *Simple Average* (`Avg`), *Weighted Blending* (bobot non-negatif Optuna pada OOF CV), dan *Stacking* (meta-learner Ridge pada OOF CV).
- **Baseline:** *Persistence*, $\hat{y}(c, t+1) = \text{pm2\_5\_mean}(c, t)$.

### 4.2 Tahapan Eksperimen (`e1`–`e6`)

| Tahap | Representasi | Fitur | Spesifikasi |
|---|---|---:|---|
| **`e1`** | Absolut | `11` | `pm2_5_mean`, `pm2_5_max`, `pm10_mean`, `CO`, `NO₂`, `SO₂`, `O₃`, `dust`, `uv_index`, `latitude`, `longitude` |
| **`e2`** | Absolut | `18` | `e1` + 5 lag PM2.5 (`1, 2, 3, 7, 14` hari) + 2 selisih (`diff1`, `diff7`) |
| **`e3`** | Absolut | `27` | `e2` + *rolling mean/std* (`3, 7, 14` hari) + sinyal malam jam `21:00–23:00` (`night_mean`, `night_max`, `h23`) |
| **`e4`** | Absolut | `35` | `e3` + `city_target_enc` (*train-only mean*) + 7 fitur kalender target `t+1` |
| **`e5`** | Residual (`last`) | `34` | Prediksi perubahan $r(t+1) = y(t+1) - y(t)$, rekonstruksi $\hat{y}(t+1) = y(t) + \hat{r}(t+1)$; fitur level relatif terhadap $y(t)$ / median 14 hari; hyperparameter dibekukan dari `e4` |
| **`e6`** | Residual (`last`) | `13–34` | Studi ablasi fitur (`11` arm) berbasis `e5 last`: deduplikasi `diff1`/`diff7` (`dedup`, `32` fitur) menghasilkan OOD MAE `8,496`; `pruned_val_005` (`18` fitur) `val 3,288` & OOD `8,510` |

*Detail seleksi fitur tiap tahap tersedia di masing-masing laporan eksperimen.*

---

## 5. Hasil Utama dan Analisis

### 5.1 Ringkasan Validation vs. OOD Karhutla

| Konfigurasi | Fitur | Val MAE | Val RMSE | Val R² | OOD MAE | OOD Skill vs Persistence |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | — | `4,23` | `6,58` | `0,844` | `9,49` | `0,0%` |
| `e1` Random Forest / Avg | `11` | `3,84` / `3,83` | `5,97` / `5,88` | `0,872` / `0,876` | `13,42` / `12,14` | `-41,4%` / `-27,9%` |
| `e2` Random Forest / Avg | `18` | `3,78` / `3,75` | `5,85` / `5,76` | `0,877` / `0,881` | `12,93` / `11,67` | `-36,2%` / `-23,0%` |
| `e3` XGBoost / Avg | `27` | `3,25` / `3,21` | `5,01` / `4,94` | `0,910` / `0,912` | `12,13` / `11,61` | `-27,8%` / `-22,3%` |
| `e4` XGBoost / Avg | `35` | `3,21` / **`3,19`** | `4,94` / **`4,90`** | `0,912` / **`0,914`** | `12,13` / `11,70` | `-27,8%` / `-23,3%` |
| `e4` Ridge (OOD terbaik `e1`–`e4`) | `35` | `3,29` | `5,04` | `0,909` | `9,26` | `+2,4%` |
| `e5 last` XGBoost* | `34` | `3,29` | `5,13` | `0,906` | `8,51` | `+10,3%` |
| **`e5 last` Simple Average*** | `34` | `3,31` | `5,14` | `0,905` | **`8,49`** | **`+10,5%`** |

*\*`e5 last` memprediksi perubahan harian lalu merekonstruksi $\hat{y}(t+1) = y(t) + \hat{r}(t+1)$, sehingga `val` dan OOD tetap dihitung dalam `µg/m³` dan setara (*apples-to-apples*) dengan `e1`–`e4`. Selisih `val` (`3,31` vs `3,19`) berasal dari varians jangka pendek anchor `y(t)` pada rezim stasioner dan hyperparameter `e4` yang dibekukan. Pada OOD, `Simple Average` mencapai `RMSE 28,10` dan `R² 0,867` (vs Persistence `29,26` / `0,856`). Detail seluruh model tersedia di [experiments/perbandingan.md](experiments/perbandingan.md).*

![Batas maksimum target train terhadap lonjakan OOD karhutla](experiments/progress_figures/extrapolation_train_max.png)
*Gambar 1. Rentang target per split. Sebanyak `57` city-days OOD (`1,19%`) berada di atas maksimum data latih (`278,13 µg/m³`), mencapai puncak `1.228,37 µg/m³` di Palangka Raya (`2026-10-25`).*

### 5.2 Temuan Utama per RQ

- **RQ1 (Model & Ensemble):** Pada kondisi *in-distribution* (`val`), seluruh konfigurasi mengalahkan *persistence* (`4,23`). **`e4` Simple Average** mencapai MAE terbaik **`3,19`** (`-24,6%` vs *persistence*), dan `Simple Average` konsisten sedikit lebih stabil dibanding `Blend` dan `Stack` di seluruh `e1`–`e4`. Pada kondisi OOD, `OOF ensemble` pada model absolut tetap kalah dari *persistence* (`9,92–12,14`) karena bobotnya bertumpu pada model nonlinear yang gagal mengekstrapolasi.
- **RQ2 (Kontribusi Fitur & Ablasi `e6`):** Lompatan error terbesar terjadi pada **`e2 → e3`** (MAE terbaik `3,78 → 3,25`, `-14,0%`) yang didorong oleh sinyal jam terakhir malam (`pm2_5_h23`) dan *rolling mean* 14 hari. Penambahan fitur konteks `e4` hanya memberi perbaikan tipis (`3,25 → 3,21`) melalui `city_target_enc`, sedangkan tujuh fitur kalender `t+1`, `uv_index_mean`, `dust_mean`, `pm2_5_diff1`, dan `pm2_5_diff7` memiliki kontribusi permutation importance mendekati nol (`|ΔMAE| ≤ 0,01` pada `e4`). Ablasi `e6` berbasis `e5 last` ([experiments/experiment6/laporan.md](experiments/experiment6/laporan.md)) mengonfirmasi bahwa membuang duplikat eksak `diff1`/`diff7` (`dedup`, `32` fitur) sedikit menurunkan OOD MAE (`8,496` vs `8,501`), sinyal malam adalah blok non-redundan terkuat (`no_night` OOD `8,952`, `val 3,804`), dan pemangkasan `val`-only menengah (`pruned_val_005`, `18` fitur) memangkas `47%` fitur tanpa degradasi OOD signifikan (`8,510`, CI `[−0,045; +0,074]`).
- **RQ3 (Ketahanan Drift & Mekanisme `e5`):** Model absolut nonlinear kolaps pada OOD (`12,13–15,33`) karena prediksi tertahan di batas maksimum train (`clip_frac = 0,000`). Representasi **`e5 last`** memindahkan beban level ke anchor `y(t)`, memulihkan kalibrasi, dan mengalahkan *persistence* (`8,49` vs `9,49`; *paired 14-day block bootstrap* ΔMAE `−1,001 [−1,250; −0,739]`).

| Indikator Diagnostik OOD (Random Forest) | `abs` (e5 re-fit) | `last` (`e5`) | Persistence |
|---|---:|---:|---:|
| MAE keseluruhan (`n = 4.774`) | `12,13` | **`8,57`** | `9,49` |
| Signed bias ($y - \hat{y}$) | `+7,92` | **`+1,26`** | `+0,01` |
| Calibration slope ($y \sim \hat{y}$) | `1,89` | **`0,96`** | `0,93` |
| Proporsi prediksi > max train (`278,13 µg/m³`) | `0,000` | `0,011` | `0,012` |
| MAE segmen `<100` (`n = 4.530`) | **`5,27`** | `5,47` | `6,44` |
| MAE segmen `≥100` (`n = 244`) | `139,46` | **`66,19`** | `66,21` |
| MAE periode `transition` (`7` hari pasca-onset) | `12,55` | **`12,31`** | `13,04` |
| MAE periode `established` (pasca-transisi) | `20,75` | **`13,26`** | `14,58` |

---

## 6. Keterbatasan

1. **Segmen ekstrem (`≥100 µg/m³`) dan minggu transisi onset:** `e5 last` unggul karena mencegah kolaps ekstrapolasi pada periode `established`, bukan karena mampu memprediksi lonjakan magnitudo ekstrem baru; pada `≥100 µg/m³` MAE-nya masih setara *persistence* (`66,06–66,30` vs `66,21`), yang mencerminkan batas informasi historis tanpa fitur eksogen (titik panas/hotspot, arah-kecepatan angin, prakiraan cuaca `t+1`).
2. **Ruang representasi & hyperparameter beku:** `e5` membandingkan dua representasi (`abs` vs `last`) menggunakan hyperparameter `e4` yang dibekukan tanpa tuning ulang dan hanya mengevaluasi `Simple Average`.
3. **Cakupan evaluasi OOD:** blok test hanya mencakup satu musim karhutla (Jun–Nov 2026); evaluasi *rolling 1-day-ahead* via API Open-Meteo belum dijalankan.
4. **Sumber data:** dataset berasal dari model asimilasi atmosfer Open-Meteo/CAMS, bukan stasiun sensor permukaan fisik.

---

## 7. Struktur Repository dan Indeks Dokumentasi

```text
.
├── air_quality_eda.ipynb              # Penggabungan dataset & EDA
├── dataset/                           # Data hourly, daily, cities, dan unified_daily
├── script/                            # Modul helper bersama
│   ├── optuna_utils.py                # Walk-forward CV & tuning Optuna
│   ├── eval_utils.py                  # Prediksi, dashboard 2x2, importance
│   ├── ensemble_utils.py              # OOF Avg, Blend, Stack
│   └── model_utils.py                 # Factory RF (cuML/sklearn) & save_model
├── experiments/
│   ├── _TEMPLATE/                     # Template notebook eksperimen
│   ├── experiment1/                   # e1 (11 fitur dasar)
│   ├── experiment2/                   # e2 (18 fitur: + lag & diff1/diff7)
│   ├── experiment3/                   # e3 (27 fitur: + rolling & hourly malam)
│   ├── experiment4/                   # e4 (35 fitur: + city encoding & kalender)
│   ├── experiment5/                   # e5 (abs vs last, target perubahan harian)
│   ├── experiment6/                   # e6 (studi ablasi fitur berbasis e5 last)
│   ├── OOD/                           # Benchmark terpusat blok OOD karhutla
│   ├── progress_figures/              # Indeks grafik prediksi & importance
│   └── perbandingan.md                # Konsolidasi metrik lintas eksperimen
├── proposal.md                        # Proposal awal (§1-§9) & extended plan (§10)
├── requirements.txt                   # Dependensi CPU (Python 3.14.6)
└── requirements-gpu.txt               # Backend opsional GPU Random Forest (cuML)
```

**Indeks Dokumen:**
- Ringkasan lintas eksperimen (`e1`–`e6`): [experiments/perbandingan.md](experiments/perbandingan.md)
- Laporan per eksperimen: [e1](experiments/experiment1/laporan.md) · [e2](experiments/experiment2/laporan.md) · [e3](experiments/experiment3/laporan.md) · [e4](experiments/experiment4/laporan.md) · [e5](experiments/experiment5/laporan.md) · [e6](experiments/experiment6/laporan.md)
- Indeks grafik prediksi & permutation importance: [experiments/progress_figures/README.md](experiments/progress_figures/README.md)
- Benchmark OOD: [experiments/OOD/ood_benchmark.ipynb](experiments/OOD/ood_benchmark.ipynb)
- Arsip proposal awal & rancangan lanjutan: [proposal.md](proposal.md)

---

## 8. Setup dan Reproduksibilitas

Environment CPU dipin ke Python `3.14.6`. Pasang PyTorch CPU lebih dulu sebelum dependensi lain:

```bash
python -m venv .venv
source .venv/bin/activate

pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install jupyterlab  # opsional jika belum tersedia
```

Untuk akselerasi GPU Random Forest (Linux + NVIDIA GPU, CUDA 12), pasang [requirements-gpu.txt](requirements-gpu.txt). Notebook mendeteksi `cuML` + CUDA secara otomatis; paksa mode CPU dengan `export RF_BACKEND=sklearn`.

Urutan eksekusi:
1. [air_quality_eda.ipynb](air_quality_eda.ipynb) — membangun `dataset/idn_air_quality_unified_daily.csv`.
2. `experiments/experiment1/experiment1.ipynb` s.d. `experiment6/experiment6.ipynb`.
3. [experiments/OOD/ood_benchmark.ipynb](experiments/OOD/ood_benchmark.ipynb) — evaluasi gabungan OOD (`e1`–`e5`).

*Catatan: model `.pkl` berukuran >100 MB dan dump prediksi berada di [`.gitignore`](.gitignore); `ood_benchmark.ipynb` melewati model yang tidak tersedia.*

---

## 9. Tim

| Nama | NRP |
|---|---|
| Rakha Makarim | 5054251010 |
| M. Azka Ananta K. | 5054251004 |
| Fahmi Alfayadh | 5054251015 |
| Suhail Ainur R. | 5054251046 |
| Sulaiman Faiz T. | 5054251048 |
