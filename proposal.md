# Prediksi PM2.5 Indonesia

**Proposal Awal (§1–§9) & Extended Plan (§10) · Indonesia Air Quality · Hourly PM2.5**

> **Status dokumen:** Bagian 1–9 mendokumentasikan proposal awal (`e1`–`e4`, dengan angka persistence awal `6,80` pada split full-2026 sebelum pemisahan `val`/`OOD test`), sedangkan Bagian 10 memuat rancangan eksperimen lanjutan (`e6`) pasca `e5`. Untuk hasil eksperimen final yang berlaku di repository, rujuk [README.md](README.md) dan [experiments/perbandingan.md](experiments/perbandingan.md).

Prediksi rata-rata PM2.5 harian per kota untuk hari berikutnya (t+1) di 31 kota Indonesia, berbasis fitur historis ≤ t tanpa data leakage.

## Tim

| Nama | NRP |
|---|---|
| Rakha Makarim | 5054251010 |
| M. Azka Ananta K. | 5054251004 |
| Fahmi Alfayadh | 5054251015 |
| Suhail Ainur R. | 5054251046 |
| Sulaiman Faiz T. | 5054251048 |

---

## Daftar Isi

1. [Poin Penting](#poin-penting)
2. [Sumber & Struktur Dataset](#1-sumber--struktur-dataset)
3. [Kualitas & Tantangan Data](#2-kualitas--tantangan-data)
4. [Eksplorasi Data (EDA)](#3-eksplorasi-data-eda)
5. [Rumusan Masalah & Tujuan](#4-rumusan-masalah--tujuan)
6. [Strategi Model, Tuning & Ensemble](#5-strategi-model-tuning--ensemble)
7. [Validasi & Evaluasi](#6-validasi--evaluasi)
8. [Batasan & Catatan Teknis](#7-batasan--catatan-teknis)
9. [Checklist Pengerjaan](#8-checklist-pengerjaan)
10. [Notasi & Istilah](#9-notasi--istilah)
11. [Extended Plan (Di Luar Proposal Awal)](#10-extended-plan-di-luar-proposal-awal)

---

## Poin Penting

| Aspek | Ringkasan |
|---|---|
| Tugas | Regresi: `y(c, t+1) = pm2_5_mean(t+1)` untuk kota `c` |
| Data | 48.515 city-days · 31 kota · Agu 2022 – Nov 2026 |
| Sumber | Kaggle *Indonesia Air Quality — Hourly PM2.5* (Open-Meteo/CAMS) |
| Model | Ridge, Random Forest, XGBoost, xRFM (tuning Optuna) + ensemble |
| Eksperimen | 16 konfigurasi (4 model × e1–e4) + ensemble; e5: local-level anchor (arm `last`, 4 model + avg) |
| Baseline | Persistence: `ŷ(t+1) = pm2_5(t)` → Val 2026: MAE 6,80 · RMSE 20,9 · R² 0,86 |
| Split | Train `2022-08-05`–`2025-12-31` → Validation `2026-01-15`–`2026-05-31` → OOD test `2026-06-15`–`2026-11-15` · gap 14 hari |
| Metrik | MAE, RMSE, R² |
| Anti-leakage | Fitur ≤ t · batas tanggal split sama untuk 31 kota · scaling di-fit hanya pada train |
| Tantangan utama | Distribution drift 2026 (karhutla), skewness ekstrem, multikolinearitas PM10–PM2.5 |

**Alur pengerjaan**

```text
Hourly (1.164.125 × 14) ─┐
Daily  (48.515 × 11)    ─┼─ merge (city, province, island, date) ─→ Unified (48.515 × 20)
Cities (31 × 5)         ─┘
        │
        ▼
Fitur e1 → e4  ─→  Optuna (walk-forward CV, Train)  ─→  Seleksi model & ensemble (Val 2026)
                                                          │
                                                          ▼
                                              API Test (rolling 1-day-ahead)
```

---

## 1. Sumber & Struktur Dataset

### 1.1 Dataset

| Dataset | Dimensi | Isi |
|---|---|---|
| Hourly | 1.164.125 × 14 | Agregasi harian + sinyal jam 21–23 |
| Daily | 48.515 × 11 | PM2.5, PM10, US AQI, hours, WHO |
| Cities | 31 × 5 | Metadata kota |
| Unified | 48.515 × 20 | Hasil merge, periode Agu 2022 – Nov 2026 |

- Sumber: Kaggle *Indonesia Air Quality — Hourly PM2.5*
- Merge key: `(city, province, island, date)`

### 1.2 Kelompok Fitur

| Kelompok | Fitur utama | Satuan / tipe | Peran |
|---|---|---|---|
| **Target** | `pm2_5_mean` (hari t+1) | µg/m³ (float) | Target regresi |
| Base (≤ t) | `pm2_5_mean`, `pm2_5_max`, `pm10`, `CO`, `NO₂`, `SO₂`, `O₃`, `dust`, `uv_index` | µg/m³, indeks | 9 base features |
| Temporal | lag (1, 2, 3, 7, 14 hari), rolling mean/std (3, 7, 14 hari), hourly (21–23) | µg/m³ (≤ t) | Dinamika waktu |
| Spasial & Waktu | `latitude`, `longitude`, city encoding, calendar (day/month t+1) | derajat, kategorikal | Lokasi & musim |
| Audit / Excluded | `us_aqi_mean`, `us_aqi_max`, `exceeds_who_pm25`, `hours`, `hourly_rows` | AQI, bool, int | Non-prediktor |

---

## 2. Kualitas & Tantangan Data

### 2.1 Data Quality & Anti-Leakage

| Temuan | Detail |
|---|---|
| 0 duplicate & merge 1:1 | 48.515 baris cocok penuh · 31 kota setara |
| Missing 0,064% | Hanya `us_aqi`; tidak diimputasi dan tidak dipakai sebagai fitur |
| 99,94% hari penuh 24 jam | 31 hari parsial (15–17 jam), hanya pada 4 Agu 2022 |
| Strict anti-leakage | Fitur ≤ t · split tanggal sama · scaling di-fit pada train |

### 2.2 Tantangan Teknis Pemodelan

| Tantangan | Detail | Implikasi |
|---|---|---|
| Distribution drift 2026 | Max train 278 vs val 1.228 µg/m³ (Palangka Raya) | Tree model tidak dapat mengekstrapolasi level |
| Extreme skewness (16,5) | 0,88% hari ≥ 100 µg/m³ memicu lonjakan RMSE: 117,4 (hari ≥ 100) vs 9,1 (hari < 100) pada Val 2026 | Error didominasi hari ekstrem |
| Multicollinearity tinggi | PM10 vs PM2.5 (r = 0,98) | Gunakan Ridge (L2), bukan Linear Regression (OLS) |

---

## 3. Eksplorasi Data (EDA)

> EDA bersifat deskriptif, bukan kausalitas.

### 3.1 Statistik Target Harian (`pm2_5_mean`)

N = 48.515 city-days

| Statistik | Nilai |
|---|---|
| Mean | 21,28 µg/m³ |
| Standar deviasi | 30,05 |
| Q1 | 8,85 |
| Median | 13,57 |
| Q3 | 24,34 |
| P95 | 63,24 |
| Min | 0,48 |
| Max | 1.228,37 (Palangka Raya, 25 Okt 2026) |
| Hari di atas ambang WHO (15 µg/m³) | 44,3% |
| Bentuk distribusi | Right-skewed |

### 3.2 Split Train, Validation, dan OOD Test

Split ditetapkan pada `target_date` (`t+1`) dan memakai batas tanggal yang sama untuk 31 kota.

| Split | Periode `target_date` | Jumlah baris (city-days) |
|---|---|---:|
| Train | `2022-08-05` – `2025-12-31` | 38.595 |
| Gap | `2026-01-01` – `2026-01-14` | 434 |
| Validation | `2026-01-15` – `2026-05-31` | 4.247 |
| Gap | `2026-06-01` – `2026-06-14` | 434 |
| OOD test | `2026-06-15` – `2026-11-15` | 4.774 |
| **Total** | | **48.484** |

- Total 48.484 adalah jumlah baris setelah target `t+1` dibentuk; dataset mentah berisi 48.515 baris.
- Setelah warm-up fitur lag/rolling 14 hari, baris train yang dipakai model menjadi 38.161 (mulai `2022-08-19`).
- Distribusi dibagi dalam 6 rentang PM2.5 (µg/m³): `<10`, `10–<20`, `20–<30`, `30–<50`, `50–<100`, `≥100`.
- Rentang ≥ 100 µg/m³: 244 dari 428 city-days (57,0%) terjadi di OOD test akibat karhutla.

### 3.3 Rata-rata PM2.5 per Wilayah Pulau

| Wilayah | Jumlah kota | Rata-rata PM2.5 (µg/m³) |
|---|---|---|
| Jawa | 7 | 40,9 |
| Sumatra | 8 | 20,4 |
| Kalimantan | 5 | 19,7 |
| Sulawesi | 4 | 12,8 |
| Bali & NT | 3 | 10,5 |
| Maluku | 2 | 7,1 |
| Papua | 2 | 7,0 |
| **Total** | **31** | |

### 3.4 Kota, Pola Diurnal & Musiman

| Aspek | Temuan |
|---|---|
| Kota tertinggi | Jakarta 67,6 · Bandung 55,8 |
| Kota terendah | Sorong 6,51 |
| Jawa di atas ambang WHO | 88,9% |
| Pola diurnal | Puncak 22:00 (26,7 µg/m³) · terendah 10:00 (15,6) |
| Pola musiman | Puncak Okt (30,7); lonjakan Okt 2026 didorong karhutla Kalimantan/Sumatra |

### 3.5 Korelasi dengan PM2.5 (Pearson r)

| Variabel | r |
|---|---|
| PM10 | 0,98 |
| CO | 0,76 |
| NO₂ | 0,62 |
| SO₂ | 0,59 |
| O₃ | 0,50 |

---

## 4. Rumusan Masalah & Tujuan

**Tujuan:** memprediksi PM2.5 harian `y(c, t+1)` (µg/m³) berbasis fitur historis ≤ t tanpa data leakage.

| RQ | Fokus | Cakupan |
|---|---|---|
| **RQ1** · Model & Ensemble | Perbandingan model | Uji Ridge, RF, XGBoost, xRFM (Optuna) dan teknik ensemble terhadap persistence baseline |
| **RQ2** · Feature Impact | Kontribusi fitur | Ukur kontribusi lag, rolling, `pm2_5_max`, `uv_index`, dan sinyal hourly malam (21–23) |
| **RQ3** · Out-of-Time & Drift | Ketahanan model | Uji ketahanan terhadap drift karhutla pertengahan–akhir 2026 (max 1.228 µg/m³) dan rolling API test lintas 31 kota |

**Rancangan pengerjaan**

| Komponen | Rincian |
|---|---|
| Target & baseline | `y(c, t+1) = pm2_5_mean(t+1)` · Persistence: `ŷ(t+1) = pm2_5(t)` |
| Optuna & ensemble | 16 konfigurasi (4 model × e1–e4) · Blending vs Stacking |
| Chronological split | Train `2022-08-05`–`2025-12-31` → Validation `2026-01-15`–`2026-05-31` → OOD test `2026-06-15`–`2026-11-15` · gap 14 hari · batas tanggal sama untuk 31 kota |

---

## 5. Strategi Model, Tuning & Ensemble

### 5.1 Model

| Model | Karakteristik | Alasan |
|---|---|---|
| Ridge Regression | Linear + L2 regularization | Mengatasi multikolinearitas |
| Random Forest | Bagging tree ensemble | Menangkap interaksi fitur nonlinear |
| XGBoost | Gradient boosting | Regularisasi residual |
| xRFM (Kernel RFM) | Recursive Feature Machine, tree-partitioned + AGOP | Model berbasis kernel dan pembelajaran fitur |

### 5.2 Set Fitur & Eksperimen

Semua sel dituning dengan Optuna (walk-forward CV pada train).

| Tahap | Fitur input (≤ t) | Ridge | RF | XGB | xRFM |
|---|---|:---:|:---:|:---:|:---:|
| **e1** (Base) | 9 polutan/cuaca (incl. `pm2_5_max`, `uv_index`) + lat, lon | Optuna | Optuna | Optuna | Optuna |
| **e2** (+ Lag) | e1 + lag `pm2_5_mean` (1, 2, 3, 7, 14 hari) *(saat implementasi ditambah `diff1`, `diff7` → 18 fitur)* | Optuna | Optuna | Optuna | Optuna |
| **e3** (+ Temp) | e2 + rolling mean/std (3, 7, 14 hari) + hourly malam (21–23) | Optuna | Optuna | Optuna | Optuna |
| **e4** (+ Ctx) | e3 + city encoding + calendar features (t+1) | Optuna | Optuna | Optuna | Optuna |

#### 5.2.1 Eksperimen 5 — Local-level anchor

| Item | Keterangan |
|---|---|
| Tanggal perubahan | 6 Desember 2026 |
| Waktu penambahan | 6 Desember 2026, 13:46–14:07 WIB (run penuh) |
| Status | Selesai; arm final `last` |
| Alasan | Model absolut e1–e4 gagal saat level shift OOD karhutla: Random Forest dan XGBoost absolut tidak dapat memprediksi di atas target maksimum train (`278 µg/m³`), sementara target test mencapai `1.228 µg/m³`. e5 memprediksi perubahan `r(t+1) = y(t+1) - y(t)` dan merekonstruksi `ŷ(t+1) = y(t) + r̂(t+1)`, sehingga level dibawa oleh anchor dan model hanya mempelajari deviasi harian. |
| Perlakuan | Hyperparameter e4 dibekukan tanpa tuning ulang; target distandarkan dengan mean/std train; fitur level PM2.5 dan co-pollutant diekspresikan relatif terhadap level lokal. |
| Hasil singkat | OOD MAE `last` nonlinear `8,49–8,58`; Ridge `9,50`; persistence `9,49`; model absolut nonlinear `12,11–13,90`. |
| Dokumentasi | `experiments/experiment5/laporan.md` |

### 5.3 Ensemble

| Teknik | Keterangan |
|---|---|
| Simple Average | Rata-rata prediksi 4 base model |
| Weighted Blending | Bobot dioptimasi dengan Optuna |
| Stacking | Meta-learner Ridge |

Ensemble dibangun dari 4 base model dengan prediksi out-of-fold (OOF CV): Avg · Blend · Stack.

### 5.4 Persistence Baseline

| Definisi | MAE | RMSE | R² |
|---|---|---|---|
| `ŷ(c, t+1) = pm2_5_mean(c, t)` | 6,80 | 20,9 | 0,86 |

Nilai di atas adalah hasil baseline pada Val 2026 dan menjadi acuan pembanding seluruh model.

---

## 6. Validasi & Evaluasi

### 6.1 Skema Validasi Kronologis

| Tahap | Fungsi |
|---|---|
| **Train** | Optuna tuning (walk-forward CV) |
| **Validation** | Seleksi model & ensemble terbaik |
| **API Test** | Rolling 1-day-ahead out-of-time |

### 6.2 Metrik

$$
\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}\left|y_i - \hat{y}_i\right|
$$

$$
\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat{y}_i\right)^2}
$$

$$
R^2 = 1 - \frac{\sum_{i=1}^{n}\left(y_i - \hat{y}_i\right)^2}{\sum_{i=1}^{n}\left(y_i - \bar{y}\right)^2}
$$

---

## 7. Batasan & Catatan Teknis

- Drift Agu–Okt 2026 (karhutla) menjadi stress-test utama kemampuan ekstrapolasi model.
- Open-Meteo/CAMS merupakan model atmosfer, bukan sensor fisik; EDA bersifat deskriptif.
- 31 hari parsial (4 Agu 2022) dan missing AQI dicatat secara eksplisit.

---

## 8. Checklist Pengerjaan

**Data**
- [ ] Muat dataset Hourly, Daily, Cities
- [ ] Merge dengan key `(city, province, island, date)` → 48.515 × 20
- [ ] Verifikasi 0 duplicate dan merge 1:1
- [ ] Keluarkan fitur audit (`us_aqi_*`, `exceeds_who_pm25`, `hours`, `hourly_rows`) dari prediktor

**Fitur & split**
- [ ] Bentuk target `y(c, t+1)`
- [ ] Bangun fitur e1 → e4 (semua ≤ t; calendar memakai t+1)
- [ ] Split kronologis: Train `2022-08-05`–`2025-12-31`, Validation `2026-01-15`–`2026-05-31`, OOD test `2026-06-15`–`2026-11-15` (gap 14 hari; batas tanggal sama untuk 31 kota)
- [ ] Fit scaling hanya pada train

**Pemodelan**
- [ ] Hitung persistence baseline (Val 2026: MAE 6,80 · RMSE 20,9 · R² 0,86)
- [ ] Tuning Optuna dengan walk-forward CV: Ridge, RF, XGBoost, xRFM × e1–e4 (16 konfigurasi)
- [ ] Ensemble: Simple Avg, Weighted Blending (Optuna), Stacking (Ridge meta) dengan OOF CV

**Evaluasi**
- [ ] Evaluasi seluruh konfigurasi pada Val 2026 (MAE, RMSE, R²)
- [ ] Pisahkan error hari < 100 dan ≥ 100 µg/m³ (RQ3)
- [ ] Analisis kontribusi fitur: lag, rolling, `pm2_5_max`, `uv_index`, hourly 21–23 (RQ2)
- [ ] Rolling 1-day-ahead API test lintas 31 kota (RQ3)

---

## 9. Notasi & Istilah

| Istilah | Arti |
|---|---|
| `t`, `t+1` | Hari prediksi dibuat, hari target |
| `≤ t` | Hanya memakai informasi sampai hari t |
| `c` | Kota |
| city-day | Satu baris = satu kota pada satu hari |
| OOF | Out-of-fold: prediksi pada data yang tidak dipakai melatih model saat itu |
| AGOP | Average Gradient Outer Product (komponen pada RFM) |
| Walk-forward CV | Validasi silang berurutan menurut waktu |
| Persistence | Prediksi besok = nilai hari ini |
| e1–e4 | Tahap penambahan set fitur (Base, + Lag, + Temp, + Ctx) |

---

## 10. Extended Plan (Di Luar Proposal Awal)

Eksperimen `e5`–`e6` merupakan pengembangan lanjutan setelah evaluasi OOD karhutla pada `e1`–`e4`, sehingga berada di luar proposal awal (`e1`–`e4` + API test).

### 10.1 Alur Percabangan Eksperimen

`e6` bercabang langsung dari baseline `e5 last`:

```text
e1 → e2 → e3 → e4 (absolut, 35 fitur)
                     │
                     ▼
              e5 last (selesai: target residual y(t+1) - y(t), 34 fitur anchored)
                     │
                     ▼
               e6: Studi Ablasi Fitur
               (pruning & group test)
```

### 10.2 Protokol Bersama (`e6`)

Agar perbandingan dengan `e5 last` bersifat *apples-to-apples*:

| Komponen | Spesifikasi |
|---|---|
| Base & split | Sama persis dengan `e5`: train `2022-08-05`–`2025-12-31` (`38.161` baris setelah warm-up), val `2026-01-15`–`2026-05-31` (`4.247`), OOD test `2026-06-15`–`2026-11-15` (`4.774`), gap 14 hari. |
| Acuan pembanding | Persistence aktif: `val MAE = 4,23`, `OOD MAE = 9,49` (menggantikan angka proposal awal `6,80` full-2026). Kontrol `e5 last Simple Average`: `val MAE = 3,31`, `OOD MAE = 8,49` (`+10,5%` vs persistence). |
| Model & ensemble | 4 base model (`Ridge`, `Random Forest`, `XGBoost`, `xRFM`) + `Simple Average` (dirata-ratakan pada ruang asli `µg/m³`). |
| Hyperparameter | **Frozen `e4` Optuna winners** (sama dengan `e5`, tanpa tuning ulang) untuk mengisolasi efek fitur. Re-tuning hanya dilakukan sebagai analisis sekunder terpisah jika diperlukan. |
| Standardisasi target | Target tiap arm distandarkan dengan `μ` dan `σ` train (`z = (target - μ) / σ`) sebelum fit agar skala regularisasi Ridge/xRFM konsisten. |
| Anti-leakage | Seluruh statistik (`μ`, `σ`, `city_scale*`, scaling, pemilihan subset fitur `e6`) hanya memakai data `train` (atau `train + val` untuk seleksi fitur `e6`); blok `test` OOD tidak pernah dipakai untuk seleksi fitur maupun fitting. |
| Evaluasi wajib | Metrik `val` dan `test` OOD: `MAE`, `RMSE`, `R²`, `bias` (`y - ŷ`), `calibration slope`, `skill vs persistence`, segmen `<100` vs `≥100 µg/m³`, periode onset (`normal`, `transition`, `established`, `no_onset`), dan `clip_frac` / `max_pred`. |
| Bootstrap CI (perbaikan) | Paired 14-day block bootstrap (`500` replikasi) terhadap `e5 last` dan `persistence`. Resampling dilakukan pada indeks blok *with replacement* dengan bobot frekuensi blok (`np.bincount`), sehingga blok yang terambil ganda tetap dihitung berkali-kali (bukan masker `np.isin`). |
| Artefak | Disimpan di `experiments/experiment6/` (`experiment6.ipynb`, `metrics/`, `figures/`, `model/` [gitignored], `laporan.md`), lalu diringkas ke `experiments/perbandingan.md` dan `experiments/OOD/ood_benchmark.ipynb`. |

---

### 10.3 Experiment 6 — Studi Ablasi Fitur (`e5 → e6`)

#### Latar belakang & temuan audit diagnostik (`e5 last`)

Permutation importance pada `e5 last` Simple Average (`experiments/progress_figures/importance/avg_importance.csv`) menunjukkan banyak fitur bernilai `≈ 0` atau negatif. Audit matriks 34 fitur `e5 last` pada train mengungkap tiga penyebab utama:

1. **Duplikat aljabar eksak (`r = -1,000000`)**:
   - `rel_pm2_5_lag1 = pm2_5_lag1 - pm2_5_mean = -pm2_5_diff1` (`max |sum| = 0,00`)
   - `rel_pm2_5_lag7 = pm2_5_lag7 - pm2_5_mean = -pm2_5_diff7` (`max |sum| = 0,00`)
   - Ketika salah satu diacak, pasangannya masih identik sehingga permutation importance keduanya tampak `~0`.
2. **Klaster multikolinearitas tinggi (`|r| > 0,85`)**:
   - Malam: `rel_pm2_5_h23`, `rel_pm2_5_night_mean`, `rel_pm2_5_night_max` (`r = 0,962–0,985`).
   - Kalender: `cal_month` ↔ `cal_day_of_year` (`r = 0,997`); seluruh 7 fitur kalender memiliki `val ΔMAE ≤ 0` (`-0,0024` s.d. `-0,00003`).
   - Rolling/lag & PM10: `rel_pm2_5_roll14_mean` ↔ `rel_pm10_mean` (`r = -0,951`), `rel_pm2_5_lag2` ↔ `rel_pm2_5_roll3_mean` (`r = 0,938`), `rel_pm2_5_roll7_mean` ↔ `rel_pm2_5_roll14_mean` (`r = 0,895`), `pm2_5_roll7_std` ↔ `pm2_5_roll14_std` (`r = 0,878`).
   - Sparse: `dust_mean` bernilai `0` pada `41.153` baris (`87,2%`), `val ΔMAE = 0,0012`.
3. **Sinyal kecil di `val` dapat penting di OOD**:
   - `rel_carbon_monoxide_mean` memiliki `val ΔMAE = 0,0012`, tetapi naik menjadi `0,0336` di OOD (`~28×`); `rel_pm10_mean` naik `0,026 → 0,187`. Karena itu, ablasi harus menguji **penghapusan per kelompok** (*leave-one-group-out*) sekaligus beberapa ambang pruning berbasis `val` agar risiko kehilangan fitur yang berguna saat drift terukur jelas.

#### Partisi 34 fitur `e5 last`

- **Exact duplicates (2)**: `pm2_5_diff1`, `pm2_5_diff7`
- **A. Nighttime (3)**: `rel_pm2_5_h23`, `rel_pm2_5_night_mean`, `rel_pm2_5_night_max`
- **B. Intra-day max (1)**: `rel_pm2_5_max`
- **C. Rolling mean (3)**: `rel_pm2_5_roll3_mean`, `rel_pm2_5_roll7_mean`, `rel_pm2_5_roll14_mean`
- **D. Rolling std (3)**: `pm2_5_roll3_std`, `pm2_5_roll7_std`, `pm2_5_roll14_std`
- **E. Lags (5)**: `rel_pm2_5_lag1`, `rel_pm2_5_lag2`, `rel_pm2_5_lag3`, `rel_pm2_5_lag7`, `rel_pm2_5_lag14`
- **F. Co-pollutants (6)**: `rel_pm10_mean`, `rel_carbon_monoxide_mean`, `rel_nitrogen_dioxide_mean`, `rel_sulphur_dioxide_mean`, `rel_ozone_mean`, `rel_dust_mean`
- **G. Spatial & UV (3)**: `uv_index_mean`, `latitude`, `longitude`
- **H. City scale (1)**: `city_scale`
- **I. Calendar (7)**: `cal_day_of_week`, `cal_month`, `cal_day_of_year`, `cal_dow_sin`, `cal_dow_cos`, `cal_month_sin`, `cal_month_cos`

#### Daftar arm `e6` (11 arm × 4 model + `avg`)

| Kategori | Arm | Jumlah fitur | Definisi | Tujuan |
|---|---|---:|---|---|
| Kontrol | `full_e5` | 34 | Seluruh fitur aktif `e5 last` | Baseline identik dalam pipeline `e6` |
| Deduplikasi | `dedup` | 32 | `full_e5` tanpa `pm2_5_diff1`, `pm2_5_diff7` | Uji dampak hapus duplikat aljabar eksak tanpa membuang kembarannya (`lag1`, `lag7`) |
| Group ablation | `no_calendar` | 25 | `dedup` minus kelompok I (7 kalender) | Uji apakah fitur kalender murni noise pada target perubahan |
| Group ablation | `no_copollutants` | 26 | `dedup` minus kelompok F (6 co-pollutants) | Ukur kontribusi polutan pendamping di `val` vs OOD karhutla |
| Group ablation | `no_lags` | 27 | `dedup` minus kelompok E (5 lags) | Ukur apakah rolling mean sudah cukup menggantikan lag eksplisit |
| Group ablation | `no_rolling_std` | 29 | `dedup` minus kelompok D (3 rolling std) | Ukur peran volatilitas lokal |
| Group ablation | `no_spatial_uv` | 29 | `dedup` minus kelompok G (`uv`, `lat`, `lon`) | Ukur kontribusi koordinat & UV saat `city_scale` ada |
| Group ablation | `no_night` | 29 | `dedup` minus kelompok A (3 malam) | *Sanity check* dampak blok terkuat |
| Pruned (`val`-only) | `pruned_val_pos` | 22 | `dedup` dengan `e5 val ΔMAE > 0` (buang 7 kalender + `rel_pm2_5_lag1`, `rel_pm2_5_lag2`, `pm2_5_roll3_std`; tetap memuat `CO`, `dust`) | Pruning konservatif bebas leakage OOD |
| Pruned (`val`-only) | `pruned_val_005` | 18 | `dedup` dengan `e5 val ΔMAE ≥ 0,005` (tambahan buang `rel_pm2_5_lag7`, `rel_pm2_5_roll3_mean`, `rel_carbon_monoxide_mean`, `rel_dust_mean`) | Uji pruning menengah (mengukur biaya kehilangan `CO`) |
| Pruned (`val`-only) | `pruned_val_010` | 13 | `dedup` dengan `e5 val ΔMAE ≥ 0,010` (tambahan buang `rel_pm2_5_roll7_mean`, `uv_index_mean`, `rel_pm2_5_lag3`, `rel_nitrogen_dioxide_mean`, `rel_sulphur_dioxide_mean`) | Uji batas parsimony subset kompak |

#### Aturan & kriteria evaluasi `e6`

- Seluruh ambang pruning diambil **hanya dari ranking beku `e5 val`** pada `experiments/progress_figures/importance/avg_importance.csv` (`experiment == "e5"`, `split == "val"`), tidak pernah dari `test` OOD.
- Kriteria keberhasilan: subset lebih ringkas dianggap layak jika (1) tidak memperburuk `val` MAE secara signifikan (atau membaik), dan (2) tidak mendegradasi OOD MAE / segmen `≥100` dibanding `full_e5` berdasarkan 95% CI block bootstrap.
- Laporkan ulang permutation importance (`val`) pada arm `dedup` dan arm terpilih untuk memverifikasi redistribusi importance setelah duplikat eksak dihapus.

---

### 10.4 Checklist Extended Plan (`e6`)

**Experiment 6 — Ablasi Fitur (`e5 → e6`)**
- [x] Bangun `experiments/experiment6/experiment6.ipynb` dari pipeline `e5 last`
- [x] Jalankan 11 arm (`full_e5`, `dedup`, 6 group ablation, 3 `val`-pruned) × 4 model + `Simple Average`
- [x] Simpan `e6_metrics.csv`, `e6_bootstrap.csv`, dan `e6_predictions.csv` (55 MB, *gitignored*)
- [x] Susun `experiments/experiment6/laporan.md` *(selesai tanpa figure tambahan atau re-run permutation importance)*

**Integrasi & pembaruan lintas eksperimen**
- [x] Perbarui `experiments/perbandingan.md` dengan hasil `e6`
- [ ] Putuskan berdasarkan hasil empiris apakah re-tuning Optuna perlu dijalankan