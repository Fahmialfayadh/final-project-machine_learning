# Prediksi PM2.5 Indonesia

**Proposal Awal FP ML · Indonesia Air Quality · Hourly PM2.5**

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
| **e2** (+ Lag) | e1 + lag `pm2_5_mean` (1, 2, 3, 7, 14 hari) | Optuna | Optuna | Optuna | Optuna |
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