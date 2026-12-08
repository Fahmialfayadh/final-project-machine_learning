# Prediksi PM2.5 Harian Lintas 31 Kota Indonesia

Final Project Machine Learning — prediksi rata-rata PM2.5 harian satu hari ke depan
(`t+1`) untuk 31 kota di Indonesia, dengan evaluasi feature engineering, ensemble,
dan ketahanan model terhadap distribution shift ekstrem.

**Status:** `e1`–`e5` selesai · benchmark OOD selesai · API rolling test belum

---

## Ringkasan

Proyek ini memprediksi target:

```math
y_{ct1} = \text{pm2\_5\_mean}_{ct1}
```

untuk kota `c` pada hari `t+1`, menggunakan informasi sampai hari `t`. Pendekatan
yang dipakai adalah tabular classical ML tanpa deep learning: Ridge, Random Forest,
XGBoost, dan xRFM, dengan tuning Optuna serta ensemble.

Fokus utama:

1. Mengukur dampak bertahap feature engineering (`e1`–`e4`).
2. Menganalisis kontribusi fitur dan segmen ekstrem.
3. Menguji ketahanan model pada blok OOD karhutla 2026.
4. Menguji representasi *local-level anchor* (`e5`) yang memprediksi perubahan
   harian, bukan level absolut.

---

## Hasil Utama

| Skenario | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Validation 2026 | `e4` Simple Average | **3,19** | **4,90** | **0,914** |
| Validation 2026 | `e5 last` Simple Average* | 3,31 | 5,14 | 0,905 |
| OOD karhutla | `e5 last` Simple Average | **8,49** | **28,10** | **0,867** |
| OOD karhutla | Persistence | 9,49 | 29,26 | 0,856 |

\* Target `e5` adalah residual `r(t+1) = y(t+1) - y(t)`, sehingga MAE validation
`e5` tidak sepenuhnya *apples-to-apples* dengan `e1`–`e4`. Keunggulan `e5` terlihat
pada blok OOD.

Temuan utama:

- Lompatan performa terbesar terjadi pada `e2 → e3`: penambahan rolling statistics
  dan sinyal hourly malam menurunkan MAE validation dari `3,78` ke `3,25`.
- `e3 → e4` hanya memberi perbaikan tipis; fitur kalender `t+1` hampir tidak
  berkontribusi, sedangkan `city_target_enc` memberi gain kecil.
- Ensemble Simple Average konsisten menjadi ensemble terbaik pada `e1`–`e4`.
- Pada OOD, model absolut nonlinear gagal mengekstrapolasi level karhutla:
  MAE `12,13–15,33`. Ridge absolut lebih stabil (`9,17–9,30`).
- `e5 last` menurunkan MAE OOD ke `8,49` (`-10,5%` terhadap persistence). XGBoost
  `8,51`, Random Forest `8,57`, dan xRFM `8,58`; Ridge `last` tetap `9,50`.
- Segmen `≥100 µg/m³` dan minggu transisi onset masih menjadi sumber error utama.

Detail perbandingan: [`experiments/perbandingan.md`](experiments/perbandingan.md).

---

## Dataset

Sumber: [Indonesia Air Quality — Hourly PM2.5](https://www.kaggle.com/datasets/danielaijdkx/indonesia-air-quality-hourly-pm25)
(Open-Meteo/CAMS).

| Berkas | Isi |
|---|---|
| `dataset/idn_air_quality_hourly.parquet` | Data hourly |
| `dataset/idn_air_quality_daily.csv` | Agregasi harian |
| `dataset/cities.csv` | Metadata 31 kota |
| `dataset/idn_air_quality_unified_daily.csv` | Tabel utama hasil merge |

Tabel utama berisi 48.515 baris harian. Setelah target `t+1` dibentuk, tersisa
48.484 baris ber-target; 868 di antaranya menjadi gap split 14 hari.

Fitur dibangun dari data cuaca, polutan, koordinat, lag/rolling PM2.5, sinyal
hourly malam, target encoding kota, dan kalender. Target yang diprediksi hanya
`pm2_5_mean(t+1)`; fitur lain adalah input, bukan target tambahan.

---

## Split dan Anti-Leakage

Split ditetapkan pada `target_date` (`t+1`) dan memakai batas tanggal yang sama
untuk 31 kota.

| Split | Periode `target_date` | Baris | Peran |
|---|---|---:|---|
| Train | `2022-08-05` – `2025-12-31` | 38.595 | Fitting |
| Gap | `2026-01-01` – `2026-01-14` | 434 | Pemisah |
| Validation | `2026-01-15` – `2026-05-31` | 4.247 | Evaluasi in-distribution |
| Gap | `2026-06-01` – `2026-06-14` | 434 | Pemisah |
| OOD test | `2026-06-15` – `2026-11-15` | 4.774 | Evaluasi OOD karhutla |

Setelah warm-up fitur lag/rolling 14 hari, baris train yang dipakai model menjadi
38.161 (mulai `2022-08-19`).

Aturan anti-leakage:

- Semua fitur memakai informasi sampai `t`.
- Fitur kalender memakai tanggal target `t+1`.
- Scaling, target encoding, dan statistik residual di-fit hanya pada train.
- Blok validation dan OOD test tidak dipakai untuk fitting atau pemilihan
  hyperparameter.

---

## Eksperimen

| Eksperimen | Representasi | Fitur | Ringkasan |
|---|---|---:|---|
| `e1` | Level absolut | 11 | Fitur polutan, meteorologi, dan koordinat dasar |
| `e2` | Level absolut | 18 | Tambah 5 lag PM2.5 dan 2 fitur diff |
| `e3` | Level absolut | 27 | Tambah rolling mean/std 3/7/14 hari dan hourly malam 21–23 |
| `e4` | Level absolut | 35 | Tambah `city_target_enc` dan 7 fitur kalender `t+1` |
| `e5` | Residual / anchored | 34 | Prediksi `r(t+1) = y(t+1) - y(t)`, rekonstruksi `ŷ(t+1) = y(t) + r̂(t+1)` |

`e5` bukan lanjutan fitur `e4`, melainkan eksperimen representasi target. Arm final
yang dipertahankan adalah `last`. Fitur level PM2.5 diubah menjadi selisih terhadap
`y(t)`, co-pollutant diubah terhadap rolling median 14 hari, dan `city_target_enc`
diganti `city_scale_last`. Hyperparameter `e4` dibekukan; tidak ada tuning ulang.
Ensemble `e5` hanya memakai simple average.

---

## Metodologi

**Model**

- Ridge
- Random Forest
- XGBoost
- xRFM

**Tuning**

- Optuna dengan walk-forward cross-validation.
- `TimeSeriesSplit`, 4 fold, validation 120 hari, gap 14 hari.

**Ensemble**

- `Avg`: rata-rata prediksi empat model.
- `Blend`: bobot Optuna dari OOF.
- `Stack`: Ridge meta-learner.
- `e1`–`e4` memakai ketiga varian; `e5` hanya `Avg`.

**Metrik**

- MAE, RMSE, R².
- Baseline persistence: `ŷ(t+1) = pm2_5(t)`.
- Analisis tambahan: bias, slope kalibrasi, segmen `<100` dan `≥100 µg/m³`,
  periode onset/transition/established, dan paired block bootstrap 14 hari.

---

## Struktur Repo

```text
.
├── dataset/                     # Data mentah dan tabel unified
├── script/                      # Helper bersama
│   ├── optuna_utils.py          # Walk-forward CV dan tuning
│   ├── eval_utils.py            # Prediksi, evaluasi, importance
│   ├── ensemble_utils.py        # OOF Avg/Blend/Stack
│   └── model_utils.py           # Factory RF dan penyimpanan model
├── experiments/
│   ├── experiment1/             # e1: base features
│   ├── experiment2/             # e2: + lag
│   ├── experiment3/             # e3: + rolling & hourly malam
│   ├── experiment4/             # e4: + context
│   ├── experiment5/             # e5: local-level anchor
│   ├── OOD/                     # Benchmark OOD karhutla
│   ├── _TEMPLATE/               # Template notebook eksperimen
│   ├── perbandingan.md          # Perbandingan lintas eksperimen
│   └── progress_figures/        # Grafik prediksi, ekstrapolasi, importance
├── air_quality_eda.ipynb        # Pembentukan tabel unified
├── rencana.md                   # Proposal awal
└── progress_8dec.md             # Laporan progres
```

Setiap folder eksperimen berisi notebook, `laporan.md`, `figures/`, dan `model/`.
Model besar dan dump prediksi besar tidak di-commit; lihat `.gitignore`.

---

## Setup

Environment CPU dipin ke Python 3.14.6.

```bash
python -m venv .venv
source .venv/bin/activate

# torch CPU harus dipasang lebih dulu
pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# opsional, jika Jupyter belum tersedia
pip install jupyterlab
```

GPU Random Forest bersifat opsional (Linux + NVIDIA GPU, CUDA 12):

```bash
pip install -r requirements-gpu.txt
```

Notebook mendeteksi cuML dan CUDA secara otomatis. Paksa CPU dengan:

```bash
export RF_BACKEND=sklearn
```

---

## Menjalankan

Jalankan Jupyter dari root repo:

```bash
jupyter lab
```

Urutan yang disarankan:

1. `air_quality_eda.ipynb` — membentuk `dataset/idn_air_quality_unified_daily.csv`.
2. `experiments/experiment1/experiment1.ipynb` sampai `experiment5.ipynb` —
   eksperimen fitur dan model.
3. `experiments/OOD/ood_benchmark.ipynb` — benchmark OOD dan kolom `e5 last`.

Catatan:

- Notebook mencari root repo dengan menelusuri folder induk yang memiliki
  `dataset/`, jadi jalankan dari root atau dari folder eksperimen.
- `e3`/`e4`/`e5` membutuhkan `dataset/idn_air_quality_hourly.parquet`.
- Notebook menambahkan `script/` ke `sys.path` dan mengimpor modul tanpa paket.
- Output notebook yang sudah di-commit adalah bukti eksperimen. Hindari clear atau
  re-execute tanpa alasan karena angka dapat berubah tergantung backend/versi.

---

## Artefak dan Visualisasi

| Artefak | Isi |
|---|---|
| [`experiments/perbandingan.md`](experiments/perbandingan.md) | Tabel MAE/RMSE/R² lintas `e1`–`e5` dan OOD |
| [`experiments/progress_figures/README.md`](experiments/progress_figures/README.md) | Indeks grafik prediksi, ekstrapolasi, dan feature importance |
| [`experiments/progress_figures/extrapolation_train_max.png`](experiments/progress_figures/extrapolation_train_max.png) | Batas maksimum train vs OOD |
| [`experiments/progress_figures/importance/ppt/`](experiments/progress_figures/importance/ppt/) | Top-10 permutation importance Simple Average per eksperimen |
| [`progress_8dec.md`](progress_8dec.md) | Laporan progres untuk review |

Grafik prediksi agregat dihitung dari prediksi per kota, lalu dirata-ratakan
per `target_date`; garis pada chart adalah mean 31 kota, bukan satu model agregat
nasional.

---

## Keterbatasan

- Cakupan saat ini adalah one-step-ahead harian (`t+1`), bukan recursive atau
  direct multi-day forecast.
- Blok OOD adalah evaluasi offline; API rolling test belum dijalankan.
- Model absolut nonlinear tidak mampu mengekstrapolasi level di atas maksimum
  train (`278,13 µg/m³`), sementara OOD mencapai `1.228,37 µg/m³`.
- `e5` memakai hyperparameter `e4` yang dibekukan dan hanya simple average.
- Perbandingan lintas eksperimen tidak sepenuhnya *apples-to-apples* karena
  perbedaan backend/versi library pada beberapa run.
- Segmen ekstrem `≥100 µg/m³` dan minggu transisi onset masih menjadi bottleneck.

---

## Dokumentasi Tambahan

- Proposal awal: [`rencana.md`](rencana.md)
- Perbandingan lintas eksperimen: [`experiments/perbandingan.md`](experiments/perbandingan.md)
- Laporan per eksperimen: `experiments/experiment{1..5}/laporan.md`
- Laporan progres: [`progress_8dec.md`](progress_8dec.md)
